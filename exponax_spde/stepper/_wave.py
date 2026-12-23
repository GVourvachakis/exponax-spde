"""Exact periodic finite-grid stochastic wave and Klein–Gordon equations."""

from math import factorial
from operator import index

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from exponax import fft, ifft, spectral
from exponax.stepper import Wave
from jaxtyping import Array, PRNGKeyArray

from .._increments import _validate_increment
from .._scope import _SCOPE_URL
from ..noise import _resolve_spectrum
from ._block_linear import _exponential


def _wave_covariance(frequency, dt, power):
    angle = frequency * dt
    angle_sq = angle**2
    sinc2 = np.sinc(2 * angle / np.pi)
    small = np.abs(angle) <= 0.5
    # (1 - sinc(2θ)) / (2θ²), including its limit of 1/3.
    series = [(-1) ** j * 2 ** (2 * j + 1) / factorial(2 * j + 3) for j in range(8)]
    displacement = np.polynomial.polynomial.polyval(
        np.where(small, angle_sq, 0), series
    )
    np.divide(1 - sinc2, 2 * angle_sq, out=displacement, where=~small)
    cross = 0.5 * dt**2 * np.sinc(angle / np.pi) ** 2
    velocity = 0.5 * dt * (1 + sinc2)
    result = np.empty((*frequency.shape, 2, 2))
    result[..., 0, 0] = dt**3 * displacement
    result[..., 0, 1] = result[..., 1, 0] = cross
    result[..., 1, 1] = velocity
    return result * power[..., None, None]


class StochasticWave(eqx.Module):
    """Periodic one-dimensional wave with additive velocity forcing.

    The channels are displacement and velocity. The restoring operator is
    c² ∂xx − mass². The massless path uses Exponax Wave and its mean-mode
    shear. Positive mass uses the same modal oscillator with a nonzero
    mean-mode frequency. The exact kick integrates both oscillator
    responses against the same Wiener path on each independent real mode.

    The scalar sigma and noise spectrum set the velocity power q = sigma² s.
    Set mean_noise=True to force the zero mode. A positive mass gives the
    finite-grid stochastic Klein–Gordon equation.
    """

    num_spatial_dims: int = eqx.field(static=True)
    num_points: int = eqx.field(static=True)
    num_channels: int = eqx.field(static=True)
    domain_extent: float = eqx.field(static=True)
    dt: float = eqx.field(static=True)
    dx: float = eqx.field(static=True)
    _wave: Wave | None
    _propagator: Array | None
    _covariance: Array
    _factor: Array
    _zero_noise: bool = eqx.field(static=True)

    def __init__(
        self,
        num_spatial_dims: int,
        domain_extent: float,
        num_points: int,
        dt: float,
        *,
        speed_of_sound: float = 1.0,
        mass: float = 0.0,
        sigma: float = 0.1,
        mean_noise: bool = False,
        noise_alpha: float = 1.0,
        noise_spectrum=None,
    ):
        d, n = index(num_spatial_dims), index(num_points)
        if d != 1:
            raise ValueError(
                "StochasticWave is 1-D only. [not yet validated] "
                "The displacement and velocity covariance was validated only in one "
                f"dimension. See {_SCOPE_URL}"
            )
        if n < 2:
            raise ValueError("num_points must be at least two.")
        for name, value, minimum, allow_equal in (
            ("domain_extent", domain_extent, 0, False),
            ("dt", dt, 0, False),
            ("speed_of_sound", speed_of_sound, 0, False),
            ("mass", mass, 0, True),
            ("sigma", sigma, 0, True),
        ):
            val = np.asarray(value)
            if val.ndim or val.dtype.kind not in "iuf" or not np.isfinite(val):
                raise ValueError(f"{name} must be a finite real scalar.")
            if val < minimum or (val == minimum and not allow_equal):
                raise ValueError(f"{name} is outside its supported range.")
        if not isinstance(mean_noise, (bool, np.bool_)):
            raise ValueError("mean_noise must be a bool.")

        self.num_spatial_dims, self.num_points, self.num_channels = d, n, 2
        self.domain_extent, self.dt = float(domain_extent), float(dt)
        self.dx = self.domain_extent / n
        wave = spectral.build_derivative_operator(d, domain_extent, n)
        k2 = -spectral.build_laplace_operator(wave).real
        spectrum = _resolve_spectrum(noise_alpha, noise_spectrum)
        weights = np.array(spectrum(k2)[0], dtype=float)
        if (
            weights.shape != (n // 2 + 1,)
            or not np.isfinite(weights).all()
            or np.any(weights < 0)
        ):
            raise ValueError("Expected finite non-negative wave-mode weights.")
        if not mean_noise:
            weights[0] = 0
        power = sigma**2 * weights
        frequency = np.hypot(speed_of_sound * np.sqrt(np.asarray(k2[0])), mass)
        covariance = _wave_covariance(frequency, self.dt, power)
        if not np.isfinite(covariance).all():
            raise ValueError("The convolution covariance must be finite.")
        self._covariance = jnp.asarray(covariance)
        self._zero_noise = not np.any(power)
        factor = np.zeros_like(covariance)
        active = power > 0
        factor[active] = np.linalg.cholesky(covariance[active]) / np.sqrt(self.dx)
        self._factor = jnp.asarray(factor)

        self._wave, self._propagator = None, None
        if mass == 0:
            self._wave = Wave(d, domain_extent, n, dt, speed_of_sound=speed_of_sound)
        else:
            blocks = np.zeros_like(covariance)
            blocks[:, 0, 1], blocks[:, 1, 0] = dt, -dt * frequency**2
            propagator = _exponential(blocks).real
            if not np.isfinite(propagator).all():
                raise ValueError("The oscillator propagator must be finite.")
            self._propagator = jnp.asarray(propagator)

    def kick_covariance(self) -> Array:
        """Return the per-mode 2×2 covariance in orthonormal real coordinates."""
        return self._covariance

    def _spec(self):
        return jax.ShapeDtypeStruct(
            (2, self.num_points // 2 + 1), jnp.result_type(1j, self._factor)
        )

    def _advance(self, u_hat):
        if self._wave is not None:
            return self._wave.step_fourier(u_hat)
        return jnp.einsum("kij,jk->ik", self._propagator, u_hat)

    def sample_increment(self, key: PRNGKeyArray) -> Array:
        """Draw the joint end-of-step kick in raw rFFT coordinates."""
        spec = self._spec()
        if self._zero_noise:
            return jnp.zeros(spec.shape, spec.dtype)
        white = jax.random.normal(key, (2, self.num_points), dtype=self._factor.dtype)
        return jnp.einsum("kij,jk->ik", self._factor, fft(white, num_spatial_dims=1))

    def step_with_increment(self, u_hat: Array, increment: Array) -> Array:
        """Advance raw Fourier state with the supplied end-of-step kick."""
        spec = self._spec()
        _validate_increment(u_hat, spec)
        _validate_increment(increment, spec)
        return self._advance(u_hat) + increment

    def step_fourier(self, u_hat: Array, *, key: PRNGKeyArray) -> Array:
        """Advance raw Fourier state with a freshly sampled kick."""
        if self._zero_noise:
            _validate_increment(u_hat, self._spec())
            return self._advance(u_hat)
        return self.step_with_increment(u_hat, self.sample_increment(key))

    def step(self, u: Array, *, key: PRNGKeyArray) -> Array:
        """Advance both physical channels."""
        shape = (2, self.num_points)
        if (
            getattr(u, "shape", None) != shape
            or getattr(u, "dtype", None) != self._factor.dtype
        ):
            raise ValueError(
                f"Expected state with shape {shape} and dtype {self._factor.dtype}."
            )
        u_hat = self.step_fourier(fft(u, num_spatial_dims=1), key=key)
        return ifft(u_hat, num_spatial_dims=1, num_points=self.num_points)

    def coarsen_increments(self, increments: Array) -> Array:
        """Combine fine kicks with the exact propagator between kick times."""
        spec = self._spec()
        _validate_increment(increments, spec, stacked=True)

        def advance(total, increment):
            return self._advance(total) + increment, None

        total, _ = jax.lax.scan(advance, jnp.zeros(spec.shape, spec.dtype), increments)
        return total

    __call__ = step
