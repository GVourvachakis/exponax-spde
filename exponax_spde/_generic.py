"""Additive noise around public scalar exponax generic steppers."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from exponax import fft, ifft, spectral
from exponax.stepper.generic import GeneralLinearStepper, GeneralPolynomialStepper
from jaxtyping import Array, PRNGKeyArray

from ._cutoff import _nonlinear_fraction, _warn_periodic_cutoff
from ._increments import _validate_increment
from ._scope import _SCOPE_URL
from ._warnings import SchemeScopeWarning, _warn_at_caller
from .noise import Spectrum, _resolve_spectrum
from .stepper._base import _coarsen_additive, phi1


def _check_symbol(symbol, n):
    if not np.isfinite(symbol).all():
        raise ValueError("linear_symbol must be finite.")
    planes = symbol[..., [0, -1] if n % 2 == 0 else [0]]
    for axis in range(1, symbol.ndim - 1):
        indices = (-np.arange(n)) % n
        planes = np.take(planes, indices, axis=axis)
    if not np.array_equal(symbol[..., [0, -1] if n % 2 == 0 else [0]], planes.conj()):
        raise ValueError(
            "linear_symbol must be Hermitian on the stored DC and Nyquist planes. Use "
            "an odd grid for odd derivatives. [mathematical] The Fourier conjugacy "
            "constraints are required for a real-valued field. See "
            f"{_SCOPE_URL}"
        )


class StochasticGenericStepper(eqx.Module):
    """Scalar periodic stepper with an exact linear Gaussian kick.

    Construct a linear stepper with [wrap_additive][exponax_spde.wrap_additive].
    The experimental wrapper also constructs this type for polynomial drifts.
    The keyed physical and Fourier methods call the original deterministic step
    directly at zero intensity. Supplied-increment replay always uses its input.

    **Restrictions.**
    Only single-channel stock linear and polynomial steppers are validated. The supplied
    symbol must match the drift and preserve Fourier conjugacy for a real field.
    """

    _stepper: GeneralLinearStepper | GeneralPolynomialStepper
    _linear_symbol: Array
    _propagator: Array
    _amplitude: Array
    _zero_noise: bool = eqx.field(static=True)
    num_spatial_dims: int = eqx.field(static=True)
    num_points: int = eqx.field(static=True)
    num_channels: int = eqx.field(static=True)
    domain_extent: float = eqx.field(static=True)
    dt: float = eqx.field(static=True)
    dx: float = eqx.field(static=True)

    def __init__(
        self,
        stepper: GeneralLinearStepper | GeneralPolynomialStepper,
        *,
        sigma: float,
        mean_noise: bool,
        noise_spectrum: Spectrum | None = None,
        linear_symbol: Array | None = None,
    ):
        if type(stepper) not in (GeneralLinearStepper, GeneralPolynomialStepper):
            raise ValueError(
                "stepper must be a stock exponax GeneralLinearStepper or "
                "GeneralPolynomialStepper. [not yet validated] The wrapper has only "
                "been validated with the stock linear and polynomial coefficient "
                "conventions. See "
                f"{_SCOPE_URL}"
            )
        if stepper.num_channels != 1:
            raise ValueError(
                "stepper must have one channel. [not yet validated] The generic "
                "wrapper implements scalar forcing rather than cross-channel "
                "covariance. See "
                f"{_SCOPE_URL}"
            )
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError("sigma must be finite and non-negative.")
        if not isinstance(mean_noise, (bool, np.bool_)):
            raise ValueError("mean_noise must be a boolean.")

        self._stepper = stepper
        self._zero_noise = bool(sigma == 0)
        self.num_spatial_dims = d = stepper.num_spatial_dims
        self.num_points = n = stepper.num_points
        self.num_channels = 1
        self.domain_extent = stepper.domain_extent
        self.dt = stepper.dt
        self.dx = stepper.dx

        shape = (1,) + (n,) * (d - 1) + (n // 2 + 1,)
        dtype = jax.eval_shape(
            stepper.step_fourier, jax.ShapeDtypeStruct(shape, jnp.complex64)
        ).dtype
        derivative = spectral.build_derivative_operator(
            d, self.domain_extent, n
        ).astype(dtype)
        coefficients = jnp.asarray(
            stepper.linear_coefficients, dtype=derivative.real.dtype
        )
        polynomial = jnp.zeros_like(derivative)
        for coefficient in reversed(coefficients):
            polynomial = derivative * polynomial + coefficient
        derived = jnp.sum(polynomial, axis=0, keepdims=True)
        _check_symbol(np.asarray(derived), n)
        if linear_symbol is None:
            symbol = derived
        else:
            supplied = np.asarray(linear_symbol)
            if supplied.shape != shape or supplied.dtype not in (
                dtype,
                derivative.real.dtype,
            ):
                raise ValueError(
                    f"linear_symbol must have shape {shape} and dtype {dtype} "
                    f"or {derivative.real.dtype}."
                )
            _check_symbol(supplied, n)
            scale = np.max(np.abs(derived))
            if (
                np.max(np.abs(supplied - derived))
                > 32 * np.finfo(supplied.real.dtype).eps * scale
            ):
                raise ValueError(
                    "linear_symbol does not match the stepper's coefficients. "
                    "[structural] The additive convolution must use the same "
                    "generator as the deterministic stepper. See "
                    f"{_SCOPE_URL}"
                )
            symbol = jnp.asarray(supplied, dtype=dtype)

        self._linear_symbol = symbol
        if isinstance(stepper, GeneralPolynomialStepper):
            fraction = _nonlinear_fraction(
                stepper.dealiasing_fraction, *stepper.polynomial_coefficients[2:]
            )
            _warn_periodic_cutoff(symbol, fraction, n, self.domain_extent)
        if isinstance(stepper, GeneralPolynomialStepper) and bool(
            jnp.any(symbol.imag != 0)
        ):
            _warn_at_caller(
                "wrap_additive uses the stock Exponax polynomial drift for complex "
                "symbols. Exponax 0.2.1 does not expose its ETDRK order or contour "
                "settings for reconstruction. The stock weights can reduce the "
                "deterministic order. See the Deviations from Exponax page.",
                SchemeScopeWarning,
            )
        self._propagator = jnp.exp(self.dt * symbol)
        spectrum = _resolve_spectrum(1.0, noise_spectrum)
        q = spectrum(-jnp.sum(derivative**2, axis=0, keepdims=True).real)
        if not mean_noise:
            q = q.at[(0,) * q.ndim].set(0)
        if self._zero_noise:
            self._amplitude = jnp.zeros_like(symbol.real)
        else:
            decay = jnp.where(q > 0, symbol.real, 0)
            self._amplitude = (
                sigma * jnp.sqrt(q * (self.dt * phi1(2 * self.dt * decay)) / self.dx**d)
            ).astype(symbol.real.dtype)
            if not np.isfinite(self._amplitude).all():
                raise ValueError("The additive convolution amplitude must be finite.")

    def _check_state(self, state, *, fourier):
        shape = (
            self._linear_symbol.shape
            if fourier
            else (1,) + (self.num_points,) * self.num_spatial_dims
        )
        dtype = self._linear_symbol.dtype if fourier else self._amplitude.dtype
        if (
            getattr(state, "shape", None) != shape
            or getattr(state, "dtype", None) != dtype
        ):
            raise ValueError(f"Expected state with shape {shape} and dtype {dtype}.")

    def _kick_spec(self):
        return jax.ShapeDtypeStruct(
            self._linear_symbol.shape, self._linear_symbol.dtype
        )

    def sample_increment(self, key: PRNGKeyArray) -> Array:
        """Draw a raw rFFT of the time-integrated additive noise."""
        shape = (1,) + (self.num_points,) * self.num_spatial_dims
        white = jax.random.normal(key, shape, dtype=self._amplitude.dtype)
        return self._amplitude * fft(white, num_spatial_dims=self.num_spatial_dims)

    def step_with_increment(self, u_hat: Array, increment: Array) -> Array:
        """Advance a raw rFFT state with the supplied convolution at step end."""
        self._check_state(u_hat, fourier=True)
        _validate_increment(increment, self._kick_spec())
        return self._stepper.step_fourier(u_hat) + increment

    def coarsen_increments(self, increments: Array) -> Array:
        """Combine at least two consecutive convolutions with the modal propagator."""
        _validate_increment(increments, self._kick_spec(), stacked=True)
        return _coarsen_additive(self._propagator, increments)

    def step_fourier(self, u_hat: Array, *, key: PRNGKeyArray) -> Array:
        """Advance the raw rFFT state with a keyed additive convolution."""
        if self._zero_noise:
            self._check_state(u_hat, fourier=True)
            return self._stepper.step_fourier(u_hat)
        return self.step_with_increment(u_hat, self.sample_increment(key))

    def step(self, u: Array, *, key: PRNGKeyArray) -> Array:
        """Advance one real field with a keyed additive convolution."""
        self._check_state(u, fourier=False)
        if self._zero_noise:
            return self._stepper.step(u)
        d = self.num_spatial_dims
        u_hat = self.step_fourier(fft(u, num_spatial_dims=d), key=key)
        return ifft(u_hat, num_spatial_dims=d, num_points=self.num_points)

    __call__ = step


def wrap_additive(
    stepper: GeneralLinearStepper,
    *,
    sigma: float,
    mean_noise: bool,
    noise_spectrum: Spectrum | None = None,
    linear_symbol: Array | None = None,
) -> StochasticGenericStepper:
    r"""Wrap a stock periodic scalar linear step with an exact additive convolution.

    For a drift eigenvalue $A_k$, the kick contributes variance
    $\sigma^2 q_k h\varphi_1(2h\,\mathrm{Re}\,A_k)$ to each real
    orthonormal Fourier coordinate. The grid and step width $h$ come
    from the deterministic stepper.

    Construct outside JAX transformations. The returned step and increment
    methods support JIT and batching. In d dimensions exponax counts the
    constant coefficient d times. Odd derivatives generally need odd grids.

    Args:
        stepper: A stock, single-channel exponax GeneralLinearStepper.
        sigma: Finite non-negative amplitude, in field units times the
            square root of box volume per unit time for unit spectral weights.
        mean_noise: Whether the spectrum may force the constant mode.
        noise_spectrum: Spectral power weights. Defaults to Matérn with alpha 1.
        linear_symbol: Optional explicit channel-first rFFT symbol. It must
            match the geometry, precision and coefficients of the stock step.

    Returns:
        A stepper with keyed physical and Fourier steps and raw rFFT replay.

    **Restrictions.**
    Requires a stock scalar linear stepper and a matching Hermitian symbol.
    Invalid configuration raises ValueError. Use the experimental wrapper
    for stock polynomial drift.
    """
    if type(stepper) is not GeneralLinearStepper:
        raise ValueError(
            "stepper must be a stock exponax GeneralLinearStepper. "
            "[structural] The core wrapper is limited to exact linear transitions. "
            "For GeneralPolynomialStepper use "
            f"exponax_spde.experimental.wrap_additive. See {_SCOPE_URL}"
        )
    return StochasticGenericStepper(
        stepper,
        sigma=sigma,
        mean_noise=mean_noise,
        noise_spectrum=noise_spectrum,
        linear_symbol=linear_symbol,
    )
