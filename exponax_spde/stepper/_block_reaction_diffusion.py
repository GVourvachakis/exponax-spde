"""Experimental amplitude equations on the private Fourier block kernel."""

from operator import index

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from exponax import fft, ifft, spectral
from jaxtyping import Array, PRNGKeyArray

from .._cutoff import _warn_periodic_cutoff
from .._increments import _validate_increment
from .._scope import _SCOPE_URL
from .._warnings import NoiseRegularityWarning, _warn_at_caller
from .._wick import _validate_wick_variance
from ..noise import _resolve_spectrum
from ._block_linear import (
    _adjoint,
    _exponential,
    _kick_covariance,
    _kick_factor,
    _phi,
    _roll_blocks,
    _validate_reality,
)
from ._reaction_diffusion_system import _SystemReaction


def _apply(matrix, state):
    return jnp.einsum("...ij,j...->i...", matrix, state)


class _BlockReactionDiffusion(eqx.Module):
    """Private periodic ETDRK system with an independent channel pair per mode."""

    _propagator: Array
    _half_propagator: Array | None
    _weights: tuple[Array, ...]
    _factor: Array
    _drift: _SystemReaction | None
    _zero_noise: bool = eqx.field(static=True)
    _order: int = eqx.field(static=True)
    num_spatial_dims: int = eqx.field(static=True)
    domain_extent: float = eqx.field(static=True)
    num_points: int = eqx.field(static=True)
    num_channels: int = eqx.field(static=True)
    dt: float = eqx.field(static=True)
    dx: float = eqx.field(static=True)

    def __init__(self, d, length, n, dt, coefficients, reaction, order, fraction):
        d, n, order = index(d), index(n), index(order)
        if not (1 <= d <= 3 and n >= 2 and 1 <= order <= 4):
            raise ValueError(
                "Expected 1–3 spatial dimensions, at least two points and order 1–4. "
                "[not yet validated] The block path covers periodic dimensions "
                f"one through three and ETDRK orders one through four. See {_SCOPE_URL}"
            )
        if not (np.isfinite(length) and length > 0 and np.isfinite(dt) and dt > 0):
            raise ValueError("domain_extent and dt must be finite and positive.")
        if fraction is not None and not (np.isfinite(fraction) and 0 < fraction <= 1):
            raise ValueError("dealiasing_fraction must be in (0, 1] or None.")

        self.num_spatial_dims, self.num_points, self.num_channels = d, n, 2
        self.domain_extent, self.dt, self.dx = (
            float(length),
            float(dt),
            float(length / n),
        )
        self._order = order
        derivative = spectral.build_derivative_operator(d, length, n)
        wave_sq = -spectral.build_laplace_operator(derivative).real
        blocks, power = map(np.asarray, coefficients(wave_sq))
        shape = (n,) * (d - 1) + (n // 2 + 1, 2, 2)
        for array in (blocks, power):
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError(f"Expected finite modal arrays with shape {shape}.")
            _validate_reality(array, n, d)
        if not np.array_equal(power, _adjoint(power)):
            raise ValueError("Block forcing power must be Hermitian.")

        complex_dtype = jnp.result_type(1j)
        scaled = dt * blocks
        self._propagator = jnp.asarray(_exponential(scaled), dtype=complex_dtype)
        self._half_propagator = None
        self._weights = ()
        self._drift = None
        if reaction is not None:
            self._drift = _SystemReaction(d, n, fraction, reaction)
            _warn_periodic_cutoff(blocks, fraction, n, length, block=True)
            phi1 = _phi(scaled, 1)
            if order == 1:
                weights = (dt * phi1,)
            elif order == 2:
                weights = (dt * phi1, dt * _phi(scaled, 2))
            else:
                self._half_propagator = jnp.asarray(
                    _exponential(scaled / 2), dtype=complex_dtype
                )
                half_weight = (dt / 2) * _phi(scaled / 2, 1)
                phi2, phi3 = _phi(scaled, 2), _phi(scaled, 3)
                weights = (
                    half_weight,
                    dt * phi1,
                    dt * (phi1 - 3 * phi2 + 4 * phi3),
                    dt * (2 * phi2 - 4 * phi3),
                    dt * (4 * phi3 - phi2),
                )
            self._weights = tuple(jnp.asarray(w, dtype=complex_dtype) for w in weights)

        covariance = _kick_covariance(blocks, power, dt)
        if not np.isfinite(covariance).all():
            raise ValueError("The convolution covariance must be finite.")
        self._factor = jnp.asarray(
            _kick_factor(covariance) / self.dx ** (d / 2), dtype=complex_dtype
        )
        self._zero_noise = not np.any(power)
        if not np.isfinite(self._propagator).all():
            raise ValueError("The linear propagator must be finite.")

    def _spec(self):
        shape = (2,) + self._propagator.shape[:-2]
        return jax.ShapeDtypeStruct(shape, self._propagator.dtype)

    def _shape(self):
        return (2,) + (self.num_points,) * self.num_spatial_dims

    def _advance(self, state, *, reaction_args=()):
        propagated = _apply(self._propagator, state)
        if self._drift is None:
            return propagated
        initial = self._drift(state, *reaction_args)
        if self._order == 1:
            return propagated + _apply(self._weights[0], initial)
        if self._order == 2:
            first, second = self._weights
            stage = propagated + _apply(first, initial)
            return stage + _apply(second, self._drift(stage, *reaction_args) - initial)

        half_weight, full_weight, w0, wm, w1 = self._weights
        half = _apply(self._half_propagator, state)
        early = half + _apply(half_weight, initial)
        middle = self._drift(early, *reaction_args)
        if self._order == 3:
            end = propagated + _apply(full_weight, 2 * middle - initial)
            middle_sum = 2 * middle
        else:
            midpoint = half + _apply(half_weight, middle)
            second_middle = self._drift(midpoint, *reaction_args)
            end = _apply(self._half_propagator, early) + _apply(
                half_weight, 2 * second_middle - initial
            )
            middle_sum = middle + second_middle
        return (
            propagated
            + _apply(w0, initial)
            + _apply(wm, middle_sum)
            + _apply(w1, self._drift(end, *reaction_args))
        )

    def sample_increment(self, key: PRNGKeyArray) -> Array:
        """Sample the joint end-of-step kick in raw rFFT coordinates."""
        spec = self._spec()
        if self._zero_noise:
            return jnp.zeros(spec.shape, spec.dtype)
        white = jax.random.normal(key, self._shape(), dtype=self._factor.real.dtype)
        return _apply(self._factor, fft(white, num_spatial_dims=self.num_spatial_dims))

    def step_with_increment(self, u_hat: Array, increment: Array) -> Array:
        """Advance the Fourier state using a supplied end-of-step kick."""
        spec = self._spec()
        _validate_increment(u_hat, spec)
        _validate_increment(increment, spec)
        return self._advance(u_hat) + increment

    def coarsen_increments(self, increments: Array) -> Array:
        """Combine fine kicks with the powers of the block propagator."""
        spec = self._spec()
        _validate_increment(increments, spec, stacked=True)

        def combine(state, increment):
            return _apply(self._propagator, state) + increment, None

        total, _ = jax.lax.scan(combine, jnp.zeros(spec.shape, spec.dtype), increments)
        return total

    def step_fourier(self, u_hat: Array, *, key: PRNGKeyArray) -> Array:
        """Advance the raw Fourier state with the sampled kick."""
        if self._zero_noise:
            _validate_increment(u_hat, self._spec())
            return self._advance(u_hat)
        return self.step_with_increment(u_hat, self.sample_increment(key))

    def _validate_state(self, u):
        shape, dtype = self._shape(), self._factor.real.dtype
        if getattr(u, "shape", None) != shape or getattr(u, "dtype", None) != dtype:
            raise ValueError(f"Expected state with shape {shape} and dtype {dtype}.")

    def step(self, u: Array, *, key: PRNGKeyArray) -> Array:
        """Advance a real state with leading real and imaginary channels."""
        self._validate_state(u)
        d = self.num_spatial_dims
        u_hat = self.step_fourier(fft(u, num_spatial_dims=d), key=key)
        return ifft(u_hat, num_spatial_dims=d, num_points=self.num_points)

    __call__ = step


class StochasticComplexGinzburgLandau(_BlockReactionDiffusion):
    r"""Experimental periodic complex Ginzburg–Landau equation.

    The state is $(\operatorname{Re} A,\operatorname{Im} A)$. The generator
    is $\mu+(1+i\alpha)\Delta$ and the drift is $-g(1+i\beta)|A|^2A$.
    The shared spectrum $q(k)$ and amplitude sigma give complex forcing
    rate $q_C(k)=\sigma^2 q(k)$ with rate $q_R(k)=q_C(k)/2$ in either
    real channel. The common mean switch controls both channels.

    Args:
        num_spatial_dims (int): Number of spatial dimensions (one through three).
        domain_extent (float): Side length of the periodic box.
        num_points (int): Points along each axis.
        dt (float): Time step width.
        mu (float): Real linear growth coefficient.
        alpha (float): Imaginary part of the diffusion coefficient.
        beta (float): Imaginary part of the cubic relative to its real part.
        g (float): Non-negative cubic saturation. Zero gives the linear limit.
        order (int): Deterministic exponential Runge–Kutta order (one through four).
        dealiasing_fraction (float or None): Fraction of modes retained for the cubic.
        sigma (float): Non-negative complex noise amplitude.
        mean_noise (bool): Whether to force the zero mode in both channels.
        noise_alpha (float): Matérn exponent used without an explicit spectrum.
        noise_spectrum (Spectrum or None): Shared spectrum for circular additive noise.
        wick_variance (float or None): Total complex variance for the opt-in Wick drift.

    Restrictions
    The cubic must saturate or be absent. For positive linear regularity in d
    dimensions require a Matérn exponent above d/2 − 1. This warning screen
    does not establish a nonlinear continuum limit. The opt-in Wick drift
    shifts the generator by $2gc(1+i\beta)$ in one or two dimensions.
    """

    def __init__(
        self,
        num_spatial_dims,
        domain_extent,
        num_points,
        dt,
        *,
        mu=0.0,
        alpha=0.0,
        beta=0.0,
        g=1.0,
        order=2,
        dealiasing_fraction=0.5,
        sigma=0.1,
        mean_noise=False,
        noise_alpha=1.0,
        noise_spectrum=None,
        wick_variance=None,
    ):
        wick_variance = _validate_wick_variance(wick_variance, num_spatial_dims)
        for name, value in (
            ("mu", mu),
            ("alpha", alpha),
            ("beta", beta),
            ("g", g),
            ("sigma", sigma),
        ):
            scalar = np.asarray(value)
            if (
                scalar.ndim != 0
                or scalar.dtype.kind not in "iuf"
                or not np.isfinite(scalar)
            ):
                raise ValueError(f"{name} must be a finite real scalar.")
        if g < 0:
            raise ValueError(
                "g must be non-negative. [reaction-specific] The amplitude preset "
                f"uses cubic saturation or its linear limit. See {_SCOPE_URL}"
            )
        if sigma < 0 or not isinstance(mean_noise, (bool, np.bool_)):
            raise ValueError(
                "sigma must be non-negative and mean_noise must be a bool."
            )
        mu, alpha, beta, g, sigma = map(float, (mu, alpha, beta, g, sigma))
        shift = 2 * g * wick_variance if wick_variance else 0
        spectrum = _resolve_spectrum(noise_alpha, noise_spectrum)

        def coefficients(wave):
            k_sq = np.asarray(wave[0], dtype=float)
            rotation = np.array([[0, 1], [-1, 0]])
            symbol = (mu - k_sq)[..., None, None] * np.eye(2)
            symbol += (alpha * k_sq)[..., None, None] * rotation
            if shift:
                symbol += shift * (np.eye(2) - beta * rotation)
            power = np.asarray(spectrum(wave)[0], dtype=float) * (sigma**2 / 2)
            if not np.isfinite(power).all() or np.any(power < 0):
                raise ValueError("noise_spectrum must have finite non-negative power.")
            if not mean_noise:
                power[(0,) * num_spatial_dims] = 0
            return symbol, power[..., None, None] * np.eye(2)

        def cubic(state):
            u, v = state
            return -g * (u**2 + v**2) * jnp.stack((u - beta * v, v + beta * u))

        super().__init__(
            num_spatial_dims,
            domain_extent,
            num_points,
            dt,
            coefficients,
            cubic if g else None,
            order,
            dealiasing_fraction,
        )
        if (
            self.num_spatial_dims >= 2
            and sigma != 0
            and spectrum.decay_exponent <= self.num_spatial_dims - 2
        ):
            _warn_at_caller(
                "Complex Ginzburg–Landau forcing fails the continuum regularity "
                "screen. [mathematical] Rough forcing can require renormalisation "
                f"of the cubic (Hoshino, Inahama and Naganuma, 2017). See {_SCOPE_URL}",
                NoiseRegularityWarning,
            )


class StochasticNewellWhiteheadSegel(_BlockReactionDiffusion):
    r"""Experimental two-dimensional roll envelope along the first axis.

    The real and imaginary channels represent $A$ with generator
    $\mu+4(\partial_X-(i/2)\partial_Y^2)^2$ and cubic $-g|A|^2A$.
    The first-axis odd symbol vanishes at its Nyquist index. One shared
    spectrum $s(k)$ gives complex forcing rate $q_C(k)=\sigma^2s(k)$ and
    real-channel rate $q_R(k)=q_C(k)/2$.

    Args:
        num_spatial_dims (int): Spatial dimension, which must be two.
        domain_extent (float): Side length of the square periodic box.
        num_points (int): Points along each axis.
        dt (float): Time step width.
        mu (float): Linear growth coefficient.
        g (float): Non-negative cubic saturation. Zero gives the linear limit.
        order (int): Deterministic exponential Runge–Kutta order (one through four).
        dealiasing_fraction (float or None): Fraction of modes retained for the cubic.
        sigma (float): Non-negative complex noise amplitude.
        mean_noise (bool): Whether to force the zero mode in both channels.
        noise_alpha (float): Matérn exponent used without an explicit spectrum.
        noise_spectrum (Spectrum or None): Shared spectrum for circular additive noise.

    Restrictions
    The operator uses distinct longitudinal and transverse axes. The
    cubic uses saturation or its linear limit. The linear regularity
    screen requires Matérn exponent above 1/4 along the weakly damped
    parabola. The degenerate roll symbol has no established Wick renormalisation,
    so `wick_variance` must stay at its default `None`.
    """

    def __init__(
        self,
        num_spatial_dims,
        domain_extent,
        num_points,
        dt,
        *,
        mu=0.0,
        g=3.0,
        order=2,
        dealiasing_fraction=0.5,
        sigma=0.1,
        mean_noise=False,
        noise_alpha=1.0,
        noise_spectrum=None,
        wick_variance=None,
    ):
        if wick_variance is not None:
            raise ValueError(
                "Newell–Whitehead–Segel Wick drift is unsupported. [mathematical] "
                "There is no established Wick renormalisation for the degenerate "
                f"roll operator. See {_SCOPE_URL}"
            )
        if index(num_spatial_dims) != 2:
            raise ValueError(
                "StochasticNewellWhiteheadSegel requires two dimensions. "
                "[structural] The roll operator uses distinct longitudinal and "
                f"transverse axes. See {_SCOPE_URL}"
            )
        for name, value in (("mu", mu), ("g", g), ("sigma", sigma)):
            scalar = np.asarray(value)
            if (
                scalar.ndim != 0
                or scalar.dtype.kind not in "iuf"
                or not np.isfinite(scalar)
            ):
                raise ValueError(f"{name} must be a finite real scalar.")
        if g < 0:
            raise ValueError(
                "g must be non-negative. [reaction-specific] The amplitude preset "
                f"uses cubic saturation or its linear limit. See {_SCOPE_URL}"
            )
        if sigma < 0 or not isinstance(mean_noise, (bool, np.bool_)):
            raise ValueError(
                "sigma must be non-negative and mean_noise must be a bool."
            )
        mu, g, sigma = map(float, (mu, g, sigma))
        spectrum = _resolve_spectrum(noise_alpha, noise_spectrum)

        def coefficients(wave):
            blocks = _roll_blocks(wave.shape[1], domain_extent, mu)
            power = np.asarray(spectrum(wave)[0], dtype=float) * (sigma**2 / 2)
            if not np.isfinite(power).all() or np.any(power < 0):
                raise ValueError("noise_spectrum must have finite non-negative power.")
            if not mean_noise:
                power[0, 0] = 0
            return blocks, power[..., None, None] * np.eye(2)

        def cubic(state):
            u, v = state
            return -g * (u**2 + v**2) * state

        super().__init__(
            2,
            domain_extent,
            num_points,
            dt,
            coefficients,
            cubic if g else None,
            order,
            dealiasing_fraction,
        )
        if sigma != 0 and spectrum.decay_exponent <= 0.5:
            _warn_at_caller(
                "Newell–Whitehead–Segel forcing fails the linear regularity screen. "
                "[mathematical] Weakly damped roll modes require spectral decay "
                "faster than power 1/2. For related renormalised equations see "
                "Da Prato and Debussche (2003) and Hoshino, Inahama and Naganuma "
                f"(2017). See {_SCOPE_URL}",
                NoiseRegularityWarning,
            )
