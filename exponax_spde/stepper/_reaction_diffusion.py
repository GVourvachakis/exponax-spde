"""Experimental fixed-grid additive reaction–diffusion steppers."""

from collections.abc import Callable
from fractions import Fraction
from math import factorial
from typing import Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from exponax import fft, spectral
from exponax.nonlin_fun import BaseNonlinearFun

from .._increments import _validate_increment
from .._warnings import NoiseRegularityWarning, _warn_at_caller
from ..noise import Matern, Spectrum, _resolve_spectrum
from ._base import (
    _BaseStochasticStepper,
    _coarsen_additive,
    _validate_noise_parameters,
    phi1,
)


class _WienerPair(NamedTuple):
    delta_w: jax.Array
    time_integral: jax.Array


class _WienerTriple(NamedTuple):
    delta_w: jax.Array
    time_integral: jax.Array
    convolution: jax.Array


def _ou_taylor_coefficients():
    # Project exp(z t) onto the orthonormal pair (1, sqrt(3)(2t-1)).
    a = tuple(Fraction(1, factorial(n + 1)) for n in range(19))
    b = tuple(a[n] * Fraction(n, n + 2) for n in range(19))
    residual = tuple(
        2**n * a[n] - sum(a[i] * a[n - i] + 3 * b[i] * b[n - i] for i in range(n + 1))
        for n in range(4, 19)
    )
    return tuple(map(float, b[1:])), tuple(map(float, residual))


_OU_B, _OU_RESIDUAL = _ou_taylor_coefficients()


def _ou_weights(z):
    """Regression weights and residual deviation for the unit-interval OU kernel."""
    small = jnp.abs(z) <= 1
    t = jnp.where(small, z, 0)
    safe = jnp.where(small, 1, z)
    a = phi1(z)
    a_safe = phi1(safe)
    root_three = jnp.sqrt(jnp.asarray(3, dtype=z.dtype))
    b = root_three * (2 * jnp.exp(safe) - (safe + 2) * a_safe) / safe
    residual = phi1(2 * safe) - a_safe**2 - b**2
    b_series = root_three * t * jnp.polyval(jnp.asarray(_OU_B[::-1], z.dtype), t)
    # At zero the residual starts at z⁴/720. Factor out z² before sqrt.
    sd_series = t**2 * jnp.sqrt(
        jnp.polyval(jnp.asarray(_OU_RESIDUAL[::-1], z.dtype), t)
    )
    return (
        a,
        jnp.where(small, b_series, b),
        jnp.where(small, sd_series, jnp.sqrt(jnp.maximum(residual, 0))),
    )


class _Reaction(BaseNonlinearFun):
    f: Callable = eqx.field(static=True)

    def __init__(self, d, n, fraction, f):
        super().__init__(d, n, dealiasing_fraction=fraction)
        self.f = f

    def __call__(self, u_hat):
        return self.fft(self.f(self.ifft(u_hat)))


class StochasticReactionDiffusion(_BaseStochasticStepper):
    r"""Experimental scalar reaction–diffusion with additive periodic forcing.

    The drift is $\nu\Delta u+c u+f(u)$. ETDRK integrates the drift with orders
    1–4 and adds the exact linear stochastic convolution. The two
    Wagner–Platen choices use the first two derivatives of the reaction and
    correlated substep noise. Both are experimental at a fixed spectral grid.

    Args:
        num_spatial_dims: Number of spatial dimensions.
        domain_extent: Periodic side length along each axis.
        num_points: Number of points per spatial axis.
        dt: Time step.
        reaction: Pure elementwise JAX reaction with the same input and output shape.
            The Wagner–Platen schemes need two derivatives.
        diffusivity: Coefficient $\nu$ of the Laplacian.
        first_order_coefficient: Linear reaction coefficient $c$. BJK Assumption 1
            requires $\nu|k|^2-c>0$ for every retained mode, hence $c<0$
            on the full periodic grid.
        scheme: "etdrk", "ewp" or "ewp_ou". The last uses the exact OU kick.
        order: ETDRK drift order. Leave at 1 for the Wagner–Platen schemes.
        dealiasing_fraction: Fraction retained on input and output of
            nonlinear evaluations. Use None for unmasked products.
        sigma: Physical noise intensity.
        noise_alpha: Matérn exponent if no explicit spectrum is supplied.
        noise_spectrum: Explicit noise spectrum.
        mean_noise: Whether to force the spatial mean.
        noise_type: Must be "additive".
        noise_symmetry: Must be None.
        boundary: Must be None or "periodic".
    """

    diffusivity: float
    first_order_coefficient: float
    scheme: str = eqx.field(static=True)
    _reaction: _Reaction
    _wiener_amplitude: jax.Array | None
    _point_rate: jax.Array | None
    _half_propagator: jax.Array | None
    _regression: tuple[jax.Array, jax.Array, jax.Array] | None

    def __init__(
        self,
        num_spatial_dims: int,
        domain_extent: float,
        num_points: int,
        dt: float,
        *,
        reaction: Callable,
        diffusivity: float = 0.1,
        first_order_coefficient: float = -1.0,
        scheme: Literal["etdrk", "ewp", "ewp_ou"] = "etdrk",
        order: int = 1,
        dealiasing_fraction: float | None = 0.5,
        sigma: float = 0.1,
        noise_alpha: float = 1.0,
        noise_spectrum: Spectrum | None = None,
        mean_noise: bool = True,
        noise_type: str = "additive",
        noise_symmetry: str | None = None,
        boundary: str | None = None,
    ):
        if scheme not in ("etdrk", "ewp", "ewp_ou"):
            raise ValueError("scheme must be 'etdrk', 'ewp' or 'ewp_ou'.")
        if order not in (1, 2, 3, 4) or (scheme != "etdrk" and order != 1):
            raise ValueError("Use order=1–4 for ETDRK or leave order=1 for EWP.")
        if noise_type != "additive":
            raise ValueError("StochasticReactionDiffusion requires additive noise.")
        if noise_symmetry is not None or boundary not in (None, "periodic"):
            raise ValueError("Use a periodic boundary and noise_symmetry=None.")
        if not callable(reaction):
            raise ValueError("reaction must be a pure elementwise JAX callable.")
        d, n = num_spatial_dims, num_points
        concrete = _validate_noise_parameters(
            (
                ("sigma", sigma),
                ("noise_alpha", noise_alpha),
                ("diffusivity", diffusivity),
            )
        )
        spectrum = _resolve_spectrum(noise_alpha, noise_spectrum)
        if (
            concrete
            and sigma != 0
            and scheme == "ewp"
            and isinstance(spectrum, Matern)
            and not isinstance(spectrum.alpha, jax.core.Tracer)
            and spectrum.alpha < 2 + d / 2
        ):
            _warn_at_caller(
                "The full EWP noise regularity condition requires Matérn alpha "
                "at least 2+d/2. Expect reduced order with rougher noise.",
                NoiseRegularityWarning,
            )
        self.scheme = scheme
        self.diffusivity = diffusivity
        self.first_order_coefficient = first_order_coefficient
        self._reaction = _Reaction(d, n, dealiasing_fraction, reaction)
        super().__init__(
            d,
            domain_extent,
            n,
            dt,
            num_channels=1,
            order=order if scheme == "etdrk" else 0,
        )
        self._prepare_additive_noise(sigma, spectrum, mean_noise=mean_noise)
        self._wiener_amplitude = None
        self._point_rate = None
        self._half_propagator = None
        self._regression = None
        if scheme != "etdrk":
            derivative = spectral.build_derivative_operator(d, domain_extent, n)
            k_sq = -jnp.sum(derivative**2, axis=0, keepdims=True).real
            q = spectrum(k_sq)
            if not mean_noise:
                q = q.at[(0,) * q.ndim].set(0)
            self._wiener_amplitude = sigma * jnp.sqrt(q / self.dx**d)
            weights = jnp.full(q.shape[-1], 2).at[0].set(1)
            if n % 2 == 0:
                weights = weights.at[-1].set(1)
            amplitude = self._wiener_amplitude
            if self._reaction.dealiasing_mask is not None:
                amplitude = self._reaction.dealias(amplitude)
            self._point_rate = jnp.sum(weights * amplitude**2) / n**d
            self._half_propagator = jnp.exp(0.5 * dt * self._linear_symbol)
            if scheme == "ewp_ou":
                self._regression = _ou_weights(dt * self._linear_symbol)

    def _build_linear_operator(self, derivative_operator):
        return (
            self.diffusivity * spectral.build_laplace_operator(derivative_operator)
            + self.first_order_coefficient
        )

    def _build_nonlinear_fun(self, derivative_operator):
        return self._reaction

    def _increment_signature(self):
        leaf = super()._increment_signature()
        if self.scheme == "ewp":
            return _WienerPair(leaf, leaf)
        if self.scheme == "ewp_ou":
            return _WienerTriple(leaf, leaf, leaf)
        return leaf

    def sample_increment(self, key):
        """Draw the OU array or a tuple of correlated raw rFFT increments."""
        if self.scheme == "etdrk":
            return super().sample_increment(key)

        d, n, h = self.num_spatial_dims, self.num_points, self.dt
        amplitude = self._wiener_amplitude

        def white(subkey):
            sample = jax.random.normal(subkey, (1,) + (n,) * d, dtype=amplitude.dtype)
            return amplitude * fft(sample, num_spatial_dims=d)

        first, second, third = jax.random.split(key, 3)
        x, y = white(first), white(second)
        root_h = jnp.sqrt(jnp.asarray(h, dtype=amplitude.dtype))
        delta_w = root_h * x
        integral = (h * root_h / 2) * (x + y / jnp.sqrt(3.0))
        if self.scheme == "ewp":
            return _WienerPair(delta_w, integral)
        a, b, sd = self._regression
        convolution = root_h * (a * x + b * y + sd * white(third))
        return _WienerTriple(delta_w, integral, convolution)

    def coarsen_increments(self, increments):
        """Combine successive fine increments along every leaf's leading axis."""
        if self.scheme == "etdrk":
            return super().coarsen_increments(increments)

        _validate_increment(increments, self._increment_signature(), stacked=True)
        dw = increments.delta_w
        count = dw.shape[0]
        offsets = jnp.arange(count - 1, -1, -1).reshape((count,) + (1,) * (dw.ndim - 1))
        delta_w = jnp.sum(dw, axis=0)
        integral = jnp.sum(increments.time_integral + self.dt * offsets * dw, axis=0)
        if self.scheme == "ewp":
            return _WienerPair(delta_w, integral)
        convolution = _coarsen_additive(self._propagator, increments.convolution)
        return _WienerTriple(delta_w, integral, convolution)

    def step_with_increment(self, u_hat, increment):
        """Advance the spectral state with the supplied increment."""
        if self.scheme == "etdrk":
            return super().step_with_increment(u_hat, increment)

        _validate_increment(increment, self._increment_signature())
        h, linear, reaction = self.dt, self._linear_symbol, self._reaction
        y = reaction.ifft(u_hat)

        def value_and_prime(value):
            return jax.jvp(reaction.f, (value,), (jnp.ones_like(value),))

        (f, prime), (_, second) = jax.jvp(value_and_prime, (y,), (jnp.ones_like(y),))
        tangent = reaction.ifft(
            (h**2 / 2) * (linear * u_hat + reaction.fft(f)) + increment.time_integral
        )
        taylor = reaction.fft(
            h * f + prime * tangent + (h**2 / 4) * second * self._point_rate
        )
        drift = self._propagator * u_hat
        if self.scheme == "ewp":
            noise = increment.delta_w + linear * (
                increment.time_integral - (h / 2) * increment.delta_w
            )
            return drift + self._half_propagator * (taylor + noise)
        return drift + self._half_propagator * taylor + increment.convolution
