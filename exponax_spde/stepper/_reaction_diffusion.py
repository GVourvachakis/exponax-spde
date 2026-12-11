"""Experimental fixed-grid stochastic reaction–diffusion."""

from collections.abc import Callable
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from exponax import fft, ifft, spectral
from exponax.nonlin_fun import BaseNonlinearFun, ZeroNonlinearFun

from .._increments import _validate_increment
from .._warnings import NoiseRegularityWarning, _warn_at_caller
from ..noise import Matern, Spectrum, _resolve_spectrum
from ._base import _validate_noise_parameters, _warn_for_rough_noise
from ._joint_noise import (
    _coarsen_wiener,
    _ou_weights,
    _projected_point_rate,
    _sample_wiener,
    _wiener_amplitude,
    _WienerPair,
    _WienerTriple,
)
from ._taylor import _TaylorStepper, _validate_taylor


class _Reaction(BaseNonlinearFun):
    f: Callable = eqx.field(static=True)

    def __init__(self, d, n, fraction, f):
        super().__init__(d, n, dealiasing_fraction=fraction)
        self.f = f

    def __call__(self, u_hat):
        return self.fft(self.f(self.ifft(u_hat)))


class StochasticReactionDiffusion(_TaylorStepper):
    r"""Experimental scalar reaction–diffusion with periodic forcing.

    The drift is $\nu\Delta u+c u+f(u)$. ETDRK integrates the drift with orders
    1–4 and adds the exact linear stochastic convolution for additive noise.
    Multiplicative noise uses ETDRK order 1 with an unprojected Itô
    Euler–Maruyama kick advanced by the full linear propagator. The two
    Wagner–Platen choices use the first two derivatives of the reaction and
    correlated substep noise. Both are experimental at a fixed spectral grid.
    The Lie option for periodic 1-D and 2-D applies the pointwise reaction
    flow, then exact diffusion and its additive convolution.

    Args:
        num_spatial_dims: Number of spatial dimensions.
        domain_extent: Periodic side length along each axis.
        num_points: Number of points per spatial axis.
        dt: Time step.
        reaction: Pure elementwise JAX reaction with the same input and output shape.
            Required except for Lie splitting. The Wagner–Platen and Taylor
            schemes need two derivatives.
        reaction_flow: Pure, shape-preserving JAX flow ``Phi(u, h)`` of the whole
            reaction, forward-global on the noise-accessible state space. Required
            for Lie splitting and unsupported by the other schemes.
        diffusivity: Coefficient $\nu$ of the Laplacian.
        first_order_coefficient: Linear reaction coefficient $c$. BJK Assumption 1
            requires $\nu|k|^2-c>0$ for every retained mode, hence $c<0$
            on the full periodic grid. Pass 0 for Lie splitting.
        scheme: "etdrk", "ewp", "ewp_ou", "lie" or "etdrk_taylor". The last
            adds integrated-Wiener and trace corrections to ETDRK at orders 2–4.
        order: ETDRK drift order. Leave at 1 for Lie and Wagner–Platen.
        dealiasing_fraction: Fraction retained on input and output of
            nonlinear evaluations. Use None for unmasked products. Lie splitting
            requires None and applies an unprojected collocation flow.
        sigma: Physical noise intensity. For multiplicative noise this scales
            the kick, not the sampled increment.
        noise_alpha: Matérn exponent if no explicit spectrum is supplied.
        noise_spectrum: Explicit noise spectrum.
        mean_noise: Whether to force the spatial mean.
        noise_type: "additive" or "multiplicative". Multiplicative noise
            requires scheme="etdrk" and order=1, without taming or Milstein.
        noise_symmetry: Must be None.
        boundary: Must be None or "periodic".

    Restrictions
    Structural: Wagner–Platen has fixed additive stages and Taylor uses the
    additive convolution. Only Lie uses a reaction flow, with no projection
    in the reaction substep and a diffusion-only symbol. Reaction-specific:
    the Lie flow must advance the whole reaction, and taming is validated
    only for the Allen–Cahn cubic. Not yet validated: generic Lie beyond two
    dimensions, generic multiplicative ETDRK orders above one, Milstein,
    or bounded or reflected geometry.
    """

    diffusivity: float
    first_order_coefficient: float
    _reaction: _Reaction | ZeroNonlinearFun
    _reaction_flow: Callable | None = eqx.field(static=True)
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
        reaction: Callable | None = None,
        reaction_flow: Callable | None = None,
        diffusivity: float = 0.1,
        first_order_coefficient: float = -1.0,
        scheme: Literal["etdrk", "ewp", "ewp_ou", "lie", "etdrk_taylor"] = "etdrk",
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
        if scheme not in ("etdrk", "ewp", "ewp_ou", "lie", "etdrk_taylor"):
            raise ValueError(
                "scheme must be 'etdrk', 'ewp', 'ewp_ou', 'lie' or 'etdrk_taylor'."
            )
        if noise_type not in ("additive", "multiplicative"):
            raise ValueError("noise_type must be 'additive' or 'multiplicative'.")
        if noise_type == "multiplicative":
            if scheme in ("lie", "ewp", "ewp_ou", "etdrk_taylor"):
                raise ValueError(
                    f"{scheme} requires additive noise."
                    " [structural] These stages use additive convolution and do not "
                    "implement a multiplicative split or Taylor correction. See "
                    "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
                )
            if order != 1:
                raise ValueError(
                    "Multiplicative Euler–Maruyama requires order=1. [not yet "
                    "validated] Generic multiplicative parity above order one is "
                    "deferred to #174 PR-3. See "
                    "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
                )
        if scheme == "etdrk_taylor":
            _validate_taylor(order, noise_symmetry)
        if order not in (1, 2, 3, 4) or (scheme in ("ewp", "ewp_ou") and order != 1):
            raise ValueError(
                "Use order=1–4 for ETDRK or leave order=1 for EWP. [structural] The "
                "additive Wagner–Platen formulas have fixed stages. See "
                "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
            )
        if noise_symmetry is not None or boundary not in (None, "periodic"):
            raise ValueError(
                "Use a periodic boundary and noise_symmetry=None. [not yet validated] "
                "Generic scalar forcing has only been validated on unreflected "
                "periodic grids. See "
                "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
            )
        d, n = num_spatial_dims, num_points
        if scheme == "lie":
            if order != 1:
                raise ValueError(
                    "Lie splitting requires order=1. [structural] Lie composes one "
                    "reaction flow with one exact diffusion step. See "
                    "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
                )
            if d not in (1, 2):
                raise ValueError(
                    "Lie splitting supports only one or two dimensions. [not yet "
                    "validated] Only one- and two-dimensional generic Lie parity "
                    "fixtures are validated. See "
                    "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
                )
            if reaction is not None or not callable(reaction_flow):
                raise ValueError(
                    "Lie splitting requires reaction_flow and no reaction drift. "
                    "[reaction-specific] The supplied flow must advance the entire "
                    "pointwise reaction without an additional reaction drift. See "
                    "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
                )
            if first_order_coefficient != 0:
                raise ValueError(
                    "Lie splitting requires first_order_coefficient=0. [structural] "
                    "The diffusion-only substep must not count any reaction twice. "
                    "See "
                    "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
                )
            if dealiasing_fraction is not None:
                raise ValueError(
                    "Lie splitting requires dealiasing_fraction=None. [structural] "
                    "The reaction substep is a collocation flow rather than a "
                    "projected reaction integrator. See "
                    "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
                )
        else:
            if reaction_flow is not None:
                raise ValueError(
                    "reaction_flow requires scheme='lie'. [structural] ETDRK and "
                    "Wagner–Platen use the reaction drift rather than its flow. See "
                    "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
                )
            if not callable(reaction):
                raise ValueError("reaction must be a pure elementwise JAX callable.")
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
        self._reaction_flow = reaction_flow
        self._reaction = (
            ZeroNonlinearFun(d, n)
            if scheme == "lie"
            else _Reaction(d, n, dealiasing_fraction, reaction)
        )
        super().__init__(
            d,
            domain_extent,
            n,
            dt,
            num_channels=1,
            order=0 if scheme in ("ewp", "ewp_ou", "lie") else order,
        )
        if noise_type == "additive":
            self._prepare_additive_noise(sigma, spectrum, mean_noise=mean_noise)
        else:
            if concrete:
                _warn_for_rough_noise(
                    d,
                    sigma,
                    diffusivity,
                    spectrum.decay_exponent,
                    "This multiplicative spectrum is too rough for the classical "
                    "continuum product. A finite-grid collocation model is available.",
                )
            self.sigma = sigma
            self.noise_type = noise_type
            self.use_milstein = False
            self._set_noise_spectrum(spectrum)
            derivative = spectral.build_derivative_operator(d, domain_extent, n)
            self._prepare_noise(
                self._build_linear_operator(derivative).real,
                derivative,
                d,
                domain_extent,
                n,
                dt,
                mean_noise=mean_noise,
                noise_symmetry=None,
            )
        self._prepare_taylor()
        self._wiener_amplitude = None
        self._point_rate = None
        self._half_propagator = None
        self._regression = None
        if scheme in ("ewp", "ewp_ou"):
            derivative = spectral.build_derivative_operator(d, domain_extent, n)
            self._wiener_amplitude = _wiener_amplitude(self, derivative)
            self._point_rate = _projected_point_rate(
                self._wiener_amplitude, self._reaction, d, n
            )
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

    def _taylor_trace(self, nonlinear, u_hat, point_rate):
        y = nonlinear.ifft(u_hat)
        unit = jnp.ones_like(y)

        def derivative(u):
            return jax.jvp(nonlinear.f, (u,), (unit,))[1]

        _, second = jax.jvp(derivative, (y,), (unit,))
        return nonlinear.fft(second * point_rate)

    def _increment_signature(self):
        leaf = super()._increment_signature()
        if self.scheme == "ewp":
            return _WienerPair(leaf, leaf)
        if self.scheme == "ewp_ou":
            return _WienerTriple(leaf, leaf, leaf)
        return leaf

    def sample_increment(self, key):
        """Draw an OU array, a sigma-free Wiener array or joint raw rFFT increments."""
        if self.scheme in ("etdrk", "lie", "etdrk_taylor"):
            return super().sample_increment(key)

        d, n, h = self.num_spatial_dims, self.num_points, self.dt
        return _sample_wiener(key, d, n, h, self._wiener_amplitude, self._regression)

    def coarsen_increments(self, increments):
        """Combine successive fine increments along every leaf's leading axis."""
        if self.scheme in ("etdrk", "lie", "etdrk_taylor"):
            return super().coarsen_increments(increments)

        _validate_increment(increments, self._increment_signature(), stacked=True)
        return _coarsen_wiener(increments, self.dt, self._propagator)

    def step_with_increment(self, u_hat, increment):
        """Advance the spectral state with the supplied increment."""
        if self.scheme == "lie":
            d, n = self.num_spatial_dims, self.num_points
            u = ifft(u_hat, num_spatial_dims=d, num_points=n)
            u_hat = fft(self._reaction_flow(u, self.dt), num_spatial_dims=d)

        if self.scheme in ("etdrk", "lie", "etdrk_taylor"):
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
