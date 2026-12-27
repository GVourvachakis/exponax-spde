"""Periodic stochastic Benjamin–Bona–Mahony equation."""

from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from exponax import spectral
from exponax.nonlin_fun import ConvectionNonlinearFun

from .._cutoff import _nonlinear_fraction
from .._scope import _SCOPE_URL
from .._warnings import NoiseRegularityWarning, _warn_at_caller
from ..noise import Spectrum, _resolve_spectrum
from ._base import _BaseStochasticStepper, _validate_noise_parameters
from ._complex_etdrk import _make_etdrk


class StochasticBenjaminBonaMahony(_BaseStochasticStepper):
    r"""One-dimensional periodic Itô Benjamin–Bona–Mahony equation.

    The deterministic drift applies $(1-g\partial_{xx})^{-1}$ to
    $-a u_x-b\partial_x(u^2)/2$. The noise enters the resulting
    evolution equation. For a force with physical spectrum $q_k$
    applied before inversion, supply effective weights
    $q_k/(1+gk^2)^2$. ETDRK uses the complex symbol and the
    dealiased quadratic flux.

    Args:
        num_spatial_dims: Spatial dimension, which must be one.
        domain_extent: Periodic interval length.
        num_points: Number of grid points.
        dt: Time step.
        velocity: Advection coefficient $a$.
        convection_scale: Flux coefficient $b$.
        regularization: Positive Helmholtz coefficient $g$.
        order: Deterministic ETDRK order from one to four.
        dealiasing_fraction: Fraction of modes retained for the quadratic flux.
        num_circle_points: ETDRK contour quadrature nodes for real modes.
        circle_radius: ETDRK contour radius.
        sigma: Additive noise amplitude after inversion.
        noise_alpha: Matérn exponent when no spectrum is supplied.
        noise_spectrum: Explicit post-inversion Fourier power spectrum.
        mean_noise: Whether to force the Brownian mean mode.

    **Restrictions.**
    With post-inversion forcing, linear dispersion does not improve the
    spatial point variance. Finite continuum point variance requires a
    summable spectrum. On even grids the odd multiplier vanishes at Nyquist.
    """

    _complex_symbol: ClassVar[bool] = True
    velocity: float
    convection_scale: float
    regularization: float
    dealiasing_fraction: float
    _etdrk: eqx.Module

    def __init__(
        self,
        num_spatial_dims: int,
        domain_extent: float,
        num_points: int,
        dt: float,
        *,
        velocity: float = 1.0,
        convection_scale: float = 1.0,
        regularization: float = 1.0,
        order: int = 4,
        dealiasing_fraction: float = 2 / 3,
        num_circle_points: int = 16,
        circle_radius: float = 1.0,
        sigma: float = 0.1,
        noise_alpha: float = 1.0,
        noise_spectrum: Spectrum | None = None,
        mean_noise: bool = True,
    ):
        if num_spatial_dims != 1:
            raise ValueError(
                "StochasticBenjaminBonaMahony is 1-D only. [structural] "
                "The regularised scalar flux uses one periodic direction. "
                f"See {_SCOPE_URL}"
            )
        if order not in (1, 2, 3, 4):
            raise ValueError("Expected order in 1–4.")
        if not isinstance(regularization, jax.core.Tracer) and not (
            jnp.isfinite(regularization) and regularization > 0
        ):
            raise ValueError("regularization must be finite and positive.")
        for name, value in (
            ("velocity", velocity),
            ("convection_scale", convection_scale),
        ):
            if not isinstance(value, jax.core.Tracer) and not jnp.isfinite(value):
                raise ValueError(f"{name} must be finite.")
        concrete = _validate_noise_parameters(
            (("sigma", sigma), ("noise_alpha", noise_alpha))
        )
        spectrum = _resolve_spectrum(noise_alpha, noise_spectrum)
        exponent = spectrum.decay_exponent
        if (
            concrete
            and sigma != 0
            and not isinstance(exponent, jax.core.Tracer)
            and exponent <= 1
        ):
            _warn_at_caller(
                "Undamped Benjamin–Bona–Mahony forcing with a covariance decay "
                "exponent at most one has divergent continuum point variance. "
                "The finite-grid model is available.",
                NoiseRegularityWarning,
            )
        self.velocity = velocity
        self.convection_scale = convection_scale
        self.regularization = regularization
        self.dealiasing_fraction = dealiasing_fraction
        super().__init__(
            num_spatial_dims, domain_extent, num_points, dt, num_channels=1, order=0
        )
        derivative = spectral.build_derivative_operator(1, domain_extent, num_points)
        linear = self._build_linear_operator(derivative)
        self._etdrk = _make_etdrk(
            order,
            dt,
            linear,
            self._build_nonlinear_fun(derivative),
            num_circle_points=num_circle_points,
            circle_radius=circle_radius,
        )
        self._prepare_additive_noise(
            sigma,
            spectrum,
            mean_noise=mean_noise,
            linear_symbol=linear,
            dealiasing_fraction=_nonlinear_fraction(
                dealiasing_fraction, convection_scale
            ),
        )

    def _regularised_derivative(self, derivative):
        multiplier = derivative / (1 - self.regularization * derivative**2).real
        if self.num_points % 2 == 0:
            multiplier = multiplier.at[:, -1].set(0)
        return multiplier

    def _build_linear_operator(self, derivative_operator):
        return -self.velocity * self._regularised_derivative(derivative_operator)

    def _build_nonlinear_fun(self, derivative_operator):
        return ConvectionNonlinearFun(
            1,
            self.num_points,
            derivative_operator=self._regularised_derivative(derivative_operator),
            dealiasing_fraction=self.dealiasing_fraction,
            scale=self.convection_scale,
            single_channel=True,
            conservative=True,
        )

    def _drift_step(self, u_hat):
        return self._etdrk.step_fourier(u_hat)
