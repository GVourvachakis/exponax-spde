"""Periodic stochastic Ostrovsky equation with zero mean."""

from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from exponax import spectral
from exponax.nonlin_fun import ConvectionNonlinearFun
from jaxtyping import Array

from .._cutoff import _nonlinear_fraction
from .._scope import _SCOPE_URL
from .._warnings import NoiseRegularityWarning, _warn_at_caller
from ..noise import Spectrum, _resolve_spectrum
from ._base import _BaseStochasticStepper, _validate_noise_parameters
from ._complex_etdrk import _make_etdrk


class StochasticOstrovsky(_BaseStochasticStepper):
    r"""One-dimensional periodic Itô Ostrovsky equation with additive forcing.

    The drift is $-\alpha\partial_x(u^2)/2-\beta\partial_x^3u+
    \gamma\partial_x^{-1}u$, with an inverse derivative on the nonzero
    Fourier modes. The state and force have zero DC. On even grids the
    odd derivatives vanish at the Nyquist mode. The scalar complex ETDRK
    integrator advances the dealiased quadratic flux.

    Args:
        num_spatial_dims: Spatial dimension, which must be one.
        domain_extent: Periodic interval length.
        num_points: Number of grid points.
        dt: Time step.
        convection_scale: Flux coefficient $\alpha$.
        dispersivity: Third derivative coefficient $\beta$ on the left-hand side.
        rotation: Inverse-derivative coefficient $\gamma$.
        order: Deterministic ETDRK order from one to four.
        dealiasing_fraction: Fraction of modes retained for the flux.
        num_circle_points: ETDRK contour quadrature nodes for real modes.
        circle_radius: ETDRK contour radius.
        sigma: Physical additive noise amplitude.
        noise_alpha: Matérn exponent when no spectrum is supplied.
        noise_spectrum: Explicit Fourier power spectrum.

    **Restrictions.**
    Linear dispersion rotates the forcing coordinates without suppressing their
    variance. Finite continuum point variance requires a summable spectrum.
    """

    _complex_symbol: ClassVar[bool] = True
    convection_scale: float
    dispersivity: float
    rotation: float
    dealiasing_fraction: float
    _etdrk: eqx.Module

    def __init__(
        self,
        num_spatial_dims: int,
        domain_extent: float,
        num_points: int,
        dt: float,
        *,
        convection_scale: float = 1.0,
        dispersivity: float = 1.0,
        rotation: float = 0.4,
        order: int = 4,
        dealiasing_fraction: float = 2 / 3,
        num_circle_points: int = 16,
        circle_radius: float = 1.0,
        sigma: float = 0.1,
        noise_alpha: float = 1.0,
        noise_spectrum: Spectrum | None = None,
    ):
        if num_spatial_dims != 1:
            raise ValueError(
                "StochasticOstrovsky is 1-D only. [structural] "
                "The scalar flux and inverse derivative use one periodic direction. "
                f"See {_SCOPE_URL}"
            )
        if order not in (1, 2, 3, 4):
            raise ValueError("Expected order in 1–4.")
        for name, value in (
            ("convection_scale", convection_scale),
            ("dispersivity", dispersivity),
            ("rotation", rotation),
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
                "Undamped Ostrovsky forcing with a covariance decay exponent "
                "at most one has divergent continuum point variance. The "
                "finite-grid model is available.",
                NoiseRegularityWarning,
            )
        self.convection_scale = convection_scale
        self.dispersivity = dispersivity
        self.rotation = rotation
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
            mean_noise=False,
            linear_symbol=linear,
            dealiasing_fraction=_nonlinear_fraction(
                dealiasing_fraction, convection_scale
            ),
        )

    def _odd_derivative(self, derivative):
        if self.num_points % 2 == 0:
            return derivative.at[:, -1].set(0)
        return derivative

    def _build_linear_operator(self, derivative_operator):
        derivative = self._odd_derivative(derivative_operator)
        nonzero = derivative != 0
        inverse = jnp.where(nonzero, 1 / jnp.where(nonzero, derivative, 1), 0)
        return -self.dispersivity * derivative**3 + self.rotation * inverse

    def _build_nonlinear_fun(self, derivative_operator):
        return ConvectionNonlinearFun(
            1,
            self.num_points,
            derivative_operator=self._odd_derivative(derivative_operator),
            dealiasing_fraction=self.dealiasing_fraction,
            scale=self.convection_scale,
            single_channel=True,
            conservative=True,
        )

    def _drift_step(self, u_hat):
        return self._etdrk.step_fourier(u_hat.at[:, 0].set(0))

    def step_with_increment(self, u_hat: Array, increment: Array) -> Array:
        """Advance the raw rFFT state with a supplied kick, projecting out DC."""
        return super().step_with_increment(u_hat, increment).at[:, 0].set(0)
