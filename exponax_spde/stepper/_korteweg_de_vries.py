"""Periodic stochastic Korteweg–de Vries with exact linear additive kicks."""

from typing import ClassVar

import jax
from exponax import spectral
from exponax.etdrk import BaseETDRK
from exponax.nonlin_fun import ConvectionNonlinearFun
from exponax.stepper import KortewegDeVries

from .._cutoff import _nonlinear_fraction
from .._scope import _SCOPE_URL
from .._warnings import NoiseRegularityWarning, _warn_at_caller
from ..noise import Spectrum, _resolve_spectrum
from ._base import _BaseStochasticStepper, _validate_noise_parameters
from ._complex_etdrk import _ComplexETDRK, _make_etdrk


class StochasticKortewegDeVries(_BaseStochasticStepper, KortewegDeVries):
    r"""One-dimensional periodic Itô Korteweg–de Vries with additive forcing.

    The drift is $-b_1\partial_x(u^2)/2-a_3\partial_x^3u+\nu\partial_x^2u
    -\zeta\partial_x^4u$, using Exponax's conservative flux with full
    complex ETDRK weights at dispersive modes. The exact linear kick uses
    the damping for its covariance and the full complex symbol for
    supplied-increment coarsening.

    Args:
        num_spatial_dims: Spatial dimension, which must be one.
        domain_extent: Periodic interval length.
        num_points: Number of grid points.
        dt: Time step.
        convection_scale: Flux coefficient $b_1$.
        dispersivity: Third-derivative coefficient $a_3$ on the left-hand side.
        diffusivity: Non-negative diffusion coefficient $\nu$.
        hyper_diffusivity: Non-negative fourth-order damping coefficient $\zeta$.
        order: Order of the deterministic ETDRK time integrator.
        dealiasing_fraction: Fraction of modes retained for the quadratic flux.
        num_circle_points: Number of ETDRK contour quadrature points.
        circle_radius: ETDRK contour radius.
        sigma: Physical additive noise amplitude.
        noise_alpha: Matérn exponent when no explicit spectrum is supplied.
        noise_spectrum: Explicit noise spectrum.
        mean_noise: Whether to force the Brownian mean mode.

    **Restrictions.**
    The registered tests cover periodic one-dimensional additive forcing.
    Use an odd grid for a dispersion law on every resolved mode. With an
    even grid, the stochastic convolution leaves an unpaired dispersive
    Nyquist mode unforced. Use band-limited data and flux evaluation for a
    real-valued dispersive evolution on that grid.

    Without damping, dispersion does not improve the spatial point variance.
    The covariance spectrum must be summable for finite continuum point
    variance. The finite-grid scheme is available for rougher spectra.
    """

    _complex_symbol: ClassVar[bool] = True
    _dispersive_drift: _ComplexETDRK | BaseETDRK | None

    def __init__(
        self,
        num_spatial_dims: int,
        domain_extent: float,
        num_points: int,
        dt: float,
        *,
        convection_scale: float = -6.0,
        dispersivity: float = 1.0,
        diffusivity: float = 0.0,
        hyper_diffusivity: float = 0.0,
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
                "StochasticKortewegDeVries is 1-D only. [structural] "
                "The scalar dispersive flux uses one periodic direction. "
                f"See {_SCOPE_URL}"
            )
        concrete = _validate_noise_parameters(
            (
                ("diffusivity", diffusivity),
                ("hyper_diffusivity", hyper_diffusivity),
                ("sigma", sigma),
                ("noise_alpha", noise_alpha),
            )
        )
        spectrum = _resolve_spectrum(noise_alpha, noise_spectrum)
        exponent = spectrum.decay_exponent
        if (
            concrete
            and sigma != 0
            and diffusivity == hyper_diffusivity == 0
            and not isinstance(exponent, jax.core.Tracer)
            and exponent <= 1
        ):
            _warn_at_caller(
                "Undamped Korteweg–de Vries with a covariance decay exponent "
                "at most one has divergent continuum point variance. The "
                "finite-grid model is available.",
                NoiseRegularityWarning,
            )
        super().__init__(
            num_spatial_dims,
            domain_extent,
            num_points,
            dt,
            convection_scale=convection_scale,
            diffusivity=diffusivity,
            dispersivity=dispersivity,
            hyper_diffusivity=hyper_diffusivity,
            advect_over_diffuse=False,
            diffuse_over_diffuse=False,
            single_channel=True,
            conservative=True,
            order=order,
            dealiasing_fraction=dealiasing_fraction,
            num_circle_points=num_circle_points,
            circle_radius=circle_radius,
        )
        derivative = spectral.build_derivative_operator(1, domain_extent, num_points)
        linear = (
            diffusivity * derivative**2
            - dispersivity * derivative**3
            - hyper_diffusivity * derivative**4
        )
        self._prepare_additive_noise(
            sigma,
            spectrum,
            mean_noise=mean_noise,
            linear_symbol=linear,
            dealiasing_fraction=_nonlinear_fraction(
                dealiasing_fraction if order else None, convection_scale
            ),
        )
        self._dispersive_drift = None
        if order and (isinstance(dispersivity, jax.core.Tracer) or dispersivity != 0):
            flux = ConvectionNonlinearFun(
                1,
                num_points,
                derivative_operator=derivative,
                dealiasing_fraction=dealiasing_fraction,
                scale=convection_scale,
                single_channel=True,
                conservative=True,
            )
            self._dispersive_drift = _make_etdrk(
                order,
                dt,
                linear,
                flux,
                num_circle_points=num_circle_points,
                circle_radius=circle_radius,
            )

    def _drift_step(self, u_hat):
        if self._dispersive_drift is None:
            return super()._drift_step(u_hat)
        return self._dispersive_drift.step_fourier(u_hat)
