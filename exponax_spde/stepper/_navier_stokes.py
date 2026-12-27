"""Periodic stochastic vorticity solvers."""

from typing import Literal

import jax
from exponax.stepper import KolmogorovFlowVorticity, NavierStokesVorticity

from .._cutoff import _nonlinear_fraction
from .._scope import _SCOPE_URL
from .._warnings import NoiseRegularityWarning, _warn_at_caller
from ..noise import Spectrum, _resolve_spectrum
from ..symmetry import Parity
from ._base import _validate_noise_parameters
from ._taylor import _TaylorStepper


def _vorticity_spectrum(d, sigma, diffusivity, noise_alpha, noise_spectrum):
    if d != 2:
        raise ValueError(
            f"Stochastic vorticity steppers require 2-D, got {d}-D."
            " [structural] The model evolves scalar vorticity and does not include "
            "3-D vortex stretching. See "
            f"{_SCOPE_URL}"
        )
    concrete = _validate_noise_parameters(
        (("sigma", sigma), ("diffusivity", diffusivity), ("noise_alpha", noise_alpha))
    )
    spectrum = _resolve_spectrum(noise_alpha, noise_spectrum)
    exponent = spectrum.decay_exponent
    if concrete and sigma != 0 and not isinstance(exponent, jax.core.Tracer):
        threshold = d if diffusivity == 0 else 0
        if exponent <= threshold:
            _warn_at_caller(
                f"Vorticity forcing with decay exponent <= {threshold} fails the "
                "2-D continuum point-variance screen. "
                "The finite-grid model is available.",
                NoiseRegularityWarning,
            )
    return spectrum


class StochasticNavierStokesVorticity(_TaylorStepper, NavierStokesVorticity):
    """Periodic 2-D Navier–Stokes vorticity with additive Q-Wiener forcing.

    The deterministic drift follows exponax. The optional spectrum defaults
    to Matern(noise_alpha). The stochastic increment has zero DC. With
    nonzero drag, the mean follows the deterministic drag term.

    Args:
        num_spatial_dims: Number of spatial dimensions.
        domain_extent: Side length of the domain on every axis.
        num_points: Number of grid points per spatial axis.
        dt: Time between consecutive states.
        diffusivity: Diffusion coefficient.
        vorticity_convection_scale: Coefficient of vorticity convection.
        drag: Linear vorticity coefficient. Negative values give damping.
        order: Order of the exponential integrator for the drift.
        scheme: "etdrk" or additive, unreflected "etdrk_taylor" at orders 2–4.
        dealiasing_fraction: Fraction of spatial modes retained for the nonlinear
            evaluation.
        num_circle_points: Number of quadrature points for the ETDRK contour integral.
        circle_radius: Radius of the ETDRK contour integral.
        sigma: Physical noise intensity.
        noise_alpha: Matérn exponent when no explicit spectrum is supplied.
        noise_spectrum: Explicit spectrum. Leave the Matérn exponent at its default when
            supplied.
        noise_symmetry: Only None is supported.

    **Restrictions.**
    The 2-D scalar vorticity model has no 3-D vortex stretching term.
    """

    def __init__(
        self,
        num_spatial_dims: int,
        domain_extent: float,
        num_points: int,
        dt: float,
        *,
        diffusivity: float = 0.01,
        vorticity_convection_scale: float = 1.0,
        drag: float = 0.0,
        order: int = 1,
        dealiasing_fraction: float = 2 / 3,
        num_circle_points: int = 16,
        circle_radius: float = 1.0,
        sigma: float = 0.1,
        noise_alpha: float = 1.0,
        noise_spectrum: Spectrum | None = None,
        noise_symmetry: Parity | None = None,
        scheme: Literal["etdrk", "etdrk_taylor"] = "etdrk",
    ):
        self._set_taylor_scheme(scheme, order, noise_symmetry)
        spectrum = _vorticity_spectrum(
            num_spatial_dims, sigma, diffusivity, noise_alpha, noise_spectrum
        )
        super().__init__(
            num_spatial_dims,
            domain_extent,
            num_points,
            dt,
            diffusivity=diffusivity,
            vorticity_convection_scale=vorticity_convection_scale,
            drag=drag,
            order=order,
            dealiasing_fraction=dealiasing_fraction,
            num_circle_points=num_circle_points,
            circle_radius=circle_radius,
        )
        self._prepare_additive_noise(
            sigma,
            spectrum,
            mean_noise=False,
            noise_symmetry=noise_symmetry,
            dealiasing_fraction=_nonlinear_fraction(
                dealiasing_fraction if order else None, vorticity_convection_scale
            ),
        )
        self._prepare_taylor()


class StochasticKolmogorovFlowVorticity(_TaylorStepper, KolmogorovFlowVorticity):
    """Periodic 2-D Kolmogorov flow with additive Q-Wiener vorticity forcing.

    The deterministic sinusoidal drive and drift follow exponax. The
    optional spectrum defaults to Matern(noise_alpha). The stochastic
    increment has zero DC. With nonzero drag, the mean follows the
    deterministic drag term.

    Args:
        num_spatial_dims: Number of spatial dimensions.
        domain_extent: Side length of the domain on every axis.
        num_points: Number of grid points per spatial axis.
        dt: Time between consecutive states.
        diffusivity: Diffusion coefficient.
        convection_scale: Coefficient of the convection term.
        drag: Linear vorticity coefficient. Negative values give damping.
        injection_mode: Wavenumber of the deterministic sinusoidal drive.
        injection_scale: Amplitude coefficient of the deterministic sinusoidal drive.
        order: Order of the exponential integrator for the drift.
        scheme: "etdrk" or additive, unreflected "etdrk_taylor" at orders 2–4.
        dealiasing_fraction: Fraction of spatial modes retained for the nonlinear
            evaluation.
        num_circle_points: Number of quadrature points for the ETDRK contour integral.
        circle_radius: Radius of the ETDRK contour integral.
        sigma: Physical noise intensity.
        noise_alpha: Matérn exponent when no explicit spectrum is supplied.
        noise_spectrum: Explicit spectrum. Leave the Matérn exponent at its default when
            supplied.
        noise_symmetry: Only None is supported.

    **Restrictions.**
    The 2-D scalar vorticity model has no 3-D vortex stretching term.
    """

    def __init__(
        self,
        num_spatial_dims: int,
        domain_extent: float,
        num_points: int,
        dt: float,
        *,
        diffusivity: float = 0.001,
        convection_scale: float = 1.0,
        drag: float = -0.1,
        injection_mode: int = 4,
        injection_scale: float = 1.0,
        order: int = 1,
        dealiasing_fraction: float = 2 / 3,
        num_circle_points: int = 16,
        circle_radius: float = 1.0,
        sigma: float = 0.1,
        noise_alpha: float = 1.0,
        noise_spectrum: Spectrum | None = None,
        noise_symmetry: Parity | None = None,
        scheme: Literal["etdrk", "etdrk_taylor"] = "etdrk",
    ):
        self._set_taylor_scheme(scheme, order, noise_symmetry)
        spectrum = _vorticity_spectrum(
            num_spatial_dims, sigma, diffusivity, noise_alpha, noise_spectrum
        )
        super().__init__(
            num_spatial_dims,
            domain_extent,
            num_points,
            dt,
            diffusivity=diffusivity,
            convection_scale=convection_scale,
            drag=drag,
            injection_mode=injection_mode,
            injection_scale=injection_scale,
            order=order,
            dealiasing_fraction=dealiasing_fraction,
            num_circle_points=num_circle_points,
            circle_radius=circle_radius,
        )
        self._prepare_additive_noise(
            sigma,
            spectrum,
            mean_noise=False,
            noise_symmetry=noise_symmetry,
            dealiasing_fraction=_nonlinear_fraction(
                dealiasing_fraction if order else None, convection_scale
            ),
        )
        self._prepare_taylor()
