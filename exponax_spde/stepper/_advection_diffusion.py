"""Periodic stochastic advection–diffusion with exact additive convolution."""

from typing import ClassVar

import jax
import jax.numpy as jnp
from exponax.stepper import AdvectionDiffusion

from ..noise import Spectrum, _resolve_spectrum
from ..symmetry import Parity
from ._base import (
    _BaseStochasticStepper,
    _validate_noise_parameters,
    _warn_for_rough_noise,
)
from ._diffusion import _isotropic_diffusivity


class StochasticAdvectionDiffusion(_BaseStochasticStepper, AdvectionDiffusion):
    r"""Periodic Itô advection–diffusion.

    $du=(\nu\Delta u-v\cdot\nabla u)\,dt+\sigma\,dW_Q$.

    The linear drift agrees with exponax. Use positive scalar diffusivity
    and a finite real velocity (scalar or length-d vector). `sigma` is
    the amplitude, `noise_alpha` is the spectral colour, and
    `mean_noise=True` forces DC. Rough forcing warns when alpha ≤ d/2−1
    for d ≥ 2. Use odd N to force every resolved non-DC mode.

    See [exponax API](https://fkoehler.site/exponax/api/stepper/linear/advection_diffusion/)
    and the complex-symbol section of the noise model.

    **Restrictions.**
    Upstream accepts per-axis diffusivities, but the stochastic convolution
    has been validated only for an isotropic symbol. Complex-symbol forcing
    is validated only with additive noise and without reflection.

    Args:
        num_spatial_dims: Number of spatial dimensions.
        domain_extent: Side length of the domain on every axis.
        num_points: Number of grid points per spatial axis.
        dt: Time between consecutive states.
        velocity (float | Array): Advection velocity, as a scalar or one value per
            spatial axis.
        diffusivity: Diffusion coefficient.
        sigma: Physical noise intensity.
        noise_alpha: Matérn exponent when no explicit spectrum is supplied.
        noise_spectrum: Explicit spectrum. Leave the Matérn exponent at its default when
            supplied.
        noise_symmetry: Only None is supported.
        mean_noise: Whether to force the constant mode when it exists.
    """

    _complex_symbol: ClassVar[bool] = True

    def __init__(
        self,
        num_spatial_dims: int,
        domain_extent: float,
        num_points: int,
        dt: float,
        *,
        velocity=1.0,
        diffusivity: float = 0.01,
        sigma: float = 0.1,
        noise_alpha: float = 1.0,
        noise_spectrum: Spectrum | None = None,
        noise_symmetry: Parity | None = None,
        mean_noise: bool = True,
    ):
        d = num_spatial_dims
        isotropic = _isotropic_diffusivity(diffusivity, d)
        vector = jnp.asarray(velocity)
        if (
            vector.shape not in ((), (d,))
            or jnp.iscomplexobj(vector)
            or (
                not isinstance(vector, jax.core.Tracer)
                and not jnp.all(jnp.isfinite(vector))
            )
        ):
            raise ValueError(
                "velocity must be a finite real scalar or length-d vector."
            )
        if not isinstance(velocity, float):
            velocity = jnp.broadcast_to(vector, (d,))

        concrete = _validate_noise_parameters(
            (
                ("sigma", sigma),
                ("noise_alpha", noise_alpha),
                ("diffusivity", diffusivity),
            )
        )
        spectrum = _resolve_spectrum(noise_alpha, noise_spectrum)
        if concrete:
            _warn_for_rough_noise(
                d,
                sigma,
                diffusivity,
                spectrum.decay_exponent,
                "Additive advection–diffusion noise with noise_alpha <= d/2 - 1 "
                "has divergent continuum point variance. The finite-grid "
                "solution is available.",
            )
        super().__init__(
            d,
            domain_extent,
            num_points,
            dt,
            velocity=velocity,
            diffusivity=isotropic,
        )
        self._prepare_additive_noise(
            sigma, spectrum, mean_noise=mean_noise, noise_symmetry=noise_symmetry
        )
