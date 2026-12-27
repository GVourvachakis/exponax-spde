"""Stochastic diffusion on a periodic grid."""

import jax
import jax.numpy as jnp
from exponax.stepper import Diffusion

from .._scope import _SCOPE_URL
from ..noise import Spectrum, _resolve_spectrum
from ..symmetry import Parity
from ._base import (
    _BaseStochasticStepper,
    _validate_noise_parameters,
    _warn_for_rough_noise,
)


def _isotropic_diffusivity(diffusivity, num_spatial_dims):
    coefficient = jnp.asarray(diffusivity)
    if (
        coefficient.ndim != 0
        or jnp.iscomplexobj(coefficient)
        or (
            not isinstance(diffusivity, jax.core.Tracer)
            and not (0 < diffusivity < float("inf"))
        )
    ):
        raise ValueError(
            "diffusivity must be a positive scalar. [not yet validated] "
            "The stochastic convolution has been validated only for an "
            "isotropic symbol. See "
            f"{_SCOPE_URL}"
        )

    # Upstream accepts a Python float or an array of per-axis diffusivities.
    return (
        diffusivity
        if isinstance(diffusivity, float)
        else jnp.broadcast_to(
            coefficient.astype(jnp.result_type(1.0, coefficient)),
            (num_spatial_dims,),
        )
    )


class StochasticDiffusion(_BaseStochasticStepper, Diffusion):
    r"""Periodic Itô diffusion with $du=\nu\Delta u\,dt+\sigma\,dW_Q$.

    Use positive scalar diffusivity. `sigma` is the noise amplitude and
    `noise_alpha` gives `q_k = (1+|k|²)^(-alpha)`. Nonzero forcing
    with alpha ≤ d/2−1 warns in d ≥ 2 because the continuum point variance
    diverges. `mean_noise=True` forces DC. Disable it to preserve the mean.

    **Restrictions.**
    Upstream accepts per-axis diffusivities, but the stochastic convolution
    has been validated only for an isotropic symbol.

    See exponax's drift API at
    [exponax API](https://fkoehler.site/exponax/api/stepper/linear/diffusion/) and
    Da Prato & Zabczyk (2014), [DOI](https://doi.org/10.1017/CBO9781107295513)

    Args:
        num_spatial_dims: Number of spatial dimensions.
        domain_extent: Side length of the domain on every axis.
        num_points: Number of grid points per spatial axis.
        dt: Time between consecutive states.
        diffusivity: Diffusion coefficient.
        sigma: Physical noise intensity.
        noise_alpha: Matérn exponent when no explicit spectrum is supplied.
        noise_spectrum: Explicit spectrum. Leave the Matérn exponent at its default when
            supplied.
        noise_symmetry: Optional even or odd reflection supported by the drift.
        mean_noise: Whether to force the constant mode when it exists.
    """

    _noise_parities = ("even", "odd")

    def __init__(
        self,
        num_spatial_dims: int,
        domain_extent: float,
        num_points: int,
        dt: float,
        *,
        diffusivity: float = 0.01,
        sigma: float = 0.1,
        noise_alpha: float = 1.0,
        noise_spectrum: Spectrum | None = None,
        noise_symmetry: Parity | None = None,
        mean_noise: bool = True,
    ):
        isotropic = _isotropic_diffusivity(diffusivity, num_spatial_dims)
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
                num_spatial_dims,
                sigma,
                diffusivity,
                spectrum.decay_exponent,
                "Additive diffusion noise with noise_alpha <= d/2 - 1 has divergent "
                "continuum point variance. The finite-grid solution is available.",
            )

        super().__init__(
            num_spatial_dims, domain_extent, num_points, dt, diffusivity=isotropic
        )
        self._prepare_additive_noise(
            sigma, spectrum, mean_noise=mean_noise, noise_symmetry=noise_symmetry
        )
