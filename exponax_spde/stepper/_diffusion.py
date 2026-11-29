"""Stochastic diffusion on a periodic grid."""

import jax
import jax.numpy as jnp
from exponax.stepper import Diffusion

from ..noise import _resolve_spectrum, _Spectrum
from ..symmetry import _Parity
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
        raise ValueError("diffusivity must be a positive scalar.")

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
    """Periodic Itô diffusion: ``du = ν Δu dt + σ dW_Q``.

    Use positive scalar diffusivity. ``sigma`` is the noise amplitude and
    ``noise_alpha`` gives ``q_k = (1+|k|²)^(-alpha)``. Nonzero forcing
    with alpha ≤ d/2−1 warns in d ≥ 2 because the continuum point variance
    diverges. ``mean_noise=True`` forces DC. Disable it to preserve the mean.

    See exponax's drift API at
    https://fkoehler.site/exponax/api/stepper/linear/diffusion/ and
    Da Prato & Zabczyk (2014), https://doi.org/10.1017/CBO9781107295513.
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
        noise_spectrum: _Spectrum | None = None,
        noise_symmetry: _Parity | None = None,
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
