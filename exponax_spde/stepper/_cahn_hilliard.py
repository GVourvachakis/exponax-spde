"""Periodic stochastic Cahn–Hilliard solver."""

import jax
from exponax.stepper.reaction import CahnHilliard

from .._warnings import NoiseRegularityWarning, _warn_at_caller
from ..noise import _resolve_spectrum, _Spectrum
from ..symmetry import _Parity
from ._base import _BaseStochasticStepper, _validate_noise_parameters


class StochasticCahnHilliard(_BaseStochasticStepper, CahnHilliard):
    """Periodic Cahn–Hilliard with additive forcing and conserved mass.

    The deterministic parameters and drift follow exponax. The default
    spectrum is Conservative(Matern(noise_alpha)). An explicit
    noise_spectrum is authoritative and noise_alpha must stay at its
    default. The stochastic increment always has zero DC.
    """

    _noise_parities = ("even", "odd")

    def __init__(
        self,
        num_spatial_dims: int,
        domain_extent: float,
        num_points: int,
        dt: float,
        *,
        diffusivity: float = 1e-2,
        gamma: float = 1e-3,
        first_order_coefficient: float = -1.0,
        third_order_coefficient: float = 1.0,
        order: int = 1,
        dealiasing_fraction: float = 1 / 2,
        num_circle_points: int = 16,
        circle_radius: float = 1.0,
        sigma: float = 0.1,
        noise_alpha: float = 1.0,
        noise_spectrum: _Spectrum | None = None,
        noise_symmetry: _Parity | None = None,
    ):
        if num_spatial_dims not in (1, 2, 3):
            raise ValueError("StochasticCahnHilliard requires 1–3 spatial dimensions.")
        concrete = _validate_noise_parameters(
            (
                ("sigma", sigma),
                ("diffusivity", diffusivity),
                ("noise_alpha", noise_alpha),
            )
        )
        spectrum = _resolve_spectrum(noise_alpha, noise_spectrum, conservative=True)
        exponent = spectrum.decay_exponent
        if (
            concrete
            and sigma != 0
            and not isinstance(exponent, jax.core.Tracer)
            and exponent <= num_spatial_dims - 4
        ):
            _warn_at_caller(
                "Cahn–Hilliard forcing fails the continuum point-variance screen "
                "(decay exponent <= d - 4). The finite-grid model is available.",
                NoiseRegularityWarning,
            )
        super().__init__(
            num_spatial_dims,
            domain_extent,
            num_points,
            dt,
            diffusivity=diffusivity,
            gamma=gamma,
            first_order_coefficient=first_order_coefficient,
            third_order_coefficient=third_order_coefficient,
            order=order,
            dealiasing_fraction=dealiasing_fraction,
            num_circle_points=num_circle_points,
            circle_radius=circle_radius,
        )
        self._prepare_additive_noise(
            sigma, spectrum, mean_noise=False, noise_symmetry=noise_symmetry
        )
