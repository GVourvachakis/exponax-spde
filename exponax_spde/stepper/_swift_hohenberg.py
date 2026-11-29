"""Periodic stochastic Swift–Hohenberg solver."""

import jax
from exponax.stepper.reaction import SwiftHohenberg

from .._warnings import NoiseRegularityWarning, _warn_at_caller
from ..noise import _resolve_spectrum, _Spectrum
from ..symmetry import _Parity
from ._base import _BaseStochasticStepper, _validate_noise_parameters


class StochasticSwiftHohenberg(_BaseStochasticStepper, SwiftHohenberg):
    """Periodic Swift–Hohenberg with additive Q-Wiener forcing.

    The deterministic parameters and drift follow exponax. The default
    spectrum is Matern(noise_alpha). An explicit noise_spectrum is
    authoritative and noise_alpha must stay at its default. Set
    mean_noise=False to omit stochastic forcing of the mean mode.
    """

    _noise_parities = ("even", "odd")

    def __init__(
        self,
        num_spatial_dims: int,
        domain_extent: float,
        num_points: int,
        dt: float,
        *,
        reactivity: float = 0.7,
        critical_number: float = 1.0,
        polynomial_coefficients: tuple[float, ...] = (0.0, 0.0, 1.0, -1.0),
        order: int = 1,
        dealiasing_fraction: float = 1 / 2,
        num_circle_points: int = 16,
        circle_radius: float = 1.0,
        sigma: float = 0.1,
        noise_alpha: float = 1.0,
        noise_spectrum: _Spectrum | None = None,
        noise_symmetry: _Parity | None = None,
        mean_noise: bool = True,
    ):
        if num_spatial_dims not in (1, 2, 3):
            raise ValueError(
                "StochasticSwiftHohenberg requires 1–3 spatial dimensions."
            )
        if noise_symmetry == "odd" and any(
            isinstance(c, jax.core.Tracer) or c != 0
            for c in polynomial_coefficients[::2]
        ):
            raise ValueError(
                "Odd noise_symmetry in Swift–Hohenberg requires a polynomial "
                "with only odd powers and concrete even-power coefficients."
            )
        concrete = _validate_noise_parameters(
            (("sigma", sigma), ("noise_alpha", noise_alpha))
        )
        spectrum = _resolve_spectrum(noise_alpha, noise_spectrum)
        exponent = spectrum.decay_exponent
        if (
            concrete
            and sigma != 0
            and not isinstance(exponent, jax.core.Tracer)
            and exponent <= num_spatial_dims - 4
        ):
            _warn_at_caller(
                "Swift–Hohenberg forcing fails the continuum point-variance screen "
                "(decay exponent <= d - 4). The finite-grid model is available.",
                NoiseRegularityWarning,
            )
        super().__init__(
            num_spatial_dims,
            domain_extent,
            num_points,
            dt,
            reactivity=reactivity,
            critical_number=critical_number,
            polynomial_coefficients=polynomial_coefficients,
            order=order,
            dealiasing_fraction=dealiasing_fraction,
            num_circle_points=num_circle_points,
            circle_radius=circle_radius,
        )
        self._prepare_additive_noise(
            sigma, spectrum, mean_noise=mean_noise, noise_symmetry=noise_symmetry
        )
