"""Periodic stochastic Swift–Hohenberg solver."""

from typing import Literal

import jax
import jax.numpy as jnp
from exponax.stepper.reaction import SwiftHohenberg

from .._cutoff import _nonlinear_fraction
from .._scope import _SCOPE_URL
from .._warnings import NoiseRegularityWarning, _warn_at_caller
from ..noise import Spectrum, _resolve_spectrum
from ..symmetry import Parity
from ._base import _validate_noise_parameters
from ._taylor import _TaylorStepper


class StochasticSwiftHohenberg(_TaylorStepper, SwiftHohenberg):
    """Periodic Swift–Hohenberg with additive Q-Wiener forcing.

    The deterministic parameters and drift follow exponax. The default
    spectrum is Matern(noise_alpha). An explicit noise_spectrum is
    authoritative and noise_alpha must stay at its default. Set
    mean_noise=False to omit stochastic forcing of the mean mode.

    Args:
        num_spatial_dims: Number of spatial dimensions.
        domain_extent: Side length of the domain on every axis.
        num_points: Number of grid points per spatial axis.
        dt: Time between consecutive states.
        reactivity: Linear growth rate.
        critical_number: The constant added to the Laplacian before squaring.
        polynomial_coefficients: Coefficients in ascending order of power.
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
        noise_symmetry: Even reflection, or odd reflection with an odd polynomial.
        mean_noise: Whether to force the constant mode when it exists.

    **Restrictions.**
    The fourth-order model covers dimensions one through three. Odd reflection or
    Dirichlet boundaries require a concrete odd polynomial to preserve the odd subspace.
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
        noise_spectrum: Spectrum | None = None,
        noise_symmetry: Parity | None = None,
        mean_noise: bool = True,
        scheme: Literal["etdrk", "etdrk_taylor"] = "etdrk",
    ):
        self._set_taylor_scheme(scheme, order, noise_symmetry)
        if num_spatial_dims not in (1, 2, 3):
            raise ValueError(
                "StochasticSwiftHohenberg requires 1–3 spatial dimensions. [not yet "
                "validated] The fourth-order Swift–Hohenberg model was validated only "
                "on grids of dimension one through three. See "
                f"{_SCOPE_URL}"
            )
        if noise_symmetry == "odd" and any(
            isinstance(c, jax.core.Tracer) or c != 0
            for c in polynomial_coefficients[::2]
        ):
            raise ValueError(
                "Odd noise_symmetry in Swift–Hohenberg requires a polynomial with "
                "only odd powers and concrete even-power coefficients. "
                "[reaction-specific] Only an odd polynomial preserves the odd "
                "subspace and its coefficients must be known to verify this. See "
                f"{_SCOPE_URL}"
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
            sigma,
            spectrum,
            mean_noise=mean_noise,
            noise_symmetry=noise_symmetry,
            dealiasing_fraction=_nonlinear_fraction(
                dealiasing_fraction if order else None, *polynomial_coefficients[2:]
            ),
        )
        self._prepare_taylor()

    def _taylor_trace(self, nonlinear, u_hat, point_rate):
        state = nonlinear.ifft(u_hat)
        second = jnp.zeros_like(state)
        for power in range(len(self.polynomial_coefficients) - 1, 1, -1):
            coefficient = self.polynomial_coefficients[power]
            second = second * state + power * (power - 1) * coefficient
        return nonlinear.fft(second * point_rate)
