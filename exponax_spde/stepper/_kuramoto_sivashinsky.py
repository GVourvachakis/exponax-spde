"""Additive stochastic Kuramoto–Sivashinsky steppers."""

from exponax.stepper import KuramotoSivashinsky, KuramotoSivashinskyConservative

from .._warnings import NoiseRegularityWarning, _warn_at_caller
from ._base import _BaseStochasticStepper, _validate_noise_parameters


class StochasticKuramotoSivashinsky(_BaseStochasticStepper, KuramotoSivashinsky):
    """Periodic height-form KS with scalar additive Q-Wiener noise.

    Upstream removes the nonlinear DC drift. `mean_noise=False` also
    removes the stochastic DC increment. Drift order defaults to one.
    """

    def __init__(
        self,
        num_spatial_dims: int,
        domain_extent: float,
        num_points: int,
        dt: float,
        *,
        gradient_norm_scale: float = 1.0,
        second_order_scale: float = 1.0,
        fourth_order_scale: float = 1.0,
        dealiasing_fraction: float = 2 / 3,
        order: int = 1,
        num_circle_points: int = 16,
        circle_radius: float = 1.0,
        sigma: float = 0.1,
        noise_alpha: float = 1.0,
        mean_noise: bool = False,
    ):
        if num_spatial_dims not in (1, 2, 3):
            raise ValueError("StochasticKuramotoSivashinsky supports 1-D, 2-D or 3-D.")
        concrete = _validate_noise_parameters(
            (("sigma", sigma), ("noise_alpha", noise_alpha))
        )
        if concrete and sigma != 0 and noise_alpha <= num_spatial_dims / 2 - 1:
            _warn_at_caller(
                "Height-form KS noise with noise_alpha <= d/2 - 1 can make the "
                "continuum squared gradient singular. The finite-grid model "
                "is available.",
                NoiseRegularityWarning,
            )
        super().__init__(
            num_spatial_dims,
            domain_extent,
            num_points,
            dt,
            gradient_norm_scale=gradient_norm_scale,
            second_order_scale=second_order_scale,
            fourth_order_scale=fourth_order_scale,
            dealiasing_fraction=dealiasing_fraction,
            order=order,
            num_circle_points=num_circle_points,
            circle_radius=circle_radius,
        )
        self._prepare_additive_noise(sigma, noise_alpha, mean_noise=mean_noise)


class StochasticKuramotoSivashinskyConservative(
    _BaseStochasticStepper, KuramotoSivashinskyConservative
):
    """Periodic scalar 1-D conservative-form KS with additive Q-Wiener noise.

    `mean_noise=False` keeps DC unforced. Drift order defaults to one.
    """

    def __init__(
        self,
        num_spatial_dims: int,
        domain_extent: float,
        num_points: int,
        dt: float,
        *,
        convection_scale: float = 1.0,
        second_order_scale: float = 1.0,
        fourth_order_scale: float = 1.0,
        single_channel: bool = False,
        conservative: bool = True,
        dealiasing_fraction: float = 2 / 3,
        order: int = 1,
        num_circle_points: int = 16,
        circle_radius: float = 1.0,
        sigma: float = 0.1,
        noise_alpha: float = 1.0,
        mean_noise: bool = False,
    ):
        if num_spatial_dims != 1:
            raise ValueError(
                "StochasticKuramotoSivashinskyConservative is 1-D only in 0.3."
            )
        _validate_noise_parameters((("sigma", sigma), ("noise_alpha", noise_alpha)))
        super().__init__(
            num_spatial_dims,
            domain_extent,
            num_points,
            dt,
            convection_scale=convection_scale,
            second_order_scale=second_order_scale,
            fourth_order_scale=fourth_order_scale,
            single_channel=single_channel,
            conservative=conservative,
            dealiasing_fraction=dealiasing_fraction,
            order=order,
            num_circle_points=num_circle_points,
            circle_radius=circle_radius,
        )
        self._prepare_additive_noise(sigma, noise_alpha, mean_noise=mean_noise)
