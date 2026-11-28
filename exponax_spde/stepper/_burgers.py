"""Stochastic Burgers on a periodic interval."""

from exponax.stepper import Burgers

from ._base import _BaseStochasticStepper, _validate_noise_parameters


class StochasticBurgers(_BaseStochasticStepper, Burgers):
    """One-dimensional Burgers stepper with additive Q-Wiener noise.

    Drift parameters follow exponax's Burgers, with ETDRK1 as the default.
    `sigma` sets the physical noise amplitude. `noise_alpha` controls the
    covariance spectrum `(1 + |k|²)^(-noise_alpha)`. White noise is supported
    for viscous Burgers on a periodic interval. `mean_noise=False` leaves
    the spatial mean unforced.
    """

    def __init__(
        self,
        num_spatial_dims: int,
        domain_extent: float,
        num_points: int,
        dt: float,
        *,
        diffusivity: float = 0.1,
        convection_scale: float = 1.0,
        single_channel: bool = False,
        conservative: bool = False,
        order=1,
        dealiasing_fraction: float = 2 / 3,
        num_circle_points: int = 16,
        circle_radius: float = 1.0,
        sigma: float = 0.1,
        noise_alpha: float = 1.0,
        mean_noise: bool = True,
    ):
        if num_spatial_dims != 1:
            raise ValueError("StochasticBurgers is 1-D only in 0.3.")
        _validate_noise_parameters((("sigma", sigma), ("noise_alpha", noise_alpha)))
        super().__init__(
            num_spatial_dims,
            domain_extent,
            num_points,
            dt,
            diffusivity=diffusivity,
            convection_scale=convection_scale,
            single_channel=single_channel,
            conservative=conservative,
            order=order,
            dealiasing_fraction=dealiasing_fraction,
            num_circle_points=num_circle_points,
            circle_radius=circle_radius,
        )
        self._prepare_additive_noise(sigma, noise_alpha, mean_noise=mean_noise)
