"""Stochastic Burgers on a periodic interval."""

from exponax.stepper import Burgers

from ..noise import _resolve_spectrum, _Spectrum
from ..symmetry import _Parity
from ._base import _BaseStochasticStepper, _validate_noise_parameters


class StochasticBurgers(_BaseStochasticStepper, Burgers):
    """Periodic 1-D Itô Burgers: ``du = (ν u_xx − b u u_x) dt + σ dW_Q``.

    ``sigma`` is the noise amplitude and ``noise_alpha`` gives
    ``q_k = (1+|k|²)^(-alpha)``. The periodic viscous local flux screen
    admits all alpha ≥ 0. ``mean_noise=True`` forces DC. Disable it to
    preserve the mean. The default drift order is one.

    See https://fkoehler.site/exponax/api/stepper/nonlinear/burgers/ for
    drift arguments. For the related 1-D additive white-noise problem
    with Dirichlet boundaries, see Da Prato, Debussche & Temam (1994),
    https://doi.org/10.1007/BF01194987.
    """

    _noise_parities = ("odd",)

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
        noise_spectrum: _Spectrum | None = None,
        noise_symmetry: _Parity | None = None,
        mean_noise: bool = True,
    ):
        if num_spatial_dims != 1:
            raise ValueError("StochasticBurgers is 1-D only in 0.3.")
        _validate_noise_parameters((("sigma", sigma), ("noise_alpha", noise_alpha)))
        spectrum = _resolve_spectrum(noise_alpha, noise_spectrum)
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
        self._prepare_additive_noise(
            sigma, spectrum, mean_noise=mean_noise, noise_symmetry=noise_symmetry
        )
