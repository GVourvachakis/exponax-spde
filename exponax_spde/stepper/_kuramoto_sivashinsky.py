"""Additive stochastic Kuramoto–Sivashinsky steppers."""

from typing import Literal

import jax
from exponax.stepper import KuramotoSivashinsky, KuramotoSivashinskyConservative

from .._cutoff import _nonlinear_fraction
from .._scope import _SCOPE_URL
from .._warnings import NoiseRegularityWarning, _warn_at_caller
from ..noise import Spectrum, _resolve_spectrum
from ..symmetry import Parity
from ._base import _validate_noise_parameters
from ._taylor import _TaylorStepper, _validate_taylor


class StochasticKuramotoSivashinsky(_TaylorStepper, KuramotoSivashinsky):
    """Periodic height-form Itô Kuramoto–Sivashinsky with additive Q-Wiener noise.

    `du = (−β₂ Δu − β₄ Σⱼ∂ⱼ⁴u − b|∇u|²/2 with zero DC) dt + σ dW_Q`.
    The unmixed fourth-order term is anisotropic for d ≥ 2.
    Since Σⱼkⱼ⁴ ≥ |k|⁴/d, its regularity screen is unchanged.
    Nonzero forcing warns at alpha ≤ d/2−1. `sigma` is the amplitude
    and `noise_alpha` gives `q_k = (1+|k|²)^(-alpha)`.
    `mean_noise=False` keeps the spatial mean fixed.

    See [exponax API](https://fkoehler.site/exponax/api/stepper/nonlinear/ks/) for drift
    arguments and Da Prato & Zabczyk (2014), §5.5.3,
    [DOI](https://doi.org/10.1017/CBO9781107295513) for the Gaussian screen.

    Args:
        num_spatial_dims: Number of spatial dimensions.
        domain_extent: Side length of the domain on every axis.
        num_points: Number of grid points per spatial axis.
        dt: Time between consecutive states.
        gradient_norm_scale: Coefficient of half the squared gradient in the height
            drift.
        second_order_scale: Coefficient of the second-order term on the left-hand side.
        fourth_order_scale: Coefficient of the fourth-order term on the left-hand side.
        dealiasing_fraction: Fraction of spatial modes retained for the nonlinear
            evaluation.
        order: Order of the exponential integrator for the drift.
        scheme: "etdrk" or additive, unreflected "etdrk_taylor" at orders 2–4.
        num_circle_points: Number of quadrature points for the ETDRK contour integral.
        circle_radius: Radius of the ETDRK contour integral.
        sigma: Physical noise intensity.
        noise_alpha: Matérn exponent when no explicit spectrum is supplied.
        noise_spectrum: Explicit spectrum. Leave the Matérn exponent at its default when
            supplied.
        noise_symmetry: None or even reflection.
        mean_noise: Whether to force the constant mode when it exists.

    **Restrictions.**
    The height dynamics are validated only in dimensions one through three.
    """

    _noise_parities = ("even",)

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
        noise_spectrum: Spectrum | None = None,
        noise_symmetry: Parity | None = None,
        mean_noise: bool = False,
        scheme: Literal["etdrk", "etdrk_taylor"] = "etdrk",
    ):
        self._set_taylor_scheme(scheme, order, noise_symmetry)
        if num_spatial_dims not in (1, 2, 3):
            raise ValueError(
                "StochasticKuramotoSivashinsky supports 1-D, 2-D or 3-D. [not yet "
                "validated] The height dynamics were validated only for the supported "
                "periodic dimensions. See "
                f"{_SCOPE_URL}"
            )
        concrete = _validate_noise_parameters(
            (("sigma", sigma), ("noise_alpha", noise_alpha))
        )
        spectrum = _resolve_spectrum(noise_alpha, noise_spectrum)
        decay = spectrum.decay_exponent
        if (
            concrete
            and sigma != 0
            and not isinstance(decay, jax.core.Tracer)
            and decay <= num_spatial_dims - 2
        ):
            _warn_at_caller(
                "Height-form Kuramoto–Sivashinsky noise with noise_alpha <= d/2 - 1 "
                "can make the "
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
        self._prepare_additive_noise(
            sigma,
            spectrum,
            mean_noise=mean_noise,
            noise_symmetry=noise_symmetry,
            dealiasing_fraction=_nonlinear_fraction(
                dealiasing_fraction if order else None, gradient_norm_scale
            ),
        )
        self._prepare_taylor()


class StochasticKuramotoSivashinskyConservative(
    _TaylorStepper, KuramotoSivashinskyConservative
):
    r"""Periodic conservative 1-D Itô Kuramoto–Sivashinsky.

    $du=(-\beta_2 u_{xx}-\beta_4 u_{xxxx}-b u u_x)\,dt+\sigma\,dW_Q$.

    `sigma` is the amplitude and `noise_alpha` gives
    `q_k = (1+|k|²)^(-alpha)`. The local viscous flux screen admits
    alpha ≥ 0 in 1-D. `mean_noise=False` preserves the mean.

    See [exponax API](https://fkoehler.site/exponax/api/stepper/nonlinear/ks_cons/) for
    drift arguments and Duan & Ervin (2001),
    [DOI](https://doi.org/10.1016/S0362-546X(99))00259-X for a related boundary
    value problem.

    Args:
        num_spatial_dims: Number of spatial dimensions.
        domain_extent: Side length of the domain on every axis.
        num_points: Number of grid points per spatial axis.
        dt: Time between consecutive states.
        convection_scale: Coefficient of the convection term.
        second_order_scale: Coefficient of the second-order term on the left-hand side.
        fourth_order_scale: Coefficient of the fourth-order term on the left-hand side.
        single_channel: Use the scalar-field form of convection.
        conservative: Use the flux form of the nonlinear term.
        dealiasing_fraction: Fraction of spatial modes retained for the nonlinear
            evaluation.
        order: Order of the exponential integrator for the drift.
        scheme: "etdrk" or "etdrk_taylor". The latter requires order 2–4
            with additive noise and no reflection.
        num_circle_points: Number of quadrature points for the ETDRK contour integral.
        circle_radius: Radius of the ETDRK contour integral.
        sigma: Physical noise intensity.
        noise_alpha: Matérn exponent when no explicit spectrum is supplied.
        noise_spectrum: Explicit spectrum. Leave the Matérn exponent at its default when
            supplied.
        noise_symmetry: None or odd reflection.
        mean_noise: Whether to force the constant mode when it exists.

    **Restrictions.**
    The conservative scalar flux is one-dimensional. In higher dimensions use the height
    form.
    """

    _noise_parities = ("odd",)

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
        noise_spectrum: Spectrum | None = None,
        noise_symmetry: Parity | None = None,
        mean_noise: bool = False,
        scheme: Literal["etdrk", "etdrk_taylor"] = "etdrk",
    ):
        if scheme not in ("etdrk", "etdrk_taylor"):
            raise ValueError("scheme must be 'etdrk' or 'etdrk_taylor'.")
        if scheme == "etdrk_taylor":
            _validate_taylor(order, noise_symmetry)
        self.scheme = scheme
        if num_spatial_dims != 1:
            raise ValueError(
                "StochasticKuramotoSivashinskyConservative is 1-D only. [structural] "
                "The conservative scalar form has one differentiated flux; use the "
                "StochasticKuramotoSivashinsky height form for d ≥ 2. See "
                f"{_SCOPE_URL}"
            )
        _validate_noise_parameters((("sigma", sigma), ("noise_alpha", noise_alpha)))
        spectrum = _resolve_spectrum(noise_alpha, noise_spectrum)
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
        self._prepare_additive_noise(
            sigma,
            spectrum,
            mean_noise=mean_noise,
            noise_symmetry=noise_symmetry,
            dealiasing_fraction=_nonlinear_fraction(
                dealiasing_fraction if order else None, convection_scale
            ),
        )
        self._prepare_taylor()
