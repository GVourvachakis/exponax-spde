"""Stochastic Burgers on a periodic interval."""

from typing import Literal

import jax
from exponax import fft
from exponax.stepper import Burgers

from .._cutoff import _nonlinear_fraction
from .._scope import _SCOPE_URL
from .._warnings import NoiseRegularityWarning, _warn_at_caller
from ..noise import Spectrum, _resolve_spectrum
from ..symmetry import Parity
from ._base import _validate_noise_parameters
from ._taylor import _TaylorStepper, _validate_taylor


class StochasticBurgers(_TaylorStepper, Burgers):
    r"""Periodic 1-D Itô Burgers with $du=(\nu u_{xx}-b u u_x)\,dt+\sigma\,dW_Q$.

    `sigma` is the noise amplitude and `noise_alpha` gives
    `q_k = (1+|k|²)^(-alpha)`. The periodic viscous local flux screen
    admits all alpha ≥ 0. `mean_noise=True` forces DC. Disable it to
    preserve the mean. The default drift order is one.

    See [exponax API](https://fkoehler.site/exponax/api/stepper/nonlinear/burgers/) for
    drift arguments. For the related 1-D additive white-noise problem
    with Dirichlet boundaries, see Da Prato, Debussche & Temam (1994),
    [DOI](https://doi.org/10.1007/BF01194987)

    Args:
        num_spatial_dims: Number of spatial dimensions.
        domain_extent: Side length of the domain on every axis.
        num_points: Number of grid points per spatial axis.
        dt: Time between consecutive states.
        diffusivity: Diffusion coefficient.
        convection_scale: Coefficient of the convection term.
        single_channel: Use the scalar-field form of convection.
        conservative: Use the flux form of the nonlinear term.
        order (int): Order of the exponential integrator for the drift.
        scheme: "etdrk" or "etdrk_taylor". The latter requires order 2–4
            with additive noise and no reflection.
        dealiasing_fraction: Fraction of spatial modes retained for the nonlinear
            evaluation.
        num_circle_points: Number of quadrature points for the ETDRK contour integral.
        circle_radius: Radius of the ETDRK contour integral.
        sigma: Physical noise intensity.
        noise_alpha: Matérn exponent when no explicit spectrum is supplied.
        noise_spectrum: Explicit spectrum. Leave the Matérn exponent at its default when
            supplied.
        noise_symmetry: None or odd reflection.
        mean_noise: Whether to force the constant mode when it exists.

    **Restrictions.**
    The conservative scalar flux is one-dimensional. Use StochasticVectorBurgers in
    higher dimensions.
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
        noise_spectrum: Spectrum | None = None,
        noise_symmetry: Parity | None = None,
        mean_noise: bool = True,
        scheme: Literal["etdrk", "etdrk_taylor"] = "etdrk",
    ):
        if scheme not in ("etdrk", "etdrk_taylor"):
            raise ValueError("scheme must be 'etdrk' or 'etdrk_taylor'.")
        if scheme == "etdrk_taylor":
            _validate_taylor(order, noise_symmetry)
        self.scheme = scheme
        if num_spatial_dims != 1:
            raise ValueError(
                "StochasticBurgers is 1-D only. [structural] The conservative scalar "
                "form has one differentiated flux; use StochasticVectorBurgers for d "
                "≥ 2. See "
                f"{_SCOPE_URL}"
            )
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
            sigma,
            spectrum,
            mean_noise=mean_noise,
            noise_symmetry=noise_symmetry,
            dealiasing_fraction=_nonlinear_fraction(
                dealiasing_fraction if order else None, convection_scale
            ),
        )
        self._prepare_taylor()


class StochasticVectorBurgers(_TaylorStepper, Burgers):
    """Periodic 2-D or 3-D vector Burgers with additive potential noise.

    The drift is νΔu − b(u·∇)u. For a potential with spectrum q, draw
    a shared scalar normalised Fourier coefficient z_k with E|z_k|²=1
    and multiply it by i k and the exact OU amplitude
    σ sqrt(q V_h(L_k)/dx^d), where L_k=−ν|k|² and
    V_h(L)=h φ₁(2hL). Thus mode covariance is
    σ² k kᵀ q V_h(L_k)/dx^d. Raw FFT coefficients multiply this
    covariance by N^d. DC and even-grid Nyquist planes are unforced.

    Corollary 5.1 of Brzeźniak, Goldys & Neklyudov (2014) assumes a
    potential noise operator that is γ-radonifying into H^{5,2p},
    for p>d and positive viscosity. For a spatially homogeneous
    spectrum this is satisfied if ∑_k (1+|k|²)^5 q_k is finite.
    For algebraic power decay, the power of the gradient |k|² q_k
    must decay with exponent greater than d+8. Warn outside this
    sufficient screen. Default potential Matérn exponent: 7.

    [DOI](https://doi.org/10.1137/120866117)

    Args:
        num_spatial_dims: Number of spatial dimensions.
        domain_extent: Side length of the domain on every axis.
        num_points: Number of grid points per spatial axis.
        dt: Time between consecutive states.
        diffusivity: Diffusion coefficient.
        convection_scale: Coefficient of the convection term.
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
        noise_symmetry: Only None is supported.

    **Restrictions.**
    The potential-forcing vector implementation uses two or three components.
    """

    _gradient_noise = True

    def __init__(
        self,
        num_spatial_dims: int,
        domain_extent: float,
        num_points: int,
        dt: float,
        *,
        diffusivity: float = 0.1,
        convection_scale: float = 1.0,
        order: int = 1,
        dealiasing_fraction: float = 2 / 3,
        num_circle_points: int = 16,
        circle_radius: float = 1.0,
        sigma: float = 0.1,
        noise_alpha: float = 7.0,
        noise_spectrum: Spectrum | None = None,
        noise_symmetry: Parity | None = None,
        scheme: Literal["etdrk", "etdrk_taylor"] = "etdrk",
    ):
        self._set_taylor_scheme(scheme, order, noise_symmetry)
        d = num_spatial_dims
        if d not in (2, 3):
            raise ValueError(
                "StochasticVectorBurgers supports 2-D and 3-D. [structural] The "
                "multidimensional potential-forcing implementation is for two or "
                "three components. See "
                f"{_SCOPE_URL}"
            )
        concrete = _validate_noise_parameters(
            (
                ("sigma", sigma),
                ("noise_alpha", noise_alpha),
                ("diffusivity", diffusivity),
            )
        )
        spectrum = _resolve_spectrum(noise_alpha, noise_spectrum, default_alpha=7.0)
        super().__init__(
            d,
            domain_extent,
            num_points,
            dt,
            diffusivity=diffusivity,
            convection_scale=convection_scale,
            order=order,
            dealiasing_fraction=dealiasing_fraction,
            num_circle_points=num_circle_points,
            circle_radius=circle_radius,
        )
        self._prepare_additive_noise(
            sigma,
            spectrum,
            mean_noise=False,
            noise_symmetry=noise_symmetry,
            dealiasing_fraction=_nonlinear_fraction(
                dealiasing_fraction if order else None, convection_scale
            ),
        )
        self._prepare_taylor()
        exponent = spectrum.decay_exponent
        if (
            concrete
            and sigma != 0
            and (
                diffusivity == 0
                or (not isinstance(exponent, jax.core.Tracer) and exponent - 2 <= d + 8)
            )
        ):
            _warn_at_caller(
                "The potential Burgers sufficient regularity screen requires positive "
                "diffusivity and |k|²q decay exponent greater than d+8.",
                NoiseRegularityWarning,
            )

    def sample_increment(self, key):
        """Draw one scalar field and apply its spectral gradient to all channels."""
        if self._taylor is not None:
            return super().sample_increment(key)
        d, n = self.num_spatial_dims, self.num_points
        white = jax.random.normal(
            key, (1,) + (n,) * d, dtype=self._increment_amplitude.dtype
        )
        return (1j * self._increment_amplitude) * fft(white, num_spatial_dims=d)
