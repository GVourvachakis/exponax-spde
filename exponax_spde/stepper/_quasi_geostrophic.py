"""Periodic stochastic β-plane quasi-geostrophic flow."""

from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from exponax import fft, ifft, spectral
from exponax.nonlin_fun import VorticityConvection2d
from jaxtyping import Array

from .._cutoff import _nonlinear_fraction
from ..noise import Spectrum
from ._base import _BaseStochasticStepper
from ._complex_etdrk import _make_etdrk
from ._navier_stokes import _vorticity_spectrum


class StochasticQuasiGeostrophic(_BaseStochasticStepper):
    r"""Periodic two-dimensional β-plane flow with additive Itô forcing.

    The scalar state is the potential-vorticity anomaly $q=(\Delta-F)\psi$.
    The streamfunction has zero mean. The drift uses ETDRK4 for
    $-bJ(\psi,q)-\beta\psi_x-rq+\nu\Delta q$. Supply $F=0$ for the
    barotropic case or a positive inverse squared deformation radius for
    equivalent-barotropic flow. The exact finite-grid linear kick uses
    the real damping rate for covariance and the full complex symbol for
    coarsening.

    Args:
        num_spatial_dims: Spatial dimension, which must be two.
        domain_extent: Periodic square side length.
        num_points: Grid points along each axis.
        dt: Time step.
        beta: Meridional gradient of planetary vorticity.
        deformation_parameter: Non-negative inverse squared deformation radius.
        linear_drag: Non-negative damping rate $r$.
        diffusivity: Non-negative potential-vorticity diffusivity $\nu$.
        convection_scale: Jacobian coefficient $b$. Use zero for the linear law.
        dealiasing_fraction: Retained fraction for the quadratic Jacobian.
        sigma: Physical amplitude of the additive forcing.
        noise_alpha: Matérn exponent when no spectrum is supplied.
        noise_spectrum: Explicit Fourier power spectrum.

    The DC state and forcing are zero. On even grids the odd Rossby symbol
    vanishes at the first-axis Nyquist frequency to preserve realness.
    """

    _complex_symbol: ClassVar[bool] = True
    beta: float
    deformation_parameter: float
    linear_drag: float
    diffusivity: float
    convection_scale: float
    dealiasing_fraction: float
    _inverse: Array
    _etdrk: eqx.Module

    def __init__(
        self,
        num_spatial_dims: int,
        domain_extent: float,
        num_points: int,
        dt: float,
        *,
        beta: float = 1.0,
        deformation_parameter: float = 0.0,
        linear_drag: float = 0.0,
        diffusivity: float = 0.01,
        convection_scale: float = 1.0,
        dealiasing_fraction: float = 2 / 3,
        sigma: float = 0.1,
        noise_alpha: float = 1.0,
        noise_spectrum: Spectrum | None = None,
    ):
        spectrum = _vorticity_spectrum(
            num_spatial_dims, sigma, diffusivity, noise_alpha, noise_spectrum
        )
        for name, value in (
            ("beta", beta),
            ("deformation_parameter", deformation_parameter),
            ("linear_drag", linear_drag),
        ):
            if not isinstance(value, jax.core.Tracer):
                if not jnp.isfinite(value):
                    raise ValueError(f"{name} must be finite.")
                if name != "beta" and value < 0:
                    raise ValueError(f"{name} must be non-negative.")
        self.beta = beta
        self.deformation_parameter = deformation_parameter
        self.linear_drag = linear_drag
        self.diffusivity = diffusivity
        self.convection_scale = convection_scale
        self.dealiasing_fraction = dealiasing_fraction
        derivative = spectral.build_derivative_operator(
            num_spatial_dims, domain_extent, num_points
        )
        laplacian = spectral.build_laplace_operator(derivative).real
        nonzero = laplacian != 0
        denominator = jnp.where(nonzero, deformation_parameter - laplacian, 1)
        self._inverse = jnp.where(nonzero, -1 / denominator, 0)
        super().__init__(
            num_spatial_dims, domain_extent, num_points, dt, num_channels=1, order=0
        )
        self._etdrk = _make_etdrk(
            4,
            dt,
            self._build_linear_operator(derivative),
            self._build_nonlinear_fun(derivative),
        )
        self._prepare_additive_noise(
            sigma,
            spectrum,
            mean_noise=False,
            dealiasing_fraction=_nonlinear_fraction(
                dealiasing_fraction, convection_scale
            ),
        )

    def _build_linear_operator(self, derivative_operator):
        laplacian = spectral.build_laplace_operator(derivative_operator)
        dx_symbol = derivative_operator[:1]
        if self.num_points % 2 == 0:
            dx_symbol = dx_symbol.at[:, self.num_points // 2, :].set(0)
        return (
            self.diffusivity * laplacian
            - self.linear_drag
            - self.beta * dx_symbol * self._inverse
        )

    def _build_nonlinear_fun(self, derivative_operator):
        # Exponax uses (ψ_y, -ψ_x) with its inverse Laplacian. This model
        # uses (-ψ_y, ψ_x) and the inversion for potential vorticity.
        flux = VorticityConvection2d(
            2,
            self.num_points,
            derivative_operator=derivative_operator,
            convection_scale=-self.convection_scale,
            dealiasing_fraction=self.dealiasing_fraction,
        )
        return eqx.tree_at(lambda item: item.inv_laplacian, flux, self._inverse)

    def _drift_step(self, u_hat):
        return self._etdrk.step_fourier(u_hat.at[:, 0, 0].set(0))

    def step_with_increment(self, u_hat: Array, increment: Array) -> Array:
        """Advance the raw rFFT state with the supplied kick and zero DC."""
        return super().step_with_increment(u_hat, increment).at[:, 0, 0].set(0)

    def streamfunction(self, q: Array) -> Array:
        """Recover the zero-mean streamfunction from a physical PV field."""
        return ifft(
            self._inverse * fft(q, num_spatial_dims=2),
            num_spatial_dims=2,
            num_points=self.num_points,
        )
