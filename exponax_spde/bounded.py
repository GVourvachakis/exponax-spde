"""Cell-centred stochastic steppers on rectangular bounded domains."""

from types import SimpleNamespace
from typing import ClassVar, Literal

import equinox as eqx
import exponax as ex
import jax
import jax.numpy as jnp
from jax.scipy.fft import dctn, idctn
from jaxtyping import Array

from ._cutoff import _nonlinear_fraction, _warn_bounded_cutoff
from ._increments import _validate_increment
from ._scope import _SCOPE_URL
from ._warnings import NoiseRegularityWarning, _warn_at_caller
from .noise import Modes, Spectrum, _resolve_spectrum
from .stepper._base import _coarsen_additive, _validate_noise_parameters, phi1

__all__ = [
    "StochasticDiffusion",
    "StochasticAllenCahn",
    "StochasticCahnHilliard",
    "StochasticSwiftHohenberg",
    "to_coefficients",
    "to_physical",
    "Boundary",
    "NoiseBasis",
]

Boundary = Literal["neumann", "dirichlet"]
NoiseBasis = Literal["orthonormal", "unnormalised"]
_ETDRK = (
    ex.etdrk.ETDRK0,
    ex.etdrk.ETDRK1,
    ex.etdrk.ETDRK2,
    ex.etdrk.ETDRK3,
    ex.etdrk.ETDRK4,
)


def _axes(field, boundary):
    if boundary not in ("neumann", "dirichlet"):
        raise ValueError("boundary must be 'neumann' or 'dirichlet'.")
    if field.ndim < 2 or any(length < 1 for length in field.shape[1:]):
        raise ValueError("Expected a nonempty channel-first spatial field.")
    return tuple(range(1, field.ndim))


def _alternate(field, axes):
    for axis in axes:
        shape = (1,) * axis + (-1,) + (1,) * (field.ndim - axis - 1)
        sign = 1 - 2 * (jnp.arange(field.shape[axis]) % 2)
        field = field * sign.reshape(shape)
    return field


def to_coefficients(u: Array, boundary: Boundary) -> Array:
    """Transform a field with an orthonormal DCT-II or DST-II.

    Args:
        u: Channel-first field on the cell-centred grid.
        boundary: Neumann for cosine or Dirichlet for sine coefficients.

    Returns:
        Channel-first real coefficients of the same shape.
    """
    axes = _axes(u, boundary)
    if boundary == "neumann":
        return dctn(u, axes=axes, norm="ortho")
    return jnp.flip(dctn(_alternate(u, axes), axes=axes, norm="ortho"), axis=axes)


def to_physical(coefficients: Array, boundary: Boundary) -> Array:
    """Invert the orthonormal bounded-domain transform.

    Args:
        coefficients: Channel-first real coefficients.
        boundary: Neumann for cosine or Dirichlet for sine coefficients.

    Returns:
        Real field on the cell-centred grid.
    """
    axes = _axes(coefficients, boundary)
    if boundary == "neumann":
        return idctn(coefficients, axes=axes, norm="ortho")
    return _alternate(
        idctn(jnp.flip(coefficients, axis=axes), axes=axes, norm="ortho"), axes
    )


class _NonlinearOnGrid(eqx.Module):
    parent: ex.nonlin_fun.BaseNonlinearFun
    boundary: Boundary = eqx.field(static=True)
    mask: Array | None

    def __call__(self, coefficients):
        # Bind the parent evaluation to the bounded FFT hooks. The parent's
        # rFFT-specific mask is unused. Its polynomial and Laplacian stay intact.
        return type(self.parent).__call__(self, coefficients)

    @property
    def coefficients(self):
        return self.parent.coefficients

    @property
    def laplace_operator(self):
        return self.parent.laplace_operator.real

    @property
    def scale(self):
        return self.parent.scale

    def dealias(self, coefficients):
        return coefficients if self.mask is None else self.mask * coefficients

    def fft(self, u):
        if u.ndim == self.parent.num_spatial_dims:
            # The upstream Cahn–Hilliard polynomial drops its channel axis.
            return self.dealias(to_coefficients(u[None], self.boundary))[0]
        return self.dealias(to_coefficients(u, self.boundary))

    def ifft(self, coefficients):
        return to_physical(self.dealias(coefficients), self.boundary)


def _mode_weights(spectrum, k_squared, low_index, num_points):
    if not isinstance(spectrum, Modes):
        return spectrum(k_squared)
    if not spectrum.reflect:
        raise ValueError(
            "Directional Modes require a periodic grid. [structural] Directional "
            "periodic pairs are not the sine or cosine eigenbasis of these "
            "boundaries. See "
            f"{_SCOPE_URL}"
        )
    d = k_squared.ndim - 1
    if len(spectrum.indices[0]) != d:
        raise ValueError("Modes index dimension must match the bounded grid.")
    if any(
        not low_index <= j < low_index + num_points
        for mode in spectrum.indices
        for j in mode
    ):
        raise ValueError("Modes indices are outside the selected bounded basis.")
    coordinates = tuple(
        jnp.asarray(axis) - low_index for axis in zip(*spectrum.indices, strict=True)
    )
    return (
        jnp.zeros_like(k_squared)
        .at[(0, *coordinates)]
        .set(jnp.asarray(spectrum.weights, dtype=k_squared.dtype))
    )


class _BoundedStepper(eqx.Module):
    """Shared real-coefficient solver and exact additive OU increments.

    **Restrictions.**
    The sine and cosine transforms cover dimensions one through three. Directional
    periodic Modes and pointwise multiplicative forcing are not supported in these
    bases.
    """

    _parent: ClassVar[type[ex.BaseStepper]]
    _linear_order: ClassVar[int] = 2
    noise_type: ClassVar[str] = "additive"

    num_spatial_dims: int = eqx.field(static=True)
    num_points: int = eqx.field(static=True)
    num_channels: int = eqx.field(static=True)
    boundary: Boundary = eqx.field(static=True)
    noise_basis: NoiseBasis = eqx.field(static=True)
    mean_noise: bool = eqx.field(static=True)
    order: int = eqx.field(static=True)
    domain_extent: float
    dt: float
    sigma: float
    noise_spectrum: Spectrum
    dealiasing_fraction: float | None
    _k_squared: Array
    _mask: Array | None
    _propagator: Array
    _increment_amplitude: Array
    _integrator: eqx.Module

    def _parent_context(self):
        return self

    def _setup(
        self,
        d,
        length,
        m,
        dt,
        *,
        boundary,
        sigma,
        noise_alpha,
        noise_spectrum,
        noise_basis,
        mean_noise,
        dealiasing_fraction,
        order,
        num_circle_points,
        circle_radius,
        conservative=False,
        nonlinear_coefficients=(),
    ):
        if d not in (1, 2, 3):
            raise ValueError(
                "Bounded steppers require 1–3 spatial dimensions. [not yet validated] "
                "The cell-centred sine and cosine models were validated only in one "
                "through three dimensions. See "
                f"{_SCOPE_URL}"
            )
        if not isinstance(m, int) or m < 1:
            raise ValueError("num_points must be a positive integer.")
        if boundary not in ("neumann", "dirichlet"):
            raise ValueError("boundary must be 'neumann' or 'dirichlet'.")
        if noise_basis not in ("orthonormal", "unnormalised"):
            raise ValueError("noise_basis must be 'orthonormal' or 'unnormalised'.")
        if order not in range(5):
            raise ValueError("order must be one of 0, 1, 2, 3 or 4.")
        concrete = _validate_noise_parameters(
            (
                ("sigma", sigma),
                ("noise_alpha", noise_alpha),
                ("domain_extent", length),
                ("dt", dt),
            )
        )
        if concrete and (length == 0 or dt == 0):
            raise ValueError("domain_extent and dt must be positive.")
        self.domain_extent, self.dt = length, dt
        self.num_spatial_dims, self.num_points, self.num_channels = d, m, 1
        self.boundary, self.noise_basis, self.mean_noise = (
            boundary,
            noise_basis,
            mean_noise,
        )
        self.order, self.dealiasing_fraction = order, dealiasing_fraction
        self.sigma = sigma
        self.noise_spectrum = _resolve_spectrum(
            noise_alpha, noise_spectrum, conservative=conservative
        )
        exponent = self.noise_spectrum.decay_exponent
        if (
            concrete
            and sigma != 0
            and not isinstance(exponent, jax.core.Tracer)
            and exponent <= d - self._linear_order
        ):
            _warn_at_caller(
                "The bounded noise spectrum fails the continuum point-variance "
                "screen. The finite-grid model is available.",
                NoiseRegularityWarning,
            )

        low = int(boundary == "dirichlet")
        indices = jnp.arange(low, low + m)
        waves = jnp.pi * indices / length
        derivative = 1j * jnp.stack(jnp.meshgrid(*(waves,) * d, indexing="ij"))
        self._k_squared = -jnp.sum(derivative**2, axis=0, keepdims=True).real
        context = self._parent_context()
        symbol = self._parent._build_linear_operator(context, derivative)
        linear = eqx.error_if(
            symbol.real,
            jnp.any(symbol.imag != 0),
            "The bounded linear symbol must be real.",
        )
        self._propagator = jnp.exp(dt * linear)
        self._mask = None
        if dealiasing_fraction is not None:
            active = indices <= dealiasing_fraction * m - 1
            sparsely = jnp.meshgrid(*(active,) * d, indexing="ij", sparse=True)
            self._mask = jnp.ones((1,) + (m,) * d, dtype=bool)
            for axis_mask in sparsely:
                self._mask = self._mask & axis_mask

        if order == 0:
            self._integrator = _ETDRK[0](dt, linear)
        else:
            fraction = _nonlinear_fraction(dealiasing_fraction, *nonlinear_coefficients)
            _warn_bounded_cutoff(
                linear, fraction, self._mask, length, low, dt, sigma, noise_alpha
            )
            parent = self._parent._build_nonlinear_fun(context, derivative)
            nonlinear = _NonlinearOnGrid(parent, boundary, self._mask)
            self._integrator = _ETDRK[order](
                dt,
                linear,
                nonlinear,
                num_circle_points=num_circle_points,
                circle_radius=circle_radius,
            )

        q = _mode_weights(self.noise_spectrum, self._k_squared, low, m)
        if boundary == "neumann" and not mean_noise:
            q = q.at[(0,) * (d + 1)].set(0)
        if noise_basis == "unnormalised":
            endpoint = 0 if boundary == "neumann" else m
            axis_norm = jnp.where(indices == endpoint, length, length / 2)
            for factor in jnp.meshgrid(*(axis_norm,) * d, indexing="ij", sparse=True):
                q = q * factor
        variance = dt * phi1(2 * dt * linear)
        self._increment_amplitude = sigma * jnp.sqrt(q * variance / (length / m) ** d)

    def to_coefficients(self, u):
        """Transform a field on this stepper's grid."""
        if u.shape != self._increment_amplitude.shape:
            raise ValueError(f"Expected field shape {self._increment_amplitude.shape}.")
        return to_coefficients(u, self.boundary)

    def to_physical(self, coefficients):
        """Invert coefficients on this stepper's grid."""
        return to_physical(coefficients, self.boundary)

    def sample_increment(self, key):
        """Sample the exact convolution in the real bounded basis."""
        amp = self._increment_amplitude
        return amp * jax.random.normal(key, amp.shape, dtype=amp.dtype)

    def step_with_increment(self, coefficients, increment):
        """Advance the bounded coefficients with a supplied OU increment."""
        expected = self._increment_amplitude.shape
        if coefficients.shape != expected:
            raise ValueError(f"Expected coefficient shape {expected}.")
        _validate_increment(increment, self._increment_amplitude)
        return self._integrator.step_fourier(coefficients) + increment

    def coarsen_increments(self, increments):
        """Combine consecutive fine increments with the exact propagator."""
        _validate_increment(increments, self._increment_amplitude, stacked=True)
        return _coarsen_additive(self._propagator, increments)

    def step_fourier(self, coefficients, *, key):
        """Advance DCT or DST coefficients, using the increment-API name."""
        return self.step_with_increment(coefficients, self.sample_increment(key))

    def __call__(self, u, *, key):
        """Advance the physical field on the bounded grid."""
        return self.to_physical(self.step_fourier(self.to_coefficients(u), key=key))


class StochasticDiffusion(_BoundedStepper):
    """Isotropic bounded heat flow with additive OU forcing.

    Args:
        num_spatial_dims (int): Number of spatial dimensions.
        domain_extent (float): Side length of the domain on every axis.
        num_points (int): Number of grid points per spatial axis.
        dt (float): Time between consecutive states.
        boundary: Neumann or Dirichlet boundary conditions on the cell-centred grid.
        diffusivity (float): Diffusion coefficient.
        sigma (float): Physical noise intensity.
        noise_alpha (float): Matérn exponent when no explicit spectrum is supplied.
        noise_spectrum: Explicit spectrum. Leave the Matérn exponent at its default when
            supplied.
        noise_basis: Orthonormal forcing or forcing in the unnormalised sine/cosine
            basis.
        mean_noise (bool): Whether to force the constant mode when it exists.
        order (int): Order of the exponential integrator for the drift.
        num_circle_points (int): Number of quadrature points for the ETDRK contour
            integral.
        circle_radius (float): Radius of the ETDRK contour integral.

    **Restrictions.**
    Periodic directional Modes and multiplicative noise have no bounded covariance path.
    """

    _parent = ex.stepper.Diffusion
    diffusivity: float

    def __init__(
        self,
        num_spatial_dims,
        domain_extent,
        num_points,
        dt,
        *,
        boundary: Boundary = "neumann",
        diffusivity=0.01,
        sigma=0.1,
        noise_alpha=1.0,
        noise_spectrum: Spectrum | None = None,
        noise_basis: NoiseBasis = "orthonormal",
        mean_noise=True,
        order=0,
        num_circle_points=16,
        circle_radius=1.0,
    ):
        _validate_noise_parameters((("diffusivity", diffusivity),))
        self.diffusivity = diffusivity
        self._setup(
            num_spatial_dims,
            domain_extent,
            num_points,
            dt,
            boundary=boundary,
            sigma=sigma,
            noise_alpha=noise_alpha,
            noise_spectrum=noise_spectrum,
            noise_basis=noise_basis,
            mean_noise=mean_noise,
            dealiasing_fraction=None,
            order=order,
            num_circle_points=num_circle_points,
            circle_radius=circle_radius,
        )

    def _parent_context(self):
        return SimpleNamespace(
            diffusivity=jnp.eye(self.num_spatial_dims) * self.diffusivity,
            num_spatial_dims=self.num_spatial_dims,
            num_points=self.num_points,
        )


class StochasticAllenCahn(_BoundedStepper):
    """Bounded Allen–Cahn with untamed ETDRK drift and additive OU forcing.

    Args:
        num_spatial_dims (int): Number of spatial dimensions.
        domain_extent (float): Side length of the domain on every axis.
        num_points (int): Number of grid points per spatial axis.
        dt (float): Time between consecutive states.
        boundary: Neumann or Dirichlet boundary conditions on the cell-centred grid.
        diffusivity (float): Diffusion coefficient.
        lambda_ (float): Reaction coefficient of $u-u^3$.
        sigma (float): Physical noise intensity.
        noise_alpha (float): Matérn exponent when no explicit spectrum is supplied.
        noise_spectrum: Explicit spectrum. Leave the Matérn exponent at its default when
            supplied.
        noise_basis: Orthonormal forcing or forcing in the unnormalised sine/cosine
            basis.
        mean_noise (bool): Whether to force the constant mode when it exists.
        dealiasing_fraction (float): Fraction of spatial modes retained for the
            nonlinear
            evaluation.
        order (int): Order of the exponential integrator for the drift.
        num_circle_points (int): Number of quadrature points for the ETDRK contour
            integral.
        circle_radius (float): Radius of the ETDRK contour integral.

    **Restrictions.**
    The bounded sine/cosine implementation is additive-only and has no
    multiplicative replay.
    """

    _parent = ex.stepper.reaction.AllenCahn
    diffusivity: float
    lambda_: float

    def __init__(
        self,
        num_spatial_dims,
        domain_extent,
        num_points,
        dt,
        *,
        boundary: Boundary = "neumann",
        diffusivity=0.01,
        lambda_=1.0,
        sigma=0.1,
        noise_alpha=1.0,
        noise_spectrum: Spectrum | None = None,
        noise_basis: NoiseBasis = "orthonormal",
        mean_noise=True,
        dealiasing_fraction=0.5,
        order=1,
        num_circle_points=16,
        circle_radius=1.0,
    ):
        _validate_noise_parameters((("diffusivity", diffusivity),))
        self.diffusivity, self.lambda_ = diffusivity, lambda_
        self._setup(
            num_spatial_dims,
            domain_extent,
            num_points,
            dt,
            boundary=boundary,
            sigma=sigma,
            noise_alpha=noise_alpha,
            noise_spectrum=noise_spectrum,
            noise_basis=noise_basis,
            mean_noise=mean_noise,
            dealiasing_fraction=dealiasing_fraction,
            order=order,
            num_circle_points=num_circle_points,
            circle_radius=circle_radius,
            nonlinear_coefficients=(lambda_,),
        )

    @property
    def first_order_coefficient(self):
        return self.lambda_

    @property
    def third_order_coefficient(self):
        return -self.lambda_


class StochasticCahnHilliard(_BoundedStepper):
    """Bounded Cahn–Hilliard, with unforced DC and Cook noise by default.

    Args:
        num_spatial_dims (int): Number of spatial dimensions.
        domain_extent (float): Side length of the domain on every axis.
        num_points (int): Number of grid points per spatial axis.
        dt (float): Time between consecutive states.
        boundary: Neumann or Dirichlet boundary conditions on the cell-centred grid.
        diffusivity (float): Diffusion coefficient.
        gamma (float): Coefficient of the squared Laplacian relative to the diffusivity.
        first_order_coefficient (float): Linear coefficient in the chemical potential.
        third_order_coefficient (float): Cubic coefficient in the chemical potential.
        sigma (float): Physical noise intensity.
        noise_alpha (float): Matérn exponent when no explicit spectrum is supplied.
        noise_spectrum: Explicit spectrum. Leave the Matérn exponent at its default when
            supplied.
        noise_basis: Orthonormal forcing or forcing in the unnormalised sine/cosine
            basis.
        dealiasing_fraction (float): Fraction of spatial modes retained for the
            nonlinear
            evaluation.
        order (int): Order of the exponential integrator for the drift.
        num_circle_points (int): Number of quadrature points for the ETDRK contour
            integral.
        circle_radius (float): Radius of the ETDRK contour integral.

    **Restrictions.**
    Bounded forcing uses the sine or cosine eigenbasis and is additive-only.
    """

    _parent = ex.stepper.reaction.CahnHilliard
    _linear_order = 4
    diffusivity: float
    gamma: float
    first_order_coefficient: float
    third_order_coefficient: float

    def __init__(
        self,
        num_spatial_dims,
        domain_extent,
        num_points,
        dt,
        *,
        boundary: Boundary = "neumann",
        diffusivity=0.01,
        gamma=0.001,
        first_order_coefficient=-1.0,
        third_order_coefficient=1.0,
        sigma=0.1,
        noise_alpha=1.0,
        noise_spectrum: Spectrum | None = None,
        noise_basis: NoiseBasis = "orthonormal",
        dealiasing_fraction=0.5,
        order=1,
        num_circle_points=16,
        circle_radius=1.0,
    ):
        _validate_noise_parameters((("diffusivity", diffusivity), ("gamma", gamma)))
        self.diffusivity, self.gamma = diffusivity, gamma
        self.first_order_coefficient = first_order_coefficient
        self.third_order_coefficient = third_order_coefficient
        self._setup(
            num_spatial_dims,
            domain_extent,
            num_points,
            dt,
            boundary=boundary,
            sigma=sigma,
            noise_alpha=noise_alpha,
            noise_spectrum=noise_spectrum,
            noise_basis=noise_basis,
            mean_noise=False,
            dealiasing_fraction=dealiasing_fraction,
            order=order,
            num_circle_points=num_circle_points,
            circle_radius=circle_radius,
            conservative=True,
            nonlinear_coefficients=(diffusivity * third_order_coefficient,),
        )


class StochasticSwiftHohenberg(_BoundedStepper):
    """Bounded Swift–Hohenberg with an odd reaction under Dirichlet data.

    Args:
        num_spatial_dims (int): Number of spatial dimensions.
        domain_extent (float): Side length of the domain on every axis.
        num_points (int): Number of grid points per spatial axis.
        dt (float): Time between consecutive states.
        boundary: Neumann or Dirichlet boundary conditions on the cell-centred grid.
        reactivity (float): Linear growth rate.
        critical_number (float): The constant added to the Laplacian before squaring.
        polynomial_coefficients (tuple[float, ...]): Coefficients in ascending order of
            power.
        sigma (float): Physical noise intensity.
        noise_alpha (float): Matérn exponent when no explicit spectrum is supplied.
        noise_spectrum: Explicit spectrum. Leave the Matérn exponent at its default when
            supplied.
        noise_basis: Orthonormal forcing or forcing in the unnormalised sine/cosine
            basis.
        mean_noise (bool): Whether to force the constant mode when it exists.
        dealiasing_fraction (float): Fraction of spatial modes retained for the
            nonlinear
            evaluation.
        order (int): Order of the exponential integrator for the drift.
        num_circle_points (int): Number of quadrature points for the ETDRK contour
            integral.
        circle_radius (float): Radius of the ETDRK contour integral.

    **Restrictions.**
    Dirichlet needs a concrete odd polynomial to preserve the odd extension.
    """

    _parent = ex.stepper.reaction.SwiftHohenberg
    _linear_order = 4
    reactivity: float
    critical_number: float
    polynomial_coefficients: tuple[float, ...]

    def __init__(
        self,
        num_spatial_dims,
        domain_extent,
        num_points,
        dt,
        *,
        boundary: Boundary = "neumann",
        reactivity=0.7,
        critical_number=1.0,
        polynomial_coefficients=(0.0, 0.0, 1.0, -1.0),
        sigma=0.1,
        noise_alpha=1.0,
        noise_spectrum: Spectrum | None = None,
        noise_basis: NoiseBasis = "orthonormal",
        mean_noise=True,
        dealiasing_fraction=0.5,
        order=1,
        num_circle_points=16,
        circle_radius=1.0,
    ):
        if boundary == "dirichlet" and any(
            isinstance(c, jax.core.Tracer) or c != 0
            for c in polynomial_coefficients[::2]
        ):
            raise ValueError(
                "Dirichlet Swift–Hohenberg requires a concrete odd polynomial. "
                "[reaction-specific] The odd extension representing Dirichlet "
                "conditions is preserved only by a concrete odd polynomial. See "
                f"{_SCOPE_URL}"
            )
        self.reactivity, self.critical_number = reactivity, critical_number
        self.polynomial_coefficients = tuple(polynomial_coefficients)
        self._setup(
            num_spatial_dims,
            domain_extent,
            num_points,
            dt,
            boundary=boundary,
            sigma=sigma,
            noise_alpha=noise_alpha,
            noise_spectrum=noise_spectrum,
            noise_basis=noise_basis,
            mean_noise=mean_noise,
            dealiasing_fraction=dealiasing_fraction,
            order=order,
            num_circle_points=num_circle_points,
            circle_radius=circle_radius,
            nonlinear_coefficients=polynomial_coefficients[2:],
        )
