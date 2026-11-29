"""Grid-consistent energies for channel-first fields."""

from math import prod as _prod

import jax.numpy as _jnp
from exponax import fft as _fft
from exponax import ifft as _ifft
from exponax import spectral as _spectral

from .bounded import to_coefficients as _bounded_transform

__all__ = ["ginzburg_landau", "van_der_waals", "swift_hohenberg", "quadratic_energy"]


def quadratic_energy(u, weights=None, *, boundary=None):
    """Return half the squared L² norm per unit volume.

    Optional weights are Fourier multipliers broadcastable to the rFFT grid.
    When boundary is given, use DCT-II or DST-II coefficients and unit
    Parseval weights. A scalar domain volume converts the mean-square norm to a physical
    integral. The rFFT Parseval weights count conjugate modes automatically.
    """
    if u.ndim < 2:
        raise ValueError(
            "Expected a channel-first field with at least one spatial axis."
        )
    if boundary is not None:
        power = _bounded_transform(u, boundary) ** 2
        if weights is not None:
            power = power * weights
        return 0.5 * _jnp.sum(power) / _prod(u.shape[1:])
    d = u.ndim - 1
    power = _jnp.abs(_fft(u, num_spatial_dims=d)) ** 2
    n = u.shape[-1]
    counts = _jnp.full(power.shape[-1], 2, dtype=power.dtype).at[0].set(1)
    if n % 2 == 0:
        counts = counts.at[-1].set(1)
    if weights is not None:
        power = power * weights
    return 0.5 * _jnp.sum(counts * power) / _prod(u.shape[1:]) ** 2


def _grid(stepper, u):
    d, n, length = stepper.num_spatial_dims, stepper.num_points, stepper.domain_extent
    if u.shape != (stepper.num_channels,) + (n,) * d:
        raise ValueError("The field shape must match the stepper's channel-first grid.")
    if getattr(stepper, "boundary", None) is not None:
        return stepper._k_squared, length**d
    derivative = _spectral.build_derivative_operator(d, length, n)
    return -_jnp.sum(derivative**2, axis=0).real, length**d


def _projected_field(stepper, u):
    if getattr(stepper, "boundary", None) is not None:
        if stepper._mask is None:
            return u
        return stepper.to_physical(stepper._mask * stepper.to_coefficients(u))
    fraction = getattr(
        stepper,
        "_dealiasing_fraction_stoch",
        getattr(stepper, "dealiasing_fraction", None),
    )
    if fraction is None or getattr(stepper, "scheme", "etdrk") != "etdrk":
        return u
    d, n = stepper.num_spatial_dims, stepper.num_points
    mask = _spectral.low_pass_filter_mask(d, n, cutoff=fraction * (n // 2) - 1)
    return _ifft(mask * _fft(u, num_spatial_dims=d), num_spatial_dims=d, num_points=n)


def ginzburg_landau(stepper, u):
    """Integrate the Allen–Cahn gradient term and quartic double well."""
    k2, volume = _grid(stepper, u)
    projected = _projected_field(stepper, u)
    potential = 0.25 * stepper.lambda_ * _jnp.mean(projected**4 - 2 * u**2 + 1)
    return volume * (
        stepper.diffusivity
        * quadratic_energy(u, k2, boundary=getattr(stepper, "boundary", None))
        + potential
    )


def van_der_waals(stepper, u):
    """Integrate the Cahn–Hilliard free energy in the H⁻¹ gradient-flow convention.

    With exponax coefficients c1 and c3, the polynomial in the chemical
    potential is c1·u + c3·u³. The paper's reaction f is its negative.
    Diffusivity multiplies the full energy, leaving −Δ as the mobility.
    """
    k2, volume = _grid(stepper, u)
    c1, c3 = stepper.first_order_coefficient, stepper.third_order_coefficient
    projected = _projected_field(stepper, u)
    potential = _jnp.mean(c1 * u**2 / 2 + c3 * projected**4 / 4)
    return (
        stepper.diffusivity
        * volume
        * (
            stepper.gamma
            * quadratic_energy(u, k2, boundary=getattr(stepper, "boundary", None))
            + potential
        )
    )


def swift_hohenberg(stepper, u):
    """Integrate the Swift–Hohenberg squared operator and polynomial potential."""
    k2, volume = _grid(stepper, u)
    linear = (stepper.critical_number - k2) ** 2 - stepper.reactivity
    projected = _projected_field(stepper, u)
    potential = sum(
        coefficient * _jnp.mean(projected ** (i + 1)) / (i + 1)
        for i, coefficient in enumerate(stepper.polynomial_coefficients)
    )
    return volume * (
        quadratic_energy(u, linear, boundary=getattr(stepper, "boundary", None))
        - potential
    )
