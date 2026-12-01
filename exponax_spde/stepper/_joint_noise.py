"""Joint Wiener, integrated Wiener and OU increments on the periodic grid."""

from fractions import Fraction
from math import factorial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from exponax import fft

from ._base import _coarsen_additive, phi1


class _WienerPair(NamedTuple):
    delta_w: jax.Array
    time_integral: jax.Array


class _WienerTriple(NamedTuple):
    delta_w: jax.Array
    time_integral: jax.Array
    convolution: jax.Array


def _ou_taylor_coefficients():
    # Project exp(z t) onto the orthonormal pair (1, sqrt(3)(2t-1)).
    a = tuple(Fraction(1, factorial(n + 1)) for n in range(19))
    b = tuple(a[n] * Fraction(n, n + 2) for n in range(19))
    residual = tuple(
        2**n * a[n] - sum(a[i] * a[n - i] + 3 * b[i] * b[n - i] for i in range(n + 1))
        for n in range(4, 19)
    )
    return tuple(map(float, b[1:])), tuple(map(float, residual))


_OU_B, _OU_RESIDUAL = _ou_taylor_coefficients()


def _ou_weights(z):
    """Regression weights and residual deviation for the unit-interval OU kernel."""
    small = jnp.abs(z) <= 1
    t = jnp.where(small, z, 0)
    safe = jnp.where(small, 1, z)
    a = phi1(z)
    a_safe = phi1(safe)
    root_three = jnp.sqrt(jnp.asarray(3, dtype=z.dtype))
    b = root_three * (2 * jnp.exp(safe) - (safe + 2) * a_safe) / safe
    residual = phi1(2 * safe) - a_safe**2 - b**2
    b_series = root_three * t * jnp.polyval(jnp.asarray(_OU_B[::-1], z.dtype), t)
    # At zero the residual starts at z⁴/720. Factor out z² before sqrt.
    sd_series = t**2 * jnp.sqrt(
        jnp.polyval(jnp.asarray(_OU_RESIDUAL[::-1], z.dtype), t)
    )
    return (
        a,
        jnp.where(small, b_series, b),
        jnp.where(small, sd_series, jnp.sqrt(jnp.maximum(residual, 0))),
    )


def _sample_wiener(key, d, n, h, amplitude, regression=None):
    def white(subkey):
        sample = jax.random.normal(subkey, (1,) + (n,) * d, dtype=amplitude.dtype)
        return amplitude * fft(sample, num_spatial_dims=d)

    first, second, third = jax.random.split(key, 3)
    x, y = white(first), white(second)
    root_h = jnp.sqrt(jnp.asarray(h, dtype=amplitude.dtype))
    delta_w = root_h * x
    integral = (h * root_h / 2) * (x + y / jnp.sqrt(3.0))
    if regression is None:
        return _WienerPair(delta_w, integral)
    a, b, sd = regression
    convolution = root_h * (a * x + b * y + sd * white(third))
    return _WienerTriple(delta_w, integral, convolution)


def _coarsen_wiener(increments, h, propagator):
    dw = increments.delta_w
    count = dw.shape[0]
    offsets = jnp.arange(count - 1, -1, -1).reshape((count,) + (1,) * (dw.ndim - 1))
    delta_w = jnp.sum(dw, axis=0)
    integral = jnp.sum(increments.time_integral + h * offsets * dw, axis=0)
    if isinstance(increments, _WienerPair):
        return _WienerPair(delta_w, integral)
    convolution = _coarsen_additive(propagator, increments.convolution)
    return _WienerTriple(delta_w, integral, convolution)


def _wiener_amplitude(stepper, derivative):
    n = stepper.num_points
    return stepper._additive_amplitude(
        stepper._noise_weights(derivative, n),
        stepper.dx**stepper.num_spatial_dims,
        1,
        derivative,
        n,
        potential=True,
    )


def _projected_point_rate(amplitude, nonlinear, d, n):
    weights = jnp.full(amplitude.shape[-1], 2).at[0].set(1)
    if n % 2 == 0:
        weights = weights.at[-1].set(1)
    if nonlinear.dealiasing_mask is not None:
        amplitude = nonlinear.dealias(amplitude)
    return jnp.sum(weights * amplitude**2) / n**d
