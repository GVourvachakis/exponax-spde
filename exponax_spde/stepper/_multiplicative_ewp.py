"""Wagner–Platen for commutative pointwise multiplicative noise."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from exponax import fft, ifft

from ..nonlin_fun import TamedPolynomialNonlinearFun


def _signed_indices(shape):
    grid = np.indices(shape, sparse=True)
    conjugate = grid[-1] > shape[-1] // 2
    return tuple(
        np.where(conjugate, -i % n, i) for i, n in zip(grid, shape, strict=True)
    )


def _sparse_modes(amplitude, n):
    if isinstance(amplitude, jax.core.Tracer):
        return None
    shape = (n,) * (amplitude.ndim - 1)
    if np.count_nonzero(np.asarray(amplitude)) * 4 >= n ** len(shape):
        return None
    signed = np.asarray(amplitude)[(0, *_signed_indices(shape))]
    modes = tuple(tuple(map(int, k)) for k in zip(*np.nonzero(signed), strict=True))
    return modes if len(modes) * 4 < n ** len(shape) else None


class _MultiplicativeEWP(eqx.Module):
    nonlinear: TamedPolynomialNonlinearFun
    amplitude: jax.Array
    kernel: jax.Array
    half_propagator: jax.Array
    modes: tuple[tuple[int, ...], ...] | None = eqx.field(static=True)

    def _fourier_variance(self, u, d, n):
        axes = tuple(range(1, d + 1))
        signed = _signed_indices((n,) * d)
        amplitudes = self.amplitude[(slice(None), *signed)]
        mask = self.nonlinear.dealiasing_mask
        if mask is not None:
            mask = mask[(slice(None), *signed)]
        u_full = jnp.fft.fftn(u, axes=axes)
        modes = jnp.asarray(self.modes)

        def add_direction(index, variance):
            k = tuple(modes[index])
            shifted = jnp.roll(u_full, k, axis=axes)
            if mask is not None:
                shifted = mask * shifted
            projected = jnp.fft.ifftn(shifted, axes=axes)
            weight = amplitudes[(slice(None), *k)] ** 2 / n**d
            return variance + weight.reshape(1, *([1] * d)) * abs(projected) ** 2

        if not self.modes:
            return jnp.zeros_like(u)
        return jax.lax.fori_loop(0, len(self.modes), add_direction, jnp.zeros_like(u))

    def _impulse_variance(self, u, d, n):
        nonlinear = self.nonlinear
        axes = tuple(range(1, d + 1))

        def add_direction(index, variance):
            shift = jnp.unravel_index(index, (n,) * d)
            direction = u * jnp.roll(self.kernel, shift, axis=axes)
            projected = nonlinear.ifft(fft(direction, num_spatial_dims=d))
            return variance + projected**2

        return jax.lax.fori_loop(0, n**d, add_direction, jnp.zeros_like(u))

    def trace(self, u_hat, u, d, n, *, w=None):
        """Contract the projected cubic Hessian with the selected covariance."""
        nonlinear = self.nonlinear
        if w is not None:
            variance = nonlinear.ifft(fft(u * w, num_spatial_dims=d)) ** 2
        elif self.modes is None:
            variance = self._impulse_variance(u, d, n)
        else:
            variance = self._fourier_variance(u, d, n)
        projected_u = nonlinear.ifft(u_hat)

        def cubic(value):
            return nonlinear.coefficients[3] * value**3

        def first(value):
            return jax.jvp(cubic, (value,), (jnp.ones_like(value),))[1]

        second = jax.jvp(first, (projected_u,), (variance,))[1]
        return nonlinear.fft(second)

    def advance(
        self, u_hat, increment, heat, linear, h, d, n, *, increment_trace=False
    ):
        """Evaluate every nonzero term of BJK Eq. (3)."""

        def to_physical(value):
            return ifft(value, num_spatial_dims=d, num_points=n)

        def to_fourier(value):
            return fft(value, num_spatial_dims=d)

        u = to_physical(u_hat)
        w, integral = map(to_physical, increment)
        rate = jnp.sum(self.kernel**2)
        drift = linear * u_hat
        bracket = 0
        if self.nonlinear.coefficients[3] != 0:
            reaction = self.nonlinear(u_hat)
            drift = drift + reaction
            direction = (h**2 / 2) * drift + to_fourier(u * integral)
            tangent = jax.jvp(self.nonlinear, (u_hat,), (direction,))[1]
            trace = (
                (h / 4) * self.trace(u_hat, u, d, n, w=w)
                if increment_trace
                else (h**2 / 4) * self.trace(u_hat, u, d, n)
            )
            bracket = h * reaction + tangent + trace

        hermite = w + (w**2 - h * rate) / 2 + w * (w**2 - 3 * h * rate) / 6
        mixed = to_physical(drift) * (h * w - integral)
        bracket = bracket + to_fourier(u * hermite + mixed)
        bracket = bracket + linear * to_fourier(u * (integral - h / 2 * w))
        return heat + self.half_propagator * bracket
