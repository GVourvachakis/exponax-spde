"""Wagner–Platen for commutative pointwise multiplicative noise."""

import equinox as eqx
import jax
import jax.numpy as jnp
from exponax import fft, ifft

from ..nonlin_fun import TamedPolynomialNonlinearFun


class _MultiplicativeEWP(eqx.Module):
    nonlinear: TamedPolynomialNonlinearFun
    amplitude: jax.Array
    kernel: jax.Array
    half_propagator: jax.Array

    def trace(self, u_hat, u, d, n):
        """Contract the projected cubic Hessian with B(u) Q B(u)*."""
        nonlinear = self.nonlinear
        axes = tuple(range(1, d + 1))

        def add_direction(index, variance):
            shift = jnp.unravel_index(index, (n,) * d)
            direction = u * jnp.roll(self.kernel, shift, axis=axes)
            projected = nonlinear.ifft(fft(direction, num_spatial_dims=d))
            return variance + projected**2

        variance = jax.lax.fori_loop(0, n**d, add_direction, jnp.zeros_like(u))
        projected_u = nonlinear.ifft(u_hat)

        def cubic(value):
            return nonlinear.coefficients[3] * value**3

        def first(value):
            return jax.jvp(cubic, (value,), (jnp.ones_like(value),))[1]

        second = jax.jvp(first, (projected_u,), (variance,))[1]
        return nonlinear.fft(second)

    def advance(self, u_hat, increment, heat, linear, h, d, n):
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
            bracket = h * reaction + tangent + (h**2 / 4) * self.trace(u_hat, u, d, n)

        hermite = w + (w**2 - h * rate) / 2 + w * (w**2 - 3 * h * rate) / 6
        mixed = to_physical(drift) * (h * w - integral)
        bracket = bracket + to_fourier(u * hermite + mixed)
        bracket = bracket + linear * to_fourier(u * (integral - h / 2 * w))
        return heat + self.half_propagator * bracket
