"""ERKM1.5V1 for periodic linear pointwise diffusion."""

import jax.numpy as jnp
from exponax import fft, ifft


def _erkm15_step(u_hat, increment, heat, linear, h, d, n, method):
    """Eqs. (4)–(5) and Table 1 with all seven parameters equal to one."""
    axes = {"num_spatial_dims": d}

    def physical(y):
        return ifft(y, num_points=n, **axes)

    u = physical(u_hat)
    w, integral = map(physical, increment)
    c = jnp.sum(method.kernel**2)
    sqrt_h = jnp.sqrt(h)
    f = method.nonlinear
    f1 = f(u_hat)
    drift_hat = linear * u_hat + f1
    stage2 = u_hat + h * drift_hat
    drift = (
        h * physical((f1 + f(stage2)) / 2)
        + (integral / h) * physical(f(u_hat + h * u_hat) - f1)
        + h
        * c
        * physical((f(u_hat + sqrt_h * u_hat) + f(u_hat - sqrt_h * u_hat)) / 4 - f1 / 2)
    )
    # Linear b(Y)=Y permits exact algebraic simplification of the
    # six diffusion stages. The beta4 stage contrast vanishes.
    diffusion = u * (w + (w**2 - h * c) / 2 + w * (w**2 - 3 * h * c) / 6) + physical(
        drift_hat
    ) * (h * w - integral)
    correction = linear * fft(u * (integral - h / 2 * w), **axes)
    return heat + method.half_propagator * (fft(drift + diffusion, **axes) + correction)
