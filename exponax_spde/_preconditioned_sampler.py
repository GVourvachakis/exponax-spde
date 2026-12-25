"""Postprocessed sampler for periodic one-dimensional gradient equations."""

from collections.abc import Callable
from math import isfinite, pi
from operator import index

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from exponax import fft, ifft, spectral
from jax import Array


def _positive_count(value, name):
    try:
        count = index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc
    if isinstance(value, (bool, np.bool_)) or count < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return count


class PreconditionedSampler(eqx.Module):
    """Sample an invariant law on a one-dimensional periodic grid.

    The pointwise drift must be globally Lipschitz and the negative gradient
    of a potential. Its Lipschitz constant must be below the smallest
    retained eigenvalue of damping minus diffusivity times the Laplacian.
    Pass concrete constructor parameters. The preconditioner acts on all
    modes or on the mean-zero modes when a fixed mean is supplied. The
    samples carry no physical time and do not give transition estimates
    or physical time correlations.

    Args:
        num_points: Positive number of periodic collocation points.
        domain_extent: Positive period.
        drift: Pointwise JAX callable preserving the shape and real dtype.
        step_size: Positive algorithmic step size.
        diffusivity: Non-negative Laplacian coefficient.
        damping: Constant shift making the operator strictly positive on
            the retained modes. A free mean requires positive damping.
        sigma: Non-negative amplitude of finite-grid white noise.
        fixed_mean: Mean to preserve, or None to sample the mean.
    """

    num_points: int = eqx.field(static=True)
    _drift: Callable[[Array], Array] = eqx.field(static=True)
    _step_size: float = eqx.field(static=True)
    _fixed_mean: float | None = eqx.field(static=True)
    _inverse: Array
    _initial_scale: Array
    _kick_scale: Array

    def __init__(
        self,
        num_points: int,
        domain_extent: float,
        drift: Callable[[Array], Array],
        *,
        step_size: float,
        diffusivity: float,
        damping: float,
        sigma: float,
        fixed_mean: float | None = None,
    ) -> None:
        self.num_points = _positive_count(num_points, "num_points")
        try:
            extent, h, nu, kappa, sigma = map(
                float, (domain_extent, step_size, diffusivity, damping, sigma)
            )
            mean = None if fixed_mean is None else float(fixed_mean)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Sampler parameters must be concrete real scalars."
            ) from exc
        if not all(map(isfinite, (extent, h, nu, kappa, sigma))) or (
            mean is not None and not isfinite(mean)
        ):
            raise ValueError("Sampler parameters and fixed_mean must be finite.")
        if extent <= 0 or h <= 0 or nu < 0 or sigma < 0:
            raise ValueError(
                "domain_extent and step_size must be positive, and diffusivity and "
                "sigma must be non-negative."
            )
        if (mean is None and kappa <= 0) or (
            mean is not None
            and self.num_points > 1
            and kappa + nu * (2 * pi / extent) ** 2 <= 0
        ):
            raise ValueError(
                "damping must give a positive operator on every retained mode."
            )
        if not callable(drift):
            raise ValueError("drift must be a pointwise callable.")

        self._step_size, self._drift, self._fixed_mean = h, drift, mean
        derivative = spectral.build_derivative_operator(1, extent, self.num_points)
        rate = kappa - nu * spectral.build_laplace_operator(derivative)[0].real
        if mean is None:
            self._inverse = 1 / rate
        else:
            self._inverse = (1 / rate.at[0].set(1)).at[0].set(0)
        dx = extent / self.num_points
        self._initial_scale = sigma * jnp.sqrt(self._inverse / (2 * dx))
        self._kick_scale = sigma * jnp.sqrt(h * self._inverse / dx)

    def _multiply(self, scale, u):
        symbol = scale.astype(u.dtype)
        return ifft(
            symbol * fft(u, num_spatial_dims=1),
            num_spatial_dims=1,
            num_points=self.num_points,
        )

    def _project(self, u):
        if self._fixed_mean is None:
            return u
        return u - jnp.mean(u) + self._fixed_mean

    def _check_field(self, value, name):
        if value.shape != (self.num_points,) or value.dtype not in (
            jnp.float32,
            jnp.float64,
        ):
            raise ValueError(
                f"{name} must be a float32 or float64 array of shape (num_points,)."
            )

    def initial(self, key: Array) -> Array:
        """Draw a latent state from the Gaussian law with zero nonlinear drift."""
        normal = jax.random.normal(key, (self.num_points,), dtype=self._inverse.dtype)
        return self._project(self._multiply(self._initial_scale, normal))

    def step_with_normals(self, state: Array, normals: Array) -> tuple[Array, Array]:
        """Return one postprocessed sample and the next latent state.

        Both inputs are real grid arrays with shape `(num_points,)`. The
        supplied normals are independent standard normals before spectral
        colouring. A drift that changes the input shape or dtype raises
        ValueError.
        """
        state, normals = jnp.asarray(state), jnp.asarray(normals)
        self._check_field(state, "state")
        self._check_field(normals, "normals")
        state = self._project(state)
        kick = self._multiply(self._kick_scale, normals.astype(state.dtype))
        sample = self._project(state + kick / 2)
        drift = jnp.asarray(self._drift(sample))
        if drift.shape != state.shape:
            raise ValueError("drift shape must match the input shape.")
        if drift.dtype != state.dtype:
            raise ValueError("drift dtype must match the input dtype.")
        centre = 0 if self._fixed_mean is None else self._fixed_mean
        tendency = centre - sample + self._multiply(self._inverse, drift)
        next_state = state + self._step_size * tendency + kick
        return sample, self._project(next_state)

    def sample(
        self, state: Array, key: Array, num_steps: int, record_every: int = 1
    ) -> tuple[Array, Array]:
        """Return samples from steps divisible by record_every and the final state.

        Pass the final latent state and a fresh key to continue the chain.
        The two counts must be positive static integers under JIT.
        """
        count = _positive_count(num_steps, "num_steps")
        stride = _positive_count(record_every, "record_every")
        blocks, remainder = divmod(count, stride)
        state = jnp.asarray(state)
        self._check_field(state, "state")

        def advance(i, u):
            normal = jax.random.normal(
                jax.random.fold_in(key, i), u.shape, dtype=u.dtype
            )
            return self.step_with_normals(u, normal)

        def block(u, j):
            first = j * stride
            u = jax.lax.fori_loop(
                first, first + stride - 1, lambda i, x: advance(i, x)[1], u
            )
            record, u = advance(first + stride - 1, u)
            return u, record

        final, samples = jax.lax.scan(block, state, jnp.arange(blocks))
        final = jax.lax.fori_loop(
            count - remainder, count, lambda i, u: advance(i, u)[1], final
        )
        return samples, final
