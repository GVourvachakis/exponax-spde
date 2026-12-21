"""Finite-grid Ornstein–Uhlenbeck illumination for the Oregonator."""

from collections.abc import Callable, Sequence
from operator import index

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, PRNGKeyArray

from .stepper._oregonator import StochasticOregonator

_LIGHT_BLOCK_STEPS = 32


class OregonatorLightProcess(eqx.Module):
    """Sample stationary log-normal light on a one-dimensional periodic grid.

    Each entry in mode_variances is the point variance contributed by that
    mode. The zero mode has one Gaussian coordinate and each positive mode
    has a cosine–sine pair. All coordinates have the same correlation time.
    """

    correlation_time: float = eqx.field(static=True)
    mode_variances: tuple[float, ...] = eqx.field(static=True)

    def __init__(
        self, *, correlation_time: float, mode_variances: Sequence[float]
    ) -> None:
        tau = np.asarray(correlation_time)
        if tau.ndim or tau.dtype.kind not in "iuf" or not np.isfinite(tau) or tau <= 0:
            raise ValueError("correlation_time must be finite and positive.")
        variances = np.asarray(mode_variances)
        if (
            variances.ndim != 1
            or variances.size == 0
            or variances.dtype.kind not in "iuf"
            or not np.isfinite(variances).all()
            or np.any(variances < 0)
        ):
            raise ValueError(
                "mode_variances must be a non-empty non-negative finite sequence."
            )
        self.correlation_time = float(tau)
        self.mode_variances = tuple(map(float, variances))

    @property
    def _state_shape(self):
        return (2 * len(self.mode_variances) - 1,)

    def _check_grid(self, n):
        if 2 * (len(self.mode_variances) - 1) >= n:
            raise ValueError("The highest light mode K must satisfy K < N/2.")

    def _check_state(self, z):
        if z.shape != self._state_shape or z.dtype.kind != "f":
            raise ValueError(
                f"Expected floating-point OU state of shape {self._state_shape}."
            )

    def stationary_state(self, *, key: PRNGKeyArray) -> Array:
        """Draw independent unit normal coordinates."""
        return jax.random.normal(key, self._state_shape)

    def advance(self, z: Array, dt: float, *, key: PRNGKeyArray) -> Array:
        """Apply the exact Ornstein–Uhlenbeck transition over dt."""
        self._check_state(z)
        decay = -jnp.asarray(dt, dtype=z.dtype) / self.correlation_time
        innovation = jax.random.normal(key, z.shape, dtype=z.dtype)
        return jnp.exp(decay) * z + jnp.sqrt(-jnp.expm1(2 * decay)) * innovation

    def field(self, z: Array, *, mean: float, num_points: int) -> Array:
        """Reconstruct the physical light from the coordinates.

        The highest light mode must be strictly below half the grid size.
        """
        num_points = index(num_points)
        self._check_grid(num_points)
        self._check_state(z)
        total_variance = sum(self.mode_variances)
        if total_variance == 0:
            return jnp.full((num_points,), mean, dtype=z.dtype)
        weights = np.sqrt(self.mode_variances)
        theta = 2 * np.pi * np.arange(num_points) / num_points
        angles = np.arange(1, len(weights))[:, None] * theta[None, :]
        waves = np.stack((np.cos(angles), np.sin(angles)), axis=1)
        oscillatory = (weights[1:, None, None] * waves).reshape(-1, num_points)
        basis = np.concatenate((np.full((1, num_points), weights[0]), oscillatory))
        gaussian = jnp.sum(z[:, None] * jnp.asarray(basis, dtype=z.dtype), axis=0)
        intensity = mean * jnp.exp(gaussian - total_variance / 2)
        return jnp.where(mean == 0, jnp.zeros_like(intensity), intensity)


def oregonator_light_rollout(
    stepper: StochasticOregonator,
    light_process: OregonatorLightProcess,
    num_steps: int,
    *,
    include_init: bool = True,
    stride: int = 1,
) -> Callable[[Array, Array | None, PRNGKeyArray], tuple[Array, Array]]:
    """Return a coupled rollout for one-dimensional log-normal light.

    The callable takes (u_init, z_init, key). Pass None for z_init to draw
    stationary light. Both returned histories have the same saved times.
    Physical light fields are staged in blocks of at most 32 time steps.
    """
    stepper._require_1d_light()
    light_process._check_grid(stepper.num_points)
    constant_light = stepper.phi == 0 or not any(light_process.mode_variances)
    if not constant_light:
        stepper._require_etdrk2_light()
    num_steps, stride = index(num_steps), index(stride)
    if num_steps < 0 or stride < 1 or num_steps % stride:
        raise ValueError(
            "num_steps must be a non-negative multiple of positive stride."
        )

    def rollout(u_init, z_init, key):
        if z_init is None:
            z_init = light_process.stationary_state(key=jax.random.fold_in(key, 0))
        light_process._check_state(z_init)
        ou_key = jax.random.fold_in(key, 1)
        chemistry_key = jax.random.fold_in(key, 2)

        def advance_light(z, n):
            next_z = light_process.advance(
                z, stepper.dt, key=jax.random.fold_in(ou_key, n)
            )
            return next_z, (z, next_z)

        def prepare(z, start):
            _, (left, states) = jax.lax.scan(
                advance_light, z, start + jnp.arange(_LIGHT_BLOCK_STEPS)
            )
            fields = jax.lax.map(
                lambda state: light_process.field(
                    state, mean=stepper.phi, num_points=stepper.num_points
                ),
                left,
            )
            return states, fields

        def advance(carry, n):
            u, z, states, fields = carry
            subkey = jax.random.fold_in(chemistry_key, n)
            if constant_light:
                u = stepper.step(u, key=subkey)
                z, _ = advance_light(z, n)
            else:
                offset = n % _LIGHT_BLOCK_STEPS
                states, fields = jax.lax.cond(
                    offset == 0, lambda: prepare(z, n), lambda: (states, fields)
                )
                u = stepper.step_with_light(u, fields[offset], key=subkey)
                z = states[offset]
            return (u, z, states, fields), (u, z)

        buffers = (None, None)
        if not constant_light:
            buffers = (
                jnp.zeros((_LIGHT_BLOCK_STEPS, *z_init.shape), dtype=z_init.dtype),
                jnp.zeros((_LIGHT_BLOCK_STEPS, stepper.num_points), dtype=z_init.dtype),
            )
        initial = (u_init, z_init, *buffers)

        def save(carry, start):
            def advance_one(n, carry):
                return advance(carry, n)[0]

            carry = jax.lax.fori_loop(start, start + stride, advance_one, carry)
            return carry, carry[:2]

        scan_step = advance if stride == 1 else save
        if include_init:
            # Write the initial state directly into the history to avoid
            # allocating a second dense history for a leading concatenation.
            def save_with_initial(carry, n):
                return jax.lax.cond(
                    n < 0, lambda: (carry, carry[:2]), lambda: scan_step(carry, n)
                )

            return jax.lax.scan(
                save_with_initial, initial, stride * jnp.arange(-1, num_steps // stride)
            )[1]
        return jax.lax.scan(
            scan_step, initial, stride * jnp.arange(num_steps // stride)
        )[1]

    return rollout
