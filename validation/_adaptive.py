"""Validation-only dyadic Allen–Cahn stepping with replayable noise."""

from functools import cache
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from exponax import fft, ifft, spectral

from exponax_spde import StochasticAllenCahn
from exponax_spde.noise import Matern

N = 16
LENGTH = 2 * np.pi
H_MAX = 1 / 8
J = 5
H_MIN = H_MAX / 2**J
DELTA = 1 / 4
OUTPUT_TICKS = 64
END = 4 * OUTPUT_TICKS
LEVELS = jnp.arange(J + 1)
WIDTHS = 2 ** (J - LEVELS)


class Replay(NamedTuple):
    state: jax.Array
    tick: jax.Array
    level: jax.Array
    steps: jax.Array
    backstops: jax.Array
    outputs: jax.Array
    output_times: jax.Array
    decision: jax.Array
    after_decision: jax.Array


def stepper(noise_type, stiff, dt, *, tamed=False, d=1, n=N):
    return StochasticAllenCahn(
        d,
        LENGTH,
        n,
        dt,
        diffusivity=0.1,
        lambda_=2 if stiff else 1,
        sigma=0.35,
        noise_type=noise_type,
        noise_spectrum=Matern(3),
        use_taming=tamed,
        use_milstein=False,
        dealiasing_fraction=0.5,
        order=1,
    )


def initial(stiff, d=1, n=N):
    line = (8 if stiff else 1.5) + 0.1 * jnp.cos(2 * jnp.pi / n * jnp.arange(n))
    if d == 1:
        return jnp.fft.rfft(line)[None, :]
    return fft(jnp.broadcast_to(line[:, None], (n, n))[None, ...], num_spatial_dims=d)


def controller(state, tick, previous, stiff, d=1, n=N):
    """Select the widest permissible step in integer ticks, without a key."""
    mask = spectral.low_pass_filter_mask(d, n, cutoff=n // 4 - 1)
    projected = ifft(mask * state, num_spatial_dims=d, num_points=n)
    cubic = -(2 if stiff else 1) * fft(projected**3, num_spatial_dims=d) * mask
    return select_level(state, cubic, tick, previous, n)


def select_level(state, cubic, tick, previous, n):
    # The common L^d/N^(2d) in the two squared L² norms cancels.
    weights = jnp.where((jnp.arange(n // 2 + 1) % (n // 2)) == 0, 1, 2)
    norm = jnp.sqrt(jnp.sum(weights * abs(state) ** 2))
    drift_norm = jnp.sqrt(jnp.sum(weights * abs(cubic) ** 2))
    limit = jnp.where(drift_norm == 0, H_MAX, DELTA * norm / drift_norm)
    backstop = limit < H_MIN
    remaining = OUTPUT_TICKS - tick % OUTPUT_TICKS
    allowed = (
        (limit >= WIDTHS * H_MIN)
        & (tick % WIDTHS == 0)
        & (remaining >= WIDTHS)
        & (previous - 1 <= LEVELS)
    )
    level = jnp.min(jnp.where(allowed, LEVELS, J))
    return level, backstop


def kick(sampler, key, alt, start, width, cutover):
    """Fold by reference-grid index, then apply the public coarsening."""
    indices = start + jnp.arange(width)

    def draw(i):
        source = jax.lax.cond(i >= cutover, lambda: alt, lambda: key)
        return sampler.sample_increment(jax.random.fold_in(source, i))

    if width == 1:
        return draw(start)
    return sampler.coarsen_increments(jax.vmap(draw)(indices))


def start_replay(state):
    return Replay(
        state,
        0,
        0,
        0,
        0,
        jnp.zeros((5, *state.shape), state.dtype).at[0].set(state),
        jnp.full((5,), -1).at[0].set(0),
        -1,
        jnp.zeros_like(state),
    )


def record(r, new, level, use_backstop, watch):
    tick = r.tick + WIDTHS[level]
    out_index = jnp.where(tick % OUTPUT_TICKS == 0, tick // OUTPUT_TICKS, 5)
    return Replay(
        new,
        tick,
        jnp.asarray(level),
        r.steps + 1,
        r.backstops + use_backstop,
        r.outputs.at[out_index].set(new, mode="drop"),
        r.output_times.at[out_index].set(tick, mode="drop"),
        jnp.where(r.tick == watch, level, r.decision),
        jnp.where(r.tick == watch, new, r.after_decision),
    )


@cache
def adaptive(noise_type, stiff, *, refinement=1, force=None, d=1, n=N):
    """Precompute the ladder and return a JIT-compatible one-path rollout."""
    sampler = stepper(noise_type, stiff, H_MIN / refinement, d=d, n=n)
    methods = tuple(
        stepper(noise_type, stiff, H_MAX / 2**j, d=d, n=n) for j in range(J + 1)
    )
    backstop = stepper(noise_type, stiff, H_MIN, tamed=True, d=d, n=n)

    def make_branch(level, method):
        width = 2 ** (J - level)

        def advance(args):
            state, tick, key, alt, cutover = args
            return method.step_with_increment(
                state,
                kick(
                    sampler,
                    key,
                    alt,
                    tick * refinement,
                    width * refinement,
                    cutover * refinement,
                ),
            )

        return advance

    branches = tuple(make_branch(j, method) for j, method in enumerate(methods)) + (
        make_branch(J, backstop),
    )
    state = initial(stiff, d, n)

    def run(key, alt, cutover, watch):
        start = start_replay(state)

        def advance(r):
            if force is None:
                level, use_backstop = controller(r.state, r.tick, r.level, stiff, d, n)
            else:
                level, use_backstop = force, False
            new = jax.lax.switch(
                jnp.where(use_backstop, J + 1, level),
                branches,
                (r.state, r.tick, key, alt, cutover),
            )
            return record(r, new, level, use_backstop, watch)

        return jax.lax.while_loop(
            lambda r: (r.tick < END) & jnp.all(jnp.isfinite(r.state)), advance, start
        )

    return run


@cache
def fixed(noise_type, stiff, width, refinement, *, tamed=False, d=1, n=N):
    """Independent fixed-grid reference, in integer reference-grid units."""
    sampler = stepper(noise_type, stiff, H_MIN / refinement, d=d, n=n)
    method = stepper(
        noise_type, stiff, H_MIN * width / refinement, tamed=tamed, d=d, n=n
    )
    state = initial(stiff, d, n)
    n = END * refinement // width
    every = OUTPUT_TICKS * refinement // width

    def run(key):
        def advance(i, carry):
            old, outputs, finite = carry
            new = method.step_with_increment(
                old, kick(sampler, key, key, i * width, width, END * refinement + 1)
            )
            out_index = jnp.where((i + 1) % every == 0, (i + 1) // every, 5)
            return (
                new,
                outputs.at[out_index].set(new, mode="drop"),
                finite & jnp.all(jnp.isfinite(new)),
            )

        return jax.lax.fori_loop(
            0,
            n,
            advance,
            (state, jnp.zeros((5, *state.shape), state.dtype).at[0].set(state), True),
        )

    return run
