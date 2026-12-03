"""Validation-only dyadic Allen–Cahn stepping with replayable noise."""

from functools import cache
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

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


def stepper(noise_type, stiff, dt, *, tamed=False):
    return StochasticAllenCahn(
        1,
        LENGTH,
        N,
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


def initial(stiff):
    return jnp.fft.rfft(
        (8 if stiff else 1.5) + 0.1 * jnp.cos(2 * jnp.pi / N * jnp.arange(N))
    )[None, :]


def controller(state, tick, previous, stiff):
    """Select the widest permissible step in integer ticks, without a key."""
    mask = jnp.arange(N // 2 + 1) < N / 4
    projected = jnp.fft.irfft(mask * state, n=N)
    cubic = -(2 if stiff else 1) * jnp.fft.rfft(projected**3) * mask
    # The common L/N² in the two squared L² norms cancels.
    weights = jnp.where((jnp.arange(N // 2 + 1) % (N // 2)) == 0, 1, 2)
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


@cache
def adaptive(noise_type, stiff, *, refinement=1, force=None):
    """Precompute the ladder and return a JIT-compatible one-path rollout."""
    sampler = stepper(noise_type, stiff, H_MIN / refinement)
    methods = tuple(stepper(noise_type, stiff, H_MAX / 2**j) for j in range(J + 1))
    backstop = stepper(noise_type, stiff, H_MIN, tamed=True)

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
    state = initial(stiff)

    def run(key, alt, cutover, watch):
        start = Replay(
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

        def advance(r):
            if force is None:
                level, use_backstop = controller(r.state, r.tick, r.level, stiff)
            else:
                level, use_backstop = force, False
            new = jax.lax.switch(
                jnp.where(use_backstop, J + 1, level),
                branches,
                (r.state, r.tick, key, alt, cutover),
            )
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

        return jax.lax.while_loop(
            lambda r: (r.tick < END) & jnp.all(jnp.isfinite(r.state)), advance, start
        )

    return run


@cache
def fixed(noise_type, stiff, width, refinement, *, tamed=False):
    """Independent fixed-grid reference, in integer reference-grid units."""
    sampler = stepper(noise_type, stiff, H_MIN / refinement)
    method = stepper(noise_type, stiff, H_MIN * width / refinement, tamed=tamed)
    state = initial(stiff)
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
