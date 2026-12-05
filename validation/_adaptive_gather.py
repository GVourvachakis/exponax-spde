"""Dyadic gather replay using only public spectral and increment operations."""

from functools import cache
from typing import NamedTuple

import jax
import jax.numpy as jnp
from exponax import fft, ifft, spectral

from exponax_spde._adaptive import _cubic_drift, _etdrk1_drift_coefficients
from validation._adaptive import (
    END,
    H_MAX,
    H_MIN,
    LENGTH,
    WIDTHS,
    J,
    N,
    initial,
    record,
    select_level,
    start_replay,
    stepper,
)


class Coefficients(NamedTuple):
    propagate: jax.Array
    cubic: jax.Array
    dt: jax.Array


def coefficients(stiff, d, n):
    derivative = spectral.build_derivative_operator(d, LENGTH, n)
    symbol = 0.1 * jnp.sum(derivative**2, axis=0, keepdims=True) + (2 if stiff else 1)
    per_level = []
    for level in range(J + 1):
        dt = H_MAX / 2**level
        per_level.append(Coefficients(*_etdrk1_drift_coefficients(symbol, dt), dt))
    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *per_level)


def drift_and_choice(state, tick, prior, d, n, stiff):
    mask = spectral.low_pass_filter_mask(d, n, cutoff=n // 4 - 1)
    physical_cubic, cubic = _cubic_drift(state, mask, 2 if stiff else 1, d, n)
    level, backstop = select_level(state, cubic, tick, prior, n)
    return level, backstop, physical_cubic, cubic


def apply(state, increment, level, backstop, physical_cubic, cubic, table, noise, d, n):
    prop, coefficient, dt = jax.tree.map(lambda a: a[level], table)
    mask = spectral.low_pass_filter_mask(d, n, cutoff=n // 4 - 1)
    # Under vmap both transform options may run, but the cube is shared.
    tamed = (
        fft(physical_cubic / (1 + dt * abs(physical_cubic)), num_spatial_dims=d) * mask
    )
    rhs = jnp.where(backstop, tamed, cubic)
    drift = prop * state + coefficient * rhs
    if noise == "additive":
        return drift + increment
    u = ifft(state, num_spatial_dims=d, num_points=n)
    dw = ifft(increment, num_spatial_dims=d, num_points=n)
    return drift + prop.real * fft(0.35 * u * dw, num_spatial_dims=d)


@cache
def gathered(noise, stiff, *, refinement=1, d=1, n=N):
    """Return one-path rollout with one coarsened kick bank per coarse slab."""
    table = coefficients(stiff, d, n)
    sampler = stepper(noise, stiff, H_MIN / refinement, d=d, n=n)
    width = 2**J
    slabs = END // width

    def run(key, alt, cutover, watch):
        def slab(i, carry):
            r, iterations = carry
            start = i * width

            def draw(j):
                source = jax.lax.cond(
                    j >= cutover * refinement, lambda: alt, lambda: key
                )
                return sampler.sample_increment(jax.random.fold_in(source, j))

            fine = jax.vmap(draw)(start * refinement + jnp.arange(width * refinement))
            banks = []
            for level in range(J + 1):
                count = 2**level
                group = fine.reshape(
                    count, width * refinement // count, *fine.shape[1:]
                )
                banks.append(
                    group[:, 0]
                    if group.shape[1] == 1
                    else jax.vmap(sampler.coarsen_increments)(group)
                )
            bank = jnp.concatenate(banks)

            def advance(r):
                level, backstop, p, f = drift_and_choice(
                    r.state, r.tick, r.level, d, n, stiff
                )
                index = 2**level - 1 + (r.tick - start) // WIDTHS[level]
                new = apply(
                    r.state, bank[index], level, backstop, p, f, table, noise, d, n
                )
                return record(r, new, level, backstop, watch)

            final = jax.lax.while_loop(
                lambda r: (r.tick < start + width) & jnp.all(jnp.isfinite(r.state)),
                advance,
                r,
            )
            return final, iterations.at[i].set(final.steps - r.steps)

        return jax.lax.fori_loop(
            0,
            slabs,
            slab,
            (start_replay(initial(stiff, d, n)), jnp.zeros(slabs, dtype=int)),
        )

    return run
