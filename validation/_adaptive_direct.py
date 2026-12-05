"""Validation-only ETDRK1 with predictable, directly sampled dyadic steps."""

from functools import cache

import jax
import jax.numpy as jnp
from exponax import spectral

from exponax_spde._adaptive import (
    _apply_direct,
    _direct_loop,
    _update_terms,
)
from exponax_spde._adaptive import (
    _Coefficients as DirectCoefficients,
)
from exponax_spde.noise import Matern
from validation._adaptive import (
    END,
    H_MAX,
    LENGTH,
    LEVELS,
    OUTPUT_TICKS,
    WIDTHS,
    J,
    N,
    initial,
    record,
    start_replay,
)
from validation._adaptive_gather import coefficients, drift_and_choice

SIGMA = 0.35


def phi1(z):
    """Stable expm1(z)/z with the exact zero limit."""
    safe = jnp.where(z == 0, 1, z)
    return jnp.where(z == 0, 1, jnp.expm1(safe) / safe)


def coefficient_map(noise, stiff, d, n, *, computed, linear=False, mean_only=False):
    k2 = -jnp.sum(spectral.build_derivative_operator(d, LENGTH, n) ** 2, axis=0).real
    symbol = -0.1 * k2[None, ...] + (0 if linear else 2 if stiff else 1)
    q = (k2 == 0).astype(k2.dtype) if mean_only else Matern(3)(k2)
    dx_volume = (LENGTH / n) ** d

    def amplitude(h):
        if noise == "additive":
            return SIGMA * jnp.sqrt(q * (h * phi1(2 * h * symbol)) / dx_volume)
        return jnp.sqrt(q[None, ...] * h / dx_volume)

    if computed:

        def at(level):
            h = H_MAX / (2.0**level)
            return DirectCoefficients(
                jnp.exp(h * symbol), h * phi1(h * symbol), h, amplitude(h)
            )

        return at

    h = H_MAX / 2.0 ** jnp.arange(J + 1)
    if linear:
        prop = jax.vmap(lambda dt: jnp.exp(dt * symbol))(h)
        cubic = jnp.zeros_like(prop)  # No reaction or cubic in the linear control.
    else:
        prop, cubic, h = coefficients(stiff, d, n)
    stack = DirectCoefficients(prop, cubic, h, jax.vmap(amplitude)(h))
    return lambda level: jax.tree.map(lambda x: x[level], stack)


def update_terms(state, increment, coeff, backstop, p, f, d, n, noise, *, linear=False):
    mask = spectral.low_pass_filter_mask(d, n, cutoff=n // 4 - 1)
    return _update_terms(
        state,
        increment,
        coeff,
        backstop,
        p,
        f,
        d,
        n,
        noise,
        sigma=SIGMA,
        mask=mask,
        linear=linear,
    )


def apply_direct(
    state,
    increment,
    coeff,
    backstop,
    p,
    f,
    d,
    n,
    noise,
    *,
    linear=False,
    geometric=False,
):
    mask = spectral.low_pass_filter_mask(d, n, cutoff=n // 4 - 1)
    return _apply_direct(
        state,
        increment,
        coeff,
        backstop,
        p,
        f,
        d,
        n,
        noise,
        sigma=SIGMA,
        length=LENGTH,
        mask=mask,
        linear=linear,
        geometric=geometric,
    )


def scrambled_level(state, tick, n):
    """Propose from a current Fourier mode and take an aligned no-wider step."""
    coefficient = jnp.abs(state[0, 1]) / n
    digit = jnp.floor(2**24 * coefficient).astype(jnp.int32) % 10
    proposal = jnp.maximum(0, digit - 4)
    remaining = OUTPUT_TICKS - tick % OUTPUT_TICKS
    allowed = (proposal <= LEVELS) & (tick % WIDTHS == 0) & (remaining >= WIDTHS)
    return jnp.min(jnp.where(allowed, LEVELS, J))


@cache
def direct(
    noise,
    stiff,
    *,
    computed,
    d=1,
    n=N,
    linear=False,
    mean_only=False,
    geometric=False,
    scrambled=False,
):
    """Build a one-path rollout with one draw per accepted step, no noise bank."""
    if scrambled and not (linear and d == 1):
        raise ValueError("The scrambled controller is a 1-D linear law control.")
    if geometric and not (linear and mean_only and noise == "multiplicative"):
        raise ValueError(
            "The geometric control requires mean-only multiplicative heat."
        )
    at = coefficient_map(
        noise, stiff, d, n, computed=computed, linear=linear, mean_only=mean_only
    )
    state = initial(stiff, d, n)

    def choose(r):
        if scrambled:
            return scrambled_level(r.state, r.tick, n), False, None, None
        return drift_and_choice(r.state, r.tick, r.level, d, n, stiff)

    def apply(state, kick, coeff, backstop, p, f):
        return apply_direct(
            state,
            kick,
            coeff,
            backstop,
            p,
            f,
            d,
            n,
            noise,
            linear=linear,
            geometric=geometric,
        )

    def save(r, new, level, backstop):
        return record(r, new, level, backstop, 0), True

    def run(key):
        return _direct_loop(
            start_replay(state),
            jnp.zeros(J + 1, dtype=int),
            key,
            END,
            choose,
            at,
            apply,
            save,
            d,
            n,
        )

    return run
