"""Private direct-draw kernel and the experimental Allen–Cahn rollout."""

from math import isfinite
from operator import index
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from exponax import etdrk, fft, ifft, spectral

from .noise import Matern
from .stepper import StochasticAllenCahn, phi1


class AdaptiveRolloutResult(NamedTuple):
    """Output states, accepted steps per level, backstops and failure status.

    Unreached states contain NaNs. The reported time is the last finite time,
    or zero if the initial state or first step is non-finite.
    """

    states: jax.Array
    steps_per_level: jax.Array
    backstops: jax.Array
    failed: jax.Array
    t_reached: jax.Array


class _Coefficients(NamedTuple):
    propagate: jax.Array
    cubic: jax.Array
    dt: jax.Array
    amplitude: jax.Array


class _State(NamedTuple):
    state: jax.Array
    tick: jax.Array
    level: jax.Array
    steps: jax.Array
    backstops: jax.Array
    index: jax.Array
    outputs: jax.Array
    width_trace: jax.Array


def _etdrk1_drift_coefficients(symbol, dt):
    # Probe the public ETD map rather than reading a contour coefficient.
    zero = jnp.zeros_like(symbol)
    one = jnp.ones_like(symbol)
    etd = etdrk.ETDRK1(dt, symbol, lambda _: one)
    return jnp.exp(dt * symbol), etd.step_fourier(zero).real


def _draw_increment(key, amplitude, d, n):
    white = jax.random.normal(key, (1,) + (n,) * d, dtype=amplitude.dtype)
    return amplitude * fft(white, num_spatial_dims=d)


def _cubic_drift(state, mask, reaction, d, n):
    u = ifft(state * mask, num_spatial_dims=d, num_points=n)
    physical_cubic = -reaction * u**3
    return physical_cubic, fft(physical_cubic, num_spatial_dims=d) * mask


def _select_level(state, cubic, tick, previous, remaining, widths, h_min, delta, n):
    weights = jnp.full(n // 2 + 1, 2).at[0].set(1)
    if n % 2 == 0:
        weights = weights.at[-1].set(1)
    # The common L^d/N^(2d) in the two squared L² norms cancels.
    norm = jnp.sqrt(jnp.sum(weights * abs(state) ** 2))
    drift_norm = jnp.sqrt(jnp.sum(weights * abs(cubic) ** 2))
    limit = jnp.where(drift_norm == 0, widths[0] * h_min, delta * norm / drift_norm)
    levels = jnp.arange(widths.size)
    allowed = (
        (limit >= widths * h_min)
        & (tick % widths == 0)
        & (remaining >= widths)
        & (previous - 1 <= levels)
    )
    return jnp.min(jnp.where(allowed, levels, widths.size - 1)), limit < h_min


def _update_terms(
    state,
    increment,
    coeff,
    backstop,
    physical_cubic,
    cubic,
    d,
    n,
    noise,
    *,
    sigma,
    mask,
    linear=False,
):
    propagated = coeff.propagate * state
    reaction = jnp.zeros_like(state)
    if not linear:
        tamed = (
            fft(
                physical_cubic / (1 + coeff.dt * abs(physical_cubic)),
                num_spatial_dims=d,
            )
            * mask
        )
        reaction = coeff.cubic * jnp.where(backstop, tamed, cubic)
    if noise == "additive":
        return propagated, reaction, increment
    u = ifft(state, num_spatial_dims=d, num_points=n)
    dw = ifft(increment, num_spatial_dims=d, num_points=n)
    kick = coeff.propagate.real * fft(sigma * u * dw, num_spatial_dims=d)
    return propagated, reaction, kick


def _apply_direct(
    state,
    increment,
    coeff,
    backstop,
    physical_cubic,
    cubic,
    d,
    n,
    noise,
    *,
    sigma,
    length,
    mask,
    linear=False,
    geometric=False,
):
    if geometric:
        # Exact constant-noise control, not the public multiplicative EM scheme.
        mean_dw = increment[(0,) * increment.ndim].real / n**d
        return (
            coeff.propagate
            * state
            * jnp.exp(sigma * mean_dw - sigma**2 * coeff.dt / (2 * length**d))
        )
    propagated, reaction, kick = _update_terms(
        state,
        increment,
        coeff,
        backstop,
        physical_cubic,
        cubic,
        d,
        n,
        noise,
        sigma=sigma,
        mask=mask,
        linear=linear,
    )
    return (propagated if linear else propagated + reaction) + kick


def _direct_loop(start, counts, key, end, choose, at, apply, record, d, n):
    """Select, draw and advance once per iteration, including under vmap."""

    def advance(carry):
        r, counts = carry
        level, backstop, p, f = choose(r)
        coeff = at(level)
        increment = _draw_increment(
            jax.random.fold_in(key, r.steps), coeff.amplitude, d, n
        )
        new = apply(r.state, increment, coeff, backstop, p, f)
        r, accepted = record(r, new, level, backstop)
        return r, counts.at[level].add(accepted)

    return jax.lax.while_loop(
        lambda c: (c[0].tick < end) & jnp.all(jnp.isfinite(c[0].state)),
        advance,
        (start, counts),
    )


def _validate_stepper(stepper):
    if type(stepper) is not StochasticAllenCahn:
        raise ValueError(
            "adaptive_rollout requires periodic scalar StochasticAllenCahn [not yet "
            "validated] Direct dyadic draws and the backstop were validated only for "
            "the scalar Allen–Cahn model. See "
            "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
        )
    for option, valid in (
        ("scheme (ETDRK required)", stepper.scheme == "etdrk"),
        ("order (ETDRK1 required)", stepper._adaptive_order == 1),
        ("num_spatial_dims (1 or 2 required)", stepper.num_spatial_dims in (1, 2)),
        (
            "dealiasing_fraction (half rule required)",
            stepper._dealiasing_fraction_stoch == 0.5,
        ),
        (
            "noise_spectrum (Matérn required)",
            isinstance(stepper.noise_spectrum, Matern),
        ),
        ("noise_symmetry (None required)", stepper.noise_symmetry is None),
        ("use_milstein (False required)", not stepper.use_milstein),
        ("use_taming (False required)", not stepper.use_taming),
        (
            "noise_type (additive or multiplicative EM required)",
            stepper.noise_type in ("additive", "multiplicative"),
        ),
    ):
        if not valid:
            raise ValueError(
                f"Unsupported adaptive_rollout {option}"
                " [not yet validated] The controller, direct draws and backstop were "
                "validated only for this ETDRK1 combination. See "
                "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
            )


def _output_ticks(t_out, h_max, levels):
    if not isfinite(h_max) or h_max <= 0:
        raise ValueError("h_max must be finite and positive")
    try:
        levels = index(levels)
    except TypeError as exc:
        raise ValueError("levels must be a positive integer") from exc
    if not 1 <= levels <= 31:
        raise ValueError(
            "levels must be a positive integer within the tick range [structural] "
            "Step sizes are represented on a 32-bit integer tick grid. See "
            "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
        )
    try:
        times = np.asarray(t_out, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "t_out must be a static sequence of output times [structural] The "
            "output-time schedule is converted to static ticks before the compiled "
            "loop. See "
            "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
        ) from exc
    if times.ndim != 1 or times.size == 0 or not np.isfinite(times).all():
        raise ValueError("t_out must be a non-empty, finite 1-D sequence")
    coarse = times / h_max
    rounded = np.rint(coarse)
    if (
        rounded[0] < 1
        or not np.all(np.diff(rounded) > 0)
        or not np.allclose(coarse, rounded, atol=0, rtol=8 * np.finfo(float).eps)
    ):
        raise ValueError(
            "t_out must contain increasing positive multiples of h_max [structural] "
            "The solver must reach every requested output time using an integer tick "
            "schedule. See "
            "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
        )
    scale = 2 ** (levels - 1)
    if rounded[-1] * scale > np.iinfo(np.int32).max or h_max / scale == 0:
        raise ValueError(
            "t_out and levels exceed the dyadic tick range [structural] The finest "
            "width must remain nonzero and the final tick must fit in int32. See "
            "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
        )
    return jnp.asarray(rounded * scale, dtype=jnp.int32), levels


def adaptive_rollout(
    stepper,
    u0,
    t_out,
    key,
    *,
    delta,
    h_max,
    levels,
) -> AdaptiveRolloutResult:
    """Simulate one path with experimental state-based dyadic steps.

    Select a width before drawing its noise, limit growth to one level per
    step and use tamed ETDRK1 when the proposed bound is below the minimum.
    Delta selects the width. It is not a local-error tolerance and no step
    is retried or rejected for error control (see #90). The controller is
    inspired by [Campbell and Lord](https://arxiv.org/abs/1812.09036) and
    [Kelly and Lord](https://doi.org/10.1093/imanum/drx036).

    Close over the stepper and schedule when using jax.jit, and pass the
    initial field and key as array arguments. Use jax.vmap over fields and
    keys for ensembles. The model's fixed dt is not used as a schedule.

    Args:
        stepper (StochasticAllenCahn): Untamed periodic scalar ETDRK1 in one
            or two dimensions, half-rule mask and unreflected Matérn noise.
            Only additive and multiplicative Euler–Maruyama are supported.
        u0 (jax.Array): Real initial field with its leading singleton channel.
        t_out (Sequence[float]): Static increasing positive multiples of h_max.
        key (jax.Array): JAX random key.
        delta (float): Positive drift-based width selection parameter.
        h_max (float): Largest dyadic width, static under JIT.
        levels (int): Number of widths, including h_max, static under JIT.

    Returns:
        Physical output states and per-path counters. A failing update leaves
        the time at the last finite state and unreached outputs are NaN.

    Raises:
        ValueError: For an unsupported stepper or invalid inputs.

    Restrictions
    The controller, direct draws and backstop were validated only for the stated scalar
    Allen–Cahn configuration. Output times must be static and aligned, and the dyadic
    ticks must fit the representable range.
    """
    result, _ = _adaptive_rollout(stepper, u0, t_out, key, delta, h_max, levels)
    return result


def _adaptive_rollout(stepper, u0, t_out, key, delta, h_max, levels, *, trace=False):
    _validate_stepper(stepper)
    if not isfinite(delta) or delta <= 0:
        raise ValueError("delta must be finite and positive")
    times, levels = _output_ticks(t_out, h_max, levels)
    widths = 2 ** jnp.arange(levels - 1, -1, -1, dtype=jnp.int32)
    h_min = h_max / 2 ** (levels - 1)
    d, n, length = stepper.num_spatial_dims, stepper.num_points, stepper.domain_extent
    symbol = stepper._linear_symbol
    u0 = jnp.asarray(u0)
    if u0.shape != (1,) + (n,) * d or jnp.iscomplexobj(u0):
        raise ValueError(f"u0 must be a real field of shape {(1,) + (n,) * d}")
    state = fft(u0.astype(symbol.dtype), num_spatial_dims=d)
    derivative = spectral.build_derivative_operator(d, length, n)
    q = stepper._noise_weights(derivative, n)
    dx_d = (length / n) ** d
    mask = spectral.low_pass_filter_mask(d, n, cutoff=0.5 * (n // 2) - 1)
    noise = stepper.noise_type

    def coefficients(h):
        prop, cubic = _etdrk1_drift_coefficients(symbol, h)
        if noise == "additive":
            amp = stepper._additive_amplitude(
                q, dx_d, h * phi1(2 * h * symbol), derivative, n
            )
        else:
            amp = jnp.sqrt(q * h / dx_d)
        return _Coefficients(prop, cubic, jnp.asarray(h), amp)

    stack = jax.tree.map(
        lambda *rows: jnp.stack(rows),
        *(coefficients(h_max / 2**j) for j in range(levels)),
    )

    def at(level):
        return jax.tree.map(lambda a: a[level], stack)

    def choose(r):
        p, f = _cubic_drift(r.state, mask, stepper.lambda_, d, n)
        level, backstop = _select_level(
            r.state,
            f,
            r.tick,
            r.level,
            times[r.index] - r.tick,
            widths,
            h_min,
            delta,
            n,
        )
        return level, backstop, p, f

    def apply(state, kick, coeff, backstop, p, f):
        return _apply_direct(
            state,
            kick,
            coeff,
            backstop,
            p,
            f,
            d,
            n,
            noise,
            sigma=stepper.sigma,
            length=length,
            mask=mask,
        )

    def record(r, state, level, backstop):
        finite = jnp.all(jnp.isfinite(state))
        tick = r.tick + jnp.where(finite, widths[level], 0)
        hit = finite & (tick == times[r.index])
        outputs = r.outputs.at[jnp.where(hit, r.index, times.size)].set(
            state, mode="drop"
        )
        width_trace = r.width_trace
        if trace:
            width_trace = width_trace.at[r.steps].set(
                jnp.where(finite, widths[level], 0)
            )
        return _State(
            state,
            tick,
            level,
            r.steps + finite,
            r.backstops + (finite & backstop),
            r.index + hit,
            outputs,
            width_trace,
        ), finite

    # Only the parity tests need the sequence, not production paths.
    trace_size = round(float(t_out[-1]) / h_min) if trace else 0
    start = _State(
        state,
        jnp.int32(0),
        0,
        0,
        0,
        0,
        jnp.full((times.size, *state.shape), jnp.nan, dtype=state.dtype),
        jnp.zeros(trace_size, dtype=widths.dtype),
    )
    final, counts = _direct_loop(
        start,
        jnp.zeros(levels, dtype=int),
        key,
        times[-1],
        choose,
        at,
        apply,
        record,
        d,
        n,
    )
    states = jax.vmap(lambda u: ifft(u, num_spatial_dims=d, num_points=n))(
        final.outputs
    )
    return AdaptiveRolloutResult(
        states, counts, final.backstops, final.tick != times[-1], final.tick * h_min
    ), final.width_trace
