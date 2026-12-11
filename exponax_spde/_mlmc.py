"""Experimental fixed-grid multilevel Monte Carlo on the increment API."""

from functools import cache, lru_cache
from math import isclose, isfinite
from operator import index
from time import perf_counter
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from exponax import fft, ifft


class MLMCResult(NamedTuple):
    """Estimate, uncertainty and allocation, with tuples ordered by level."""

    estimate: float
    standard_error: float
    bias_estimate: float
    coarsest_level: int
    finest_level: int
    counts: tuple[int, ...]
    level_means: tuple[float, ...]
    level_variances: tuple[float, ...]
    level_costs: tuple[float, ...]


def _stage_keys(key):
    return tuple(jax.random.fold_in(key, i) for i in range(3))


def _level_key(key, level, purpose=0):
    return jax.random.fold_in(jax.random.fold_in(key, level), purpose)


def _path_kernel(make_stepper, sample_initial, payoff, dt, steps, paired):
    fine = make_stepper(dt)
    to_coeff = getattr(fine, "to_coefficients", None)
    if to_coeff is None:
        d, n = fine.num_spatial_dims, fine.num_points

        def to_coeff(u):
            return fft(u, num_spatial_dims=d)

        def to_physical(u):
            return ifft(u, num_spatial_dims=d, num_points=n)
    else:
        to_physical = fine.to_physical

    if paired:
        coarse = make_stepper(2 * dt)

        def solve(u, key):
            def advance(i, fields):
                zf, zc = fields
                keys = jax.random.split(jax.random.fold_in(key, i))
                kicks = jax.vmap(fine.sample_increment)(keys)
                first = jax.tree.map(lambda x: x[0], kicks)
                second = jax.tree.map(lambda x: x[1], kicks)
                zf = fine.step_with_increment(zf, first)
                zf = fine.step_with_increment(zf, second)
                zc = coarse.step_with_increment(zc, fine.coarsen_increments(kicks))
                return zf, zc

            zf, zc = jax.lax.fori_loop(0, steps // 2, advance, (u, u))
            return payoff(to_physical(zf)) - payoff(to_physical(zc))
    else:

        def solve(u, key):
            def advance(i, state):
                kick = fine.sample_increment(jax.random.fold_in(key, i))
                return fine.step_with_increment(state, kick)

            return payoff(to_physical(jax.lax.fori_loop(0, steps, advance, u)))

    def path(key, i):
        path_key = jax.random.fold_in(key, i)
        u0 = sample_initial(jax.random.fold_in(path_key, 0))
        return solve(to_coeff(u0), jax.random.fold_in(path_key, 1))

    return jax.jit(jax.vmap(path, in_axes=(None, 0)))


_cached_kernel = lru_cache(maxsize=64)(_path_kernel)


def _kernel(*args):
    try:
        hash(args)
    except TypeError:
        return _path_kernel(*args)
    return _cached_kernel(*args)


def _moments(kernel, key, paths, batch):
    count, mean, m2 = 0, 0.0, 0.0
    for start in range(0, paths, batch):
        take = min(batch, paths - start)
        ids = jnp.arange(start, start + take, dtype=jnp.uint32)
        values = np.asarray(kernel(key, ids))
        if (
            values.shape != (take,)
            or np.iscomplexobj(values)
            or not np.isfinite(values).all()
        ):
            raise ValueError("payoff must return a finite real scalar per path")
        values = values.astype(np.float64, copy=False)
        centre = values.mean()
        delta = centre - mean
        m2 += np.sum((values - centre) ** 2) + delta**2 * count * take / (count + take)
        count += take
        mean += delta * take / count
    return float(mean), float(m2 / (count - 1))


def _count_cost(steps, paired):
    return steps + (steps // 2 if paired else 0)


def _measure_cost(kernel, key, batch):
    ids = jnp.arange(batch, dtype=jnp.uint32)
    jax.block_until_ready(kernel(key, ids))
    times = []
    for _ in range(7):
        start = perf_counter()
        jax.block_until_ready(kernel(key, ids))
        times.append((perf_counter() - start) / batch)
    return float(np.median(times))


def _allocation(variance, cost, budget, batch, max_paths):
    counts = (
        np.ceil(
            np.sqrt(variance / cost) * np.sqrt(variance * cost).sum() / (budget * batch)
        )
        * batch
    )
    counts = np.maximum(counts, ((2 + batch - 1) // batch) * batch)
    if not np.all(np.isfinite(counts) & (counts <= max_paths)):
        raise ValueError(
            "MLMC allocation exceeds max_paths [structural] The requested tolerance "
            "exceeds the configured sampling budget. See "
            "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
        )
    return tuple(map(int, counts))


def _coarsest_level(single_terms, correction_terms):
    return min(
        range(len(single_terms)),
        key=lambda first: single_terms[first] + sum(correction_terms[first + 1 :]),
    )


def _integer(name, value, minimum):
    try:
        value = index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}") from exc
    if value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def mlmc(
    make_stepper,
    sample_initial,
    payoff,
    *,
    t_final,
    h0,
    target_rmse,
    key,
    coarsest_level=None,
    finest_level=None,
    pilot_paths=8192,
    batch=128,
    max_paths=2**20,
    measured_costs=False,
) -> MLMCResult:
    """Estimate a scalar terminal payoff on coupled dyadic resolutions.

    This experimental host-side driver compiles batched paths, not the
    allocation loop. Bias and variance budgets are inferred from independent
    pilots. If the population bias and variance meet the respective budgets
    of target/2 and target^2/4, the RMSE is at most target/sqrt(2). The
    weak-tail test scales correction means from level j to level l by
    2**(j - l), assuming first-order weak convergence. It is conservative
    for faster asymptotic decay, not a general error guarantee. Corrected
    ETDRK2 achieved RMSE/target of roughly 0.29–0.56 in the verified nonlinear
    Allen–Cahn cases.

    Up to 64 compiled path kernels are cached across calls. For ordinary
    functions the cache uses the identities of make_stepper, sample_initial
    and payoff, along with the time-grid and coupling parameters. These
    callables must be pure. If a global value they read changes, pass new
    function objects that capture the new configuration.

    Args:
        make_stepper (Callable): Factory taking a step size. Steppers must share their
            spatial grid and implement the public increment API.
        sample_initial (Callable): JAX-compatible sampler taking a key and returning a
            field in physical coordinates.
        payoff (Callable): Scalar function of the terminal physical field.
        t_final (float): Positive integer multiple of h0.
        h0 (float): Positive step size on level zero. Level l uses h0 / 2**l.
        target_rmse (float): Positive target used for the pilot budgets.
        key (jax.Array): JAX random key.
        coarsest_level (int | None): Fixed base level, or select by predicted work.
        finest_level (int | None): Fixed finest level, or test weak tails up to nine.
        pilot_paths (int): Number of paths per pilot.
        batch (int): Size of each JIT batch.
        max_paths (int): Maximum allocated paths per level.
        measured_costs (bool): Use warmed median timings instead of step counts.
            Timings can change the selection and allocation between runs.

    Returns:
        The estimate, sampling standard error, bias proxy and per-level
        allocation and statistics in finest-last order.

    Raises:
        ValueError: Invalid inputs, an unresolved bias budget, a non-finite
            payoff, or an allocation greater than max_paths.

    Restrictions
    The rollout uses bounded integer step indices, a configured path budget, and a weak-
    tail check at the selected finest level or through automatic level nine.
    """
    t_final, h0, target_rmse = map(float, (t_final, h0, target_rmse))
    if not all(isfinite(x) and x > 0 for x in (t_final, h0, target_rmse)):
        raise ValueError("t_final, h0 and target_rmse must be finite and positive")
    ratio = t_final / h0
    if not isfinite(ratio) or ratio < 1:
        raise ValueError("t_final must be a positive integer multiple of h0")
    base_steps = round(ratio)
    if not isclose(ratio, base_steps, rel_tol=1e-12):
        raise ValueError("t_final must be a positive integer multiple of h0")
    pilot_paths = _integer("pilot_paths", pilot_paths, 2)
    batch = _integer("batch", batch, 1)
    max_paths = _integer("max_paths", max_paths, 2)
    if coarsest_level is not None:
        coarsest_level = _integer("coarsest_level", coarsest_level, 0)
    if finest_level is not None:
        finest_level = _integer("finest_level", finest_level, 0)
        if coarsest_level is not None and coarsest_level > finest_level:
            raise ValueError("coarsest_level must not exceed finest_level")
    half_target = target_rmse / 2
    budget = half_target * half_target
    if not isfinite(budget) or budget <= 0:
        raise ValueError(
            "target_rmse gives an unrepresentable variance budget [structural] "
            "The variance budget must be positive and representable in floating "
            "point. See "
            "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
        )
    pilot_key, choice_key, estimate_key = _stage_keys(key)

    @cache
    def kernel(level, paired):
        if level >= 31 or base_steps << level >= 2**31:
            raise ValueError(
                "too many time steps at this level [structural] The level would "
                "exceed the integer step-index range of the rollout. See "
                "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
            )
        steps = base_steps << level
        dt = h0 / 2**level
        return _kernel(make_stepper, sample_initial, payoff, dt, steps, paired)

    @cache
    def pilot(level, paired):
        root = choice_key if paired else pilot_key
        return _moments(
            kernel(level, paired), _level_key(root, level), pilot_paths, batch
        )

    @cache
    def cost(level, paired):
        steps = base_steps << level
        if measured_costs:
            root = _level_key(choice_key, level, 1 + int(paired))
            return _measure_cost(kernel(level, paired), root, batch)
        return _count_cost(steps, paired)

    def weak_bound(level):
        if level == 0:
            return 2 * weak_bound(1)
        return max(
            (abs(mean) + 2 * np.sqrt(var / pilot_paths)) * 2.0 ** (j - level)
            for j in range(max(1, level - 2), level + 1)
            for mean, var in (pilot(j, True),)
        )

    if finest_level is None:
        start = max(2, coarsest_level or 0)
        for last in range(start, 10):
            bias = weak_bound(last)
            if bias <= target_rmse / 2:
                break
        else:
            raise ValueError(
                "MLMC weak-tail budget unresolved through level nine [not yet "
                "validated] The automatic pilot only validates the bias budget "
                "through level nine. See "
                "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
            )
    else:
        last = finest_level
        bias = weak_bound(last)
        if bias > target_rmse / 2:
            raise ValueError(
                "MLMC weak-tail budget unresolved at finest_level [not yet validated] "
                "The measured weak tail does not validate the requested bias budget "
                "at the chosen finest level. See "
                "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
            )

    if coarsest_level is None:
        singles = [
            np.sqrt(pilot(j, False)[1] * cost(j, False)) for j in range(max(1, last))
        ]
        corrections = [0.0] + [
            np.sqrt(pilot(j, True)[1] * cost(j, True)) for j in range(1, last + 1)
        ]
        first = _coarsest_level(singles, corrections)
    else:
        first = coarsest_level
    levels = range(first, last + 1)
    variance = np.asarray([pilot(j, j != first)[1] for j in levels])
    costs = np.asarray([cost(j, j != first) for j in levels])
    counts = _allocation(variance, costs, budget, batch, max_paths)
    results = [
        _moments(kernel(j, j != first), _level_key(estimate_key, j), n, batch)
        for j, n in zip(levels, counts, strict=True)
    ]
    means, variances = zip(*results, strict=True)
    se = np.sqrt(np.sum(np.asarray(variances) / counts))
    return MLMCResult(
        float(sum(means)),
        float(se),
        float(bias),
        first,
        last,
        counts,
        means,
        variances,
        tuple(map(float, costs)),
    )
