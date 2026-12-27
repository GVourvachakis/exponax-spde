"""Fixed-grid multilevel Monte Carlo on the increment API."""

from functools import cache, lru_cache
from math import isclose, isfinite
from operator import index
from statistics import NormalDist
from time import perf_counter
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from exponax import fft, ifft

from ._increments import _keep_real_field
from ._scope import _SCOPE_URL
from ._warnings import _warn_at_caller


class MLMCResult(NamedTuple):
    """Estimate, uncertainty and allocation, with tuples ordered by level.

    Read the fields by name, because later versions may add some at the end. The
    guide [Multilevel Monte Carlo](multilevel.md#read-the-result) shows how to use
    each field.

    Attributes:
        estimate: Sum of ``level_means``.
        standard_error: Sampling error of the estimate.
        bias_estimate: Estimate of the error left by the finest time step.
        coarsest_level: First level in use. Level l has the step h0 / 2**l.
        finest_level: Last level in use.
        counts: Number of paths per level.
        level_means: Mean payoff on the coarsest level, then the mean corrections.
        level_variances: Variances of the same quantities. A correction has at
            least half the variance extrapolated from the coarser corrections.
        level_costs: Cost of one path or pair, in time steps or measured seconds.
            The estimate costs the sum of ``counts`` times ``level_costs``.
        weak_rate: Fitted rate of the mean corrections, between 1/2 and 1.
        variance_rate: Fitted rate of their variances, at least 1/2.
        kurtosis: Largest kurtosis of a correction in the pilots.
        consistency: Largest value of a test that compares each approximation as
            fine and as coarse member of a pair (Giles 2015, Section 3.3). A value
            above one is unlikely if both have the law of the stepper. Very few
            pilots can also cause it.
        pilot_cost: Work of the pilots in the units of ``level_costs``.
    """

    estimate: float
    standard_error: float
    bias_estimate: float
    coarsest_level: int
    finest_level: int
    counts: tuple[int, ...]
    level_means: tuple[float, ...]
    level_variances: tuple[float, ...]
    level_costs: tuple[float, ...]
    weak_rate: float
    variance_rate: float
    kurtosis: float
    consistency: float
    pilot_cost: float

    def interval(self, confidence: float = 0.95) -> tuple[float, float]:
        """Return the sampling interval widened by the bias estimate.

        The interval covers the sampling error and the estimated time-step error,
        not the error of the spatial grid, the domain size or the model.

        Args:
            confidence (float): Confidence of the sampling part, between 0 and 1.

        Returns:
            The lower and the upper limit.
        """
        if not 0 < confidence < 1:
            raise ValueError("confidence must lie between 0 and 1")
        quantile = -NormalDist().inv_cdf((1 - confidence) / 2)
        half_width = quantile * self.standard_error + self.bias_estimate
        return self.estimate - half_width, self.estimate + half_width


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

        def clean(u_hat):
            return _keep_real_field(u_hat, d, n)
    else:
        to_physical = fine.to_physical

        def clean(coefficients):
            return coefficients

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
                return clean(zf), clean(zc)

            zf, zc = jax.lax.fori_loop(0, steps // 2, advance, (u, u))
            values = payoff(to_physical(zf)), payoff(to_physical(zc))
            return values[0] - values[1], *values
    else:

        def solve(u, key):
            def advance(i, state):
                kick = fine.sample_increment(jax.random.fold_in(key, i))
                return clean(fine.step_with_increment(state, kick))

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


def _batches(kernel, key, paths, batch, first=0):
    """Yield one array per batch, or a correction and both payoffs for pairs."""
    for start in range(first, paths, batch):
        take = min(batch, paths - start)
        ids = jnp.arange(start, start + take, dtype=jnp.uint32)
        outputs = tuple(map(np.asarray, jax.tree.leaves(kernel(key, ids))))
        for values in outputs:
            if (
                values.shape != (take,)
                or np.iscomplexobj(values)
                or not np.isfinite(values).all()
            ):
                raise ValueError("payoff must return a finite real scalar per path")
        yield outputs


class _Sums(NamedTuple):
    """Running count, mean and sum of squared deviations."""

    count: int = 0
    mean: float = 0.0
    squares: float = 0.0

    @property
    def variance(self):
        return float(self.squares / (self.count - 1))


def _accumulate(sums, kernel, key, paths, batch):
    """Extend the sums to ``paths`` paths. The path numbers continue."""
    count, mean, m2 = sums
    for values, *_ in _batches(kernel, key, paths, batch, count):
        values = values.astype(np.float64, copy=False)
        take = len(values)
        centre = values.mean()
        delta = centre - mean
        m2 += np.sum((values - centre) ** 2) + delta**2 * count * take / (count + take)
        count += take
        mean += delta * take / count
    return _Sums(count, mean, m2)


def _moments(kernel, key, paths, batch):
    sums = _accumulate(_Sums(), kernel, key, paths, batch)
    return float(sums.mean), sums.variance


class _Pilot(NamedTuple):
    """Mean and variance of the correction and of both payoffs of a pair.

    The spread is the largest minus the smallest fine payoff.
    """

    correction: tuple[float, float]
    fine: tuple[float, float]
    coarse: tuple[float, float]
    spread: float
    kurtosis: float
    round_off: float


def _pilot(kernel, key, paths, batch):
    outputs = zip(*_batches(kernel, key, paths, batch), strict=True)
    difference, fine, coarse = (np.concatenate(output) for output in outputs)
    floating = jnp.issubdtype(fine.dtype, jnp.floating)
    round_off = 64 * float(jnp.finfo(fine.dtype if floating else np.float64).eps)
    difference, fine, coarse = (
        x.astype(np.float64) for x in (difference, fine, coarse)
    )
    correction, *payoffs = (
        (float(x.mean()), float(x.var(ddof=1))) for x in (difference, fine, coarse)
    )
    # A correction at round-off level says nothing about its tails.
    kurtosis = 0.0
    largest = max(np.abs(fine).max(), np.finfo(np.float64).tiny)
    rms = largest * np.sqrt(np.mean((fine / largest) ** 2))
    if np.sqrt(correction[1]) > round_off * rms:
        standard = (difference - correction[0]) / np.sqrt(correction[1])
        kurtosis = float(np.mean(standard**4) / np.mean(standard**2) ** 2)
    return _Pilot(correction, *payoffs, float(np.ptp(fine)), kurtosis, round_off)


def _consistency(fine, coarse, pilot_paths, round_off):
    """Compare one approximation as fine and as coarse member of a pair.

    This is the check of Giles (2015), Section 3.3. A value above one is unlikely
    if both members have the law of the public stepper.
    """
    (a, va), (b, vb) = fine, coarse
    width = 3 * (np.sqrt(va / pilot_paths) + np.sqrt(vb / pilot_paths))
    width += round_off * max(abs(a), abs(b), np.finfo(np.float64).tiny)
    return float(abs(a - b) / width)


def _floor(variances):
    """Raise each variance to half the value extrapolated from coarser levels.

    A payoff that jumps gives corrections that are zero on most paths. A sample can
    then miss every other value, and its variance is zero. The limit uses the
    fitted decay rate, as in the code of Giles (2015), Section 3.
    """
    values = np.asarray(variances, dtype=np.float64)
    seen = np.flatnonzero(values > 0)
    rate = 0.5
    if len(seen) > 1:
        rate = max(rate, -np.polyfit(seen, np.log2(values[seen]), 1)[0])
    raised = values.copy()
    for i in range(1, len(values)):
        gap = i - np.arange(i)
        raised[i] = max(values[i], np.max(0.5 * values[:i] * 2.0 ** (-rate * gap)))
    return raised


def _sizes(means, variances, pilot_paths):
    """Return the mean corrections, each raised by two standard errors."""
    means, variances = (np.asarray(x, dtype=np.float64) for x in (means, variances))
    return np.abs(means) + 2 * np.sqrt(variances / pilot_paths)


def _rate(values):
    """Fit the rate at which three values on successive levels decrease."""
    tiny = np.finfo(np.float64).tiny
    return -float(np.asarray([-0.5, 0.0, 0.5]) @ np.log2(np.maximum(values, tiny)))


def _weak_tail(means, variances, pilot_paths):
    """Estimate the bias left by the finest of the last three corrections.

    The weak rate is fitted to these corrections and kept between 1/2 and 1. The
    factor 1.1 covers rates that are still settling. The variance rate is fitted
    in the same way, with a lower limit of 1/2.
    """
    size = np.maximum(_sizes(means, variances, pilot_paths), np.finfo(np.float64).tiny)
    weak = min(1.0, max(0.5, _rate(size)))
    decay = max(0.5, _rate(variances))
    scaled = size * 2.0 ** (-weak * np.arange(2, -1, -1))
    return float(1.1 * scaled.max() / (2**weak - 1)), weak, decay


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
            f"{_SCOPE_URL}"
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
    pilot_paths=2048,
    batch=128,
    max_paths=2**20,
    measured_costs=False,
) -> MLMCResult:
    """Estimate a scalar terminal payoff on coupled dyadic resolutions.

    This host-side driver compiles batched paths, not the allocation loop. Bias
    and variance budgets are inferred from independent pilots. If the population
    bias and variance meet the respective budgets of target/2 and target^2/4, the
    RMSE is at most target/sqrt(2). The bias left by the finest level is estimated
    from the last three corrections. Their weak rate is fitted and kept between 1/2
    and 1. A finest level is refused if its corrections do not decrease. This is a
    heuristic, not a guarantee: no finite set of levels excludes a later change of
    the error.

    Each variance is at least half the value extrapolated from the coarser levels,
    because a payoff that jumps can hide its rare corrections from the pilots. If
    no correction differs from zero, the variances allow for one missed path. A
    payoff that is the same on all pilot paths gives a warning. If the estimate
    shows larger variances than the pilots, more paths are added until the standard
    error is at most 1.1 times its budget.

    The counts and costs per level do not include the pilots, which can dominate
    the work at moderate targets. ``pilot_paths`` sets their number, and the result
    gives their work as ``pilot_cost``. With multiplicative noise or a payoff that
    jumps the corrections have heavy tails, and the pilot variances are then
    unreliable. A kurtosis above 100 gives a warning. The guide
    [Multilevel Monte Carlo](multilevel.md) has examples, the checks and the tested
    problems.

    The method needs a finite variance of the payoff on every level, and samples
    that represent it. With a superlinear drift such as -u**3, paths too rare to be
    sampled can dominate the exact moments of an untamed explicit step. These
    moments can also grow without bound as the step decreases. Use a tamed or split
    scheme for such drifts.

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
            Pilots use levels down to the smaller of this level and
            ``finest_level - 3``, so the factory must accept those steps.
        finest_level (int | None): Fixed finest level, at least three, or test weak
            tails from level three to nine.
        pilot_paths (int): Number of paths per pilot.
        batch (int): Size of each JIT batch.
        max_paths (int): Maximum allocated paths per level.
        measured_costs (bool): Use warmed median timings instead of step counts.
            Timings can change the selection and allocation between runs.

    Returns:
        The estimate with its errors, allocation, statistics and diagnostics.

    Raises:
        ValueError: Invalid inputs, an unresolved bias budget, corrections that do
            not decrease, a coupling that changes the law of the stepper, a
            non-finite payoff, or an allocation greater than max_paths.

    **Restrictions.**
    Step indices are 32-bit integers, ``max_paths`` limits the paths of each level,
    and the automatic choice ends at level nine.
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
        finest_level = _integer("finest_level", finest_level, 3)
        if coarsest_level is not None and coarsest_level > finest_level:
            raise ValueError("coarsest_level must not exceed finest_level")
    half_target = target_rmse / 2
    budget = half_target * half_target
    if not isfinite(budget) or budget <= 0:
        raise ValueError(
            "target_rmse gives an unrepresentable variance budget [structural] "
            "The variance budget must be positive and representable in floating "
            "point. See "
            f"{_SCOPE_URL}"
        )
    variance_shift = 0
    if budget < np.finfo(np.float64).tiny:
        # Work in units where the budget is normal before dividing variances by costs.
        _, exponent = np.frexp(half_target)
        variance_shift = -2 * int(exponent)
        scaled_target = np.ldexp(half_target, variance_shift // 2)
        budget = scaled_target * scaled_target
    pilot_key, choice_key, estimate_key = _stage_keys(key)

    @cache
    def kernel(level, paired):
        if level >= 31 or base_steps << level >= 2**31:
            raise ValueError(
                "too many time steps at this level [structural] The level would "
                "exceed the integer step-index range of the rollout. See "
                f"{_SCOPE_URL}"
            )
        steps = base_steps << level
        dt = h0 / 2**level
        return _kernel(make_stepper, sample_initial, payoff, dt, steps, paired)

    @cache
    def single(level):
        return _moments(
            kernel(level, False), _level_key(pilot_key, level), pilot_paths, batch
        )

    @cache
    def pair(level):
        return _pilot(
            kernel(level, True), _level_key(choice_key, level), pilot_paths, batch
        )

    @cache
    def cost(level, paired):
        steps = base_steps << level
        if measured_costs:
            root = _level_key(choice_key, level, 1 + int(paired))
            return _measure_cost(kernel(level, paired), root, batch)
        return _count_cost(steps, paired)

    base = coarsest_level or 0

    def lowest(level):
        return min(base + 1, level - 2)

    def fine_payoff(level):
        return single(level) if level == base else pair(level).fine

    def largest_consistency(level):
        """Compare the two members of every pair up to this level."""
        values = (
            _consistency(
                fine_payoff(j - 1), pair(j).coarse, pilot_paths, pair(j).round_off
            )
            for j in range(base + 1, level + 1)
        )
        return max(values, default=0.0)

    def pilot_spread(level):
        return max(pair(j).spread for j in range(lowest(level), level + 1))

    def pilot_variances(level):
        levels = range(lowest(level), level + 1)
        seen = [pair(j).correction[1] for j in levels]
        if not any(any(pair(j).correction) for j in levels):
            # Every correction is zero. Allow for one that the pilots have missed.
            seen = [pilot_spread(level) ** 2 / pilot_paths] * len(levels)
        return dict(zip(levels, _floor(seen), strict=True))

    def weak_tail(level):
        """Return the bias estimate, the rates, and the reason to refuse the level."""
        levels = range(level - 2, level + 1)
        raised = pilot_variances(level)
        means = [pair(j).correction[0] for j in levels]
        tail = means, [raised[j] for j in levels], pilot_paths
        bias, weak, decay = _weak_tail(*tail)
        fitted = _rate(_sizes(*tail))
        finest, noise = pair(level), 2 * np.sqrt(raised[level] / pilot_paths)
        scale = np.hypot(finest.fine[0], np.sqrt(finest.fine[1]))
        reason = None
        if fitted < 0.25 and abs(means[-1]) > max(noise, finest.round_off * scale):
            value = largest_consistency(level)
            if value > 1:
                raise ValueError(
                    "the corrections do not decrease and the fine and coarse members "
                    f"of a pair do not share a law (consistency value {value:.2g}). "
                    "Check sample_increment and coarsen_increments of the stepper"
                )
            reason = (
                f"The corrections do not decrease (fitted weak rate {fitted:.2g}), so "
                "they do not bound the bias. Use a smaller h0 or a smoother payoff."
            )
        elif bias > half_target:
            reason = f"The bias estimate {bias:.3g} exceeds half the target. " + (
                "It is mostly sampling error of the pilots. Raise pilot_paths."
                if noise > abs(means[-1])
                else "Raise the target or the finest level, or lower h0."
            )
        return bias, weak, decay, reason

    if finest_level is None:
        reason = "The coarsest level lies above level nine."
        for last in range(max(base, min(base + 3, 9)), 10):
            bias, weak_rate, variance_rate, reason = weak_tail(last)
            if reason is None:
                break
        else:
            raise ValueError(
                "MLMC weak-tail budget unresolved through level nine [not yet "
                "validated] The automatic pilot only validates the bias budget "
                f"through level nine. {reason} See {_SCOPE_URL}"
            )
    else:
        last = finest_level
        bias, weak_rate, variance_rate, reason = weak_tail(last)
        if reason is not None:
            raise ValueError(
                "MLMC weak-tail budget unresolved at finest_level [not yet validated] "
                "The measured weak tail does not validate the requested bias budget "
                f"at the chosen finest level. {reason} See {_SCOPE_URL}"
            )

    raised = pilot_variances(last)

    if coarsest_level is None:
        singles = [np.sqrt(fine_payoff(j)[1] * cost(j, False)) for j in range(last)]
        corrections = [0.0] + [
            np.sqrt(raised[j] * cost(j, True)) for j in range(1, last + 1)
        ]
        first = _coarsest_level(singles, corrections)
    else:
        first = coarsest_level
    consistency = largest_consistency(last)
    pairs = range(lowest(last), last + 1)
    kurtosis = max(pair(j).kurtosis for j in pairs)
    pilot_cost = pilot_paths * (cost(base, False) + sum(cost(j, True) for j in pairs))
    if consistency > 1:
        _warn_at_caller(
            f"MLMC consistency value {consistency:.2g} exceeds one. The fine and "
            "coarse members of a pair may not share the law of the stepper.",
            RuntimeWarning,
        )
    if pilot_spread(last) == 0:
        _warn_at_caller(
            f"The MLMC payoff is the same on all {pilot_paths} pilot paths of each "
            "level. A rare event would not be seen. Raise pilot_paths, unless the "
            "problem has no randomness.",
            RuntimeWarning,
        )
    if kurtosis > 100:
        _warn_at_caller(
            f"MLMC corrections have kurtosis {kurtosis:.3g}. The pilot variances and "
            "the standard error may be unreliable. Raise pilot_paths.",
            RuntimeWarning,
        )
    levels = range(first, last + 1)
    variances = np.asarray(
        [fine_payoff(j)[1] if j == first else raised[j] for j in levels]
    )
    costs = np.asarray([cost(j, j != first) for j in levels])
    scaled_variances = np.ldexp(variances, variance_shift)
    counts = _allocation(scaled_variances, costs, budget, batch, max_paths)
    sums = [_Sums()] * len(levels)
    while True:
        sums = [
            _accumulate(
                total, kernel(j, j != first), _level_key(estimate_key, j), n, batch
            )
            for total, j, n in zip(sums, levels, counts, strict=True)
        ]
        variances = np.asarray([total.variance for total in sums])
        variances[1:] = _floor(variances[1:])
        scaled_variances = np.ldexp(variances, variance_shift)
        scaled_se = np.sqrt(np.sum(scaled_variances / counts))
        se = float(np.ldexp(scaled_se, -(variance_shift // 2)))
        # The pilots may have underestimated a variance. Then more paths follow.
        if se <= 1.1 * half_target:
            break
        needed = _allocation(scaled_variances, costs, budget, batch, max_paths)
        counts = tuple(map(max, counts, needed))
    means = tuple(float(total.mean) for total in sums)
    return MLMCResult(
        float(sum(means)),
        se,
        float(bias),
        first,
        last,
        counts,
        means,
        tuple(map(float, variances)),
        tuple(map(float, costs)),
        weak_rate,
        variance_rate,
        kurtosis,
        consistency,
        float(pilot_cost),
    )
