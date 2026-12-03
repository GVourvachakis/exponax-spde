"""Fixed-grid MLMC verification using the steppers' public replay protocol."""

from functools import cache, lru_cache
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import t as student_t

from exponax_spde import StochasticAllenCahn, StochasticReactionDiffusion
from exponax_spde.noise import Modes

BATCH = 256
N = 8
LENGTH = 2 * np.pi
S = 0.4
SIGMA = 0.35
Y0 = 0.7
NAMES = ("geometric EM", "geometric Milstein", "linear ETDRK1", "linear Taylor2")
EPS = (0.025, 0.0125, 0.00625)


def key(seed, *parts):
    result = jax.random.key(seed)
    for part in parts:
        result = jax.random.fold_in(result, part)
    return result


def exact_mean(case):
    if case < 2:
        return np.exp(S**2)
    return Y0**2 * np.exp(-1.4) + SIGMA**2 * np.expm1(-1.4) / (-1.4)


def model(case, level, exact):
    h = 2.0**-level
    if case < 2:
        return StochasticAllenCahn(
            1,
            LENGTH,
            N,
            h,
            lambda_=0,
            diffusivity=0.1,
            sigma=S * np.sqrt(LENGTH),
            noise_type="multiplicative",
            noise_spectrum=Modes([(0,)]),
            use_taming=False,
            use_milstein=case == 1,
        )

    def zero(u):
        return jnp.zeros_like(u)

    def decay(u):
        return -0.5 * u

    return StochasticReactionDiffusion(
        1,
        LENGTH,
        N,
        h,
        diffusivity=0.2,
        first_order_coefficient=-0.5 if exact else 0,
        reaction=zero if exact else decay,
        sigma=SIGMA,
        noise_spectrum=Modes([(1,)]),
        mean_noise=False,
        scheme="etdrk" if case == 2 else "etdrk_taylor",
        order=1 if case == 2 else 2,
    )


@lru_cache(maxsize=60)
def kernel(case, level, coupled=True, exact=False):
    """Return (payoff correction, fine payoff) without storing time histories."""
    fine = model(case, level, exact)
    shape = (1, N // 2 + 1)
    mode, raw = (0, N) if case < 2 else (1, N * Y0 / np.sqrt(2 * LENGTH))
    scale = 1 / N if case < 2 else np.sqrt(2 * LENGTH) / N
    state = jnp.zeros(shape, dtype=jnp.complex128).at[0, mode].set(raw)
    paired = coupled and level > 0

    def payoff(u):
        return (u[0, mode].real * scale) ** 2

    if paired:
        coarse = model(case, level - 1, exact)

        def replay(path_key):
            def coarse_step(i, states):
                zf, zc = states
                subkeys = jax.random.split(jax.random.fold_in(path_key, i))
                kicks = jax.vmap(fine.sample_increment)(subkeys)
                first = jax.tree.map(lambda x: x[0], kicks)
                second = jax.tree.map(lambda x: x[1], kicks)
                zf = fine.step_with_increment(
                    fine.step_with_increment(zf, first), second
                )
                zc = coarse.step_with_increment(zc, fine.coarsen_increments(kicks))
                return zf, zc

            pf, pc = map(
                payoff,
                jax.lax.fori_loop(0, 2 ** (level - 1), coarse_step, (state, state)),
            )
            return pf - pc, pf
    else:

        def replay(path_key):
            def step(i, u):
                return fine.step_with_increment(
                    u, fine.sample_increment(jax.random.fold_in(path_key, i))
                )

            p = payoff(jax.lax.fori_loop(0, 2**level, step, state))
            return p, p

    return jax.jit(jax.vmap(replay))


def sample(case, level, path_key, count, coupled=True, exact=False):
    f = kernel(case, level, coupled, exact)
    keys = jax.random.split(path_key, count).reshape(-1, BATCH)
    return np.concatenate([np.column_stack(jax.device_get(f(batch))) for batch in keys])


def slope(variances):
    return float(np.polyfit(np.arange(4, 8), -np.log2(variances), 1)[0])


def variance_study(case):
    """Size from a disjoint pilot, then fit beta across independent levels."""
    counts, uppers, corrected, var, ses = [], [], [], [], []
    for level in range(4, 8):
        d = sample(case, level, key(530302, case, level), 1024)[:, 0]
        rng = np.random.default_rng(530303 + 10 * case + level)
        boot = d[rng.integers(len(d), size=(2000, len(d)))]
        boot = (boot - boot.mean(axis=1, keepdims=True)) ** 2
        upper = float(np.quantile(boot.std(axis=1, ddof=1) / boot.mean(axis=1), 0.95))
        count = round_count(max(4096, (upper / 0.025) ** 2))
        data = sample(case, level, key(530304, case, level), count)[:, 0]
        counts.append(count)
        uppers.append(upper)
        corrected.append(data)
        var.append(float(data.var(ddof=1)))
        ses.append(float(np.std((data - data.mean()) ** 2, ddof=1) / np.sqrt(count)))
    rng = np.random.default_rng(530305 + case)
    boot = []
    for z in corrected:
        boot.append(
            np.array(
                [z[rng.integers(len(z), size=len(z))].var(ddof=1) for _ in range(1200)]
            )
        )
    # The least-squares slope's weights are fixed across all bootstrap draws.
    weights = np.arange(4, 8) - 5.5
    slopes = weights @ -np.log2(boot) / (weights @ weights)
    interval = np.quantile(slopes, [0.005, 0.995])
    return dict(
        case=case,
        method=NAMES[case],
        levels=list(range(4, 8)),
        counts=counts,
        pilot_upper_cv=uppers,
        variance=var,
        se=ses,
        beta=slope(var),
        interval=interval.tolist(),
        max_rse=float(np.max(np.asarray(ses) / var)),
    )


def round_count(n):
    return max(BATCH, int(np.ceil(n / BATCH)) * BATCH)


@cache
def pilot(case, level, seed=530306):
    x = sample(case, level, key(seed, case, level), 8192)
    variances = x.var(axis=0, ddof=1)
    return float(x[:, 0].mean()), float(variances[0]), float(variances[1])


@cache
def measured_cost(case, level, coupled, seed=530307):
    f = kernel(case, level, coupled)
    jax.block_until_ready(
        f(jax.random.split(key(seed, case, level, 0, int(coupled)), BATCH))
    )
    times = []
    for rep in range(1, 8):
        keys = jax.random.split(key(seed, case, level, rep, int(coupled)), BATCH)
        start = perf_counter()
        jax.block_until_ready(f(keys))
        times.append((perf_counter() - start) / BATCH)
    return float(np.median(times))


def allocation(case, eps, seed_offset=0):
    """Giles's last-three weak test and cost-optimal allocation, with margins."""
    for level in range(2, 10):
        values = np.asarray(
            [pilot(case, j, 530306 + seed_offset) for j in range(level + 1)]
        )
        first = max(1, level - 2)
        corrections = values[first:]
        bound = np.max(
            (abs(corrections[:, 0]) + 2 * np.sqrt(corrections[:, 1] / 8192))
            * (2.0 ** -(level - np.arange(first, level + 1)))
        )
        if bound <= eps / 2:
            break
    else:
        raise RuntimeError(
            "INCONCLUSIVE: weak convergence above target through level 9"
        )
    costs = np.asarray(
        [measured_cost(case, j, True, 530307 + seed_offset) for j in range(level + 1)]
    )
    vl = values[:, 1]
    budget = eps**2 / 4
    counts = [
        round_count(x) for x in np.sqrt(vl / costs) * np.sqrt(vl * costs).sum() / budget
    ]
    single = round_count(values[-1, 2] / budget)
    if max(*counts, single) > 2**20:
        raise RuntimeError("INCONCLUSIVE: more than 2^20 paths at one level")
    return level, counts, single, float(bound), costs, values


def mse(estimates, target, eps):
    errors = (estimates - target) ** 2 / eps**2
    value = float(errors.mean())
    se = float(errors.std(ddof=1) / np.sqrt(len(errors)))
    upper = value + student_t.ppf(0.95, len(errors) - 1) * se
    lower = value - student_t.ppf(0.95, len(errors) - 1) * se
    return dict(
        ratio=value,
        se=se,
        upper=float(upper),
        bias=float(estimates.mean() - target),
        verdict="PASS" if upper <= 1.5 else ("FAIL" if lower > 1.5 else "INCONCLUSIVE"),
    )


def accuracy_study(case, index, seed_offset=0):
    eps = EPS[index]
    level, counts, single, bound, costs, pilot_values = allocation(
        case, eps, seed_offset
    )
    single_cost = measured_cost(case, level, False, 530307 + seed_offset)
    # All kernels, including the single-level one, are already warmed up.
    start = perf_counter()
    multi = np.array(
        [
            sum(
                sample(case, j, key(530308 + seed_offset, case, index, rep, j), count)[
                    :, 0
                ].mean()
                for j, count in enumerate(counts)
            )
            for rep in range(32)
        ]
    )
    multi_wall = perf_counter() - start
    start = perf_counter()
    plain = np.array(
        [
            sample(
                case,
                level,
                key(530309 + seed_offset, case, index, rep, level),
                single,
                False,
            )[:, 0].mean()
            for rep in range(32)
        ]
    )
    single_wall = perf_counter() - start
    target = exact_mean(case)
    return dict(
        case=case,
        method=NAMES[case],
        eps=eps,
        level=level,
        bound=bound,
        counts=counts,
        single_count=single,
        cost=costs.tolist(),
        single_cost=single_cost,
        pilot=pilot_values.tolist(),
        exact=target,
        multi=mse(multi, target, eps),
        single=mse(plain, target, eps),
        multi_wall=multi_wall,
        single_wall=single_wall,
        multi_work=float(32 * (costs @ counts)),
        single_work=float(32 * single * single_cost),
    )
