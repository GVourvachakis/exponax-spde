"""Fixed-grid MLMC verification for smooth-noise Allen–Cahn."""

import argparse
import json
from functools import cache
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import t as student_t

from exponax_spde import StochasticAllenCahn
from exponax_spde.noise import Matern
from validation._mlmc import key, slope

BATCH = 128
PATHS = 32768
PILOT = 8192
EPS = (0.03, 0.015, 0.0075, 0.00375)
NAMES = ("ETDRK1", "corrected ETDRK2")
BANDS = ((1.75, 2.25), (2.65, 3.35))


def model(method, level):
    return StochasticAllenCahn(
        1,
        2 * np.pi,
        64,
        2.0**-level,
        diffusivity=0.1,
        lambda_=1.0,
        sigma=0.35,
        noise_spectrum=Matern(3),
        dealiasing_fraction=0.5,
        use_taming=False,
        scheme="etdrk_taylor" if method else "etdrk",
        order=2 if method else 1,
    )


def payoff(u_hat):
    u = jnp.fft.irfft(u_hat, n=64)
    square = u * u
    return jnp.stack((square.mean(), (square * square).mean()))


@cache
def kernel(method, level, coupled):
    fine = model(method, level)
    x = 2 * jnp.pi * jnp.arange(64) / 64
    init = jnp.fft.rfft(0.7 + 0.2 * jnp.cos(x))[None, :]
    if coupled and level > 0:
        coarse = model(method, level - 1)

        def path(path_key):
            def step(i, states):
                f, c = states
                keys = jax.random.split(jax.random.fold_in(path_key, i))
                kicks = jax.vmap(fine.sample_increment)(keys)
                f = fine.step_with_increment(f, jax.tree.map(lambda a: a[0], kicks))
                f = fine.step_with_increment(f, jax.tree.map(lambda a: a[1], kicks))
                c = coarse.step_with_increment(c, fine.coarsen_increments(kicks))
                return f, c

            f, c = jax.lax.fori_loop(0, 2 ** (level - 1), step, (init, init))
            return payoff(f) - payoff(c), payoff(f)
    else:

        def path(path_key):
            def step(i, state):
                return fine.step_with_increment(
                    state, fine.sample_increment(jax.random.fold_in(path_key, i))
                )

            p = payoff(jax.lax.fori_loop(0, 2**level, step, init))
            return p, p

    return jax.jit(jax.vmap(path))


def sample(method, level, seed, size, coupled=True):
    run = kernel(method, level, coupled)
    keys = jax.random.split(seed, size).reshape(-1, BATCH)
    return np.concatenate(
        [np.stack(jax.device_get(run(batch)), axis=1) for batch in keys]
    )


def summarise(data, seed):
    centred = data - data.mean(0)
    squared = centred**2
    variance = data.var(0, ddof=1)
    group = centred.reshape(-1, BATCH, 2)
    first, second = group.mean(1), (group**2).mean(1)
    rng = np.random.default_rng(seed)
    ids = rng.integers(len(group), size=(1200, len(group)))
    draws = (
        (second[ids].mean(1) - first[ids].mean(1) ** 2) * len(data) / (len(data) - 1)
    )
    return dict(
        mean=data.mean(0).tolist(),
        variance=variance.tolist(),
        kurtosis=((squared**2).mean(0) / squared.mean(0) ** 2).tolist(),
        rse=(squared.std(0, ddof=1) / (np.sqrt(len(data)) * variance)).tolist(),
        boot_rse=(draws.std(0, ddof=1) / variance).tolist(),
    ), draws


def variance(method):
    rows, draws = [], []
    for level in range(4, 8):
        data = sample(method, level, key(552101, method, level), PATHS)[:, 0]
        row, boot = summarise(data, 552102 + 10 * method + level)
        row.update(level=level, paths=PATHS)
        print(json.dumps(dict(kind="level", method=NAMES[method], **row)), flush=True)
        rows.append(row)
        draws.append(boot)
    weights = np.arange(4, 8) - 5.5
    boot_beta = np.einsum("l,lro->ro", weights, -np.log2(draws)) / (weights @ weights)
    limits = np.quantile(boot_beta, [0.005, 0.995], axis=0).T
    band = BANDS[method]
    lo, hi = limits[0]
    precision = max(max(row["rse"][0], row["boot_rse"][0]) for row in rows)
    status = "PASS"
    if precision > 0.04 or hi < band[0] or lo > band[1]:
        status = "FAIL"
    elif not band[0] <= lo <= hi <= band[1]:
        status = "INCONCLUSIVE"
    return dict(
        kind="variance",
        method=NAMES[method],
        band=band,
        beta=[slope([row["variance"][i] for row in rows]) for i in range(2)],
        interval=limits.tolist(),
        max_rse=precision,
        status=status,
    )


@cache
def pilot(method, level, *, namespace=0):
    paths = sample(method, level, key(552200 + namespace, method, level), PILOT)[..., 0]
    means = paths.mean(0)
    variances = paths.var(0, ddof=1)
    return float(means[0]), float(variances[0]), float(variances[1])


def weak_level(method, start, tolerance, *, strict=False, namespace=0):
    for level in range(start, 10):
        first = max(1, level - 2)
        values = np.asarray(
            [pilot(method, j, namespace=namespace) for j in range(first, level + 1)]
        )
        bound = np.max(
            (abs(values[:, 0]) + 2 * np.sqrt(values[:, 1] / PILOT))
            * 2.0 ** (np.arange(first, level + 1) - level)
        )
        if bound < tolerance or (not strict and bound == tolerance):
            return level, float(bound)
    raise RuntimeError(f"INCONCLUSIVE weak bias through level 9: {bound:.6g}")


def reference(*, namespace=0):
    level, bound = weak_level(1, 4, min(EPS) / 10, strict=True, namespace=namespace)
    count = 131072
    values = sample(1, level, key(552201 + namespace, level), count, False)[:, 1]
    se = values.std(0, ddof=1) / np.sqrt(count)
    radius = student_t.ppf(0.9875, count - 1) * se[0] + bound
    return dict(
        kind="reference",
        level=level,
        weak_bound=bound,
        paths=count,
        mean=values.mean(0).tolist(),
        se=se.tolist(),
        radius=float(radius),
        status="PASS" if se[0] <= min(EPS) / 5 else "INCONCLUSIVE",
    )


@cache
def cost(method, level, coupled, *, namespace=0):
    run = kernel(method, level, coupled)
    keys = [
        jax.random.split(
            key(552202 + namespace, method, level, int(coupled), rep), BATCH
        )
        for rep in range(8)
    ]
    jax.block_until_ready(run(keys[0]))
    times = []
    for batch in keys[1:]:
        start = perf_counter()
        jax.block_until_ready(run(batch))
        times.append((perf_counter() - start) / BATCH)
    return float(np.median(times))


def score(estimates, ref, eps):
    differences = (estimates[:, 0] - ref["mean"][0]) / eps
    sq = differences**2
    ratio = sq.mean()
    se = sq.std(ddof=1) / np.sqrt(len(sq))
    limit = student_t.ppf(0.975, len(sq) - 1) * se
    upper = (np.sqrt(ratio + limit) + ref["radius"] / eps) ** 2
    lower = max(0, np.sqrt(max(0, ratio - limit)) - ref["radius"] / eps) ** 2
    return dict(
        ratio=float(ratio),
        se=float(se),
        upper=float(upper),
        rmse_over_eps=float(np.sqrt(ratio)),
        empirical_variance=float(estimates[:, 0].var(ddof=1)),
        over_allocation=float(eps**2 / (4 * estimates[:, 0].var(ddof=1))),
        fourth_mean=float(estimates[:, 1].mean()),
        fourth_se=float(estimates[:, 1].std(ddof=1) / np.sqrt(len(estimates))),
        status="PASS" if upper <= 1.5 else "FAIL" if lower > 1.5 else "INCONCLUSIVE",
    )


def accuracy(method, index, ref, *, namespace=0):
    eps = EPS[index]
    level, bound = weak_level(method, 2, eps / 2, namespace=namespace)
    variances = np.asarray(
        [pilot(method, j, namespace=namespace)[1] for j in range(level + 1)]
    )
    costs = np.asarray(
        [cost(method, j, True, namespace=namespace) for j in range(level + 1)]
    )
    single_cost = cost(method, level, False, namespace=namespace)
    v = eps**2 / 4
    counts = BATCH * np.ceil(
        np.sqrt(variances / costs) * np.sqrt(variances * costs).sum() / (v * BATCH)
    ).astype(int)
    single = BATCH * int(
        np.ceil(pilot(method, level, namespace=namespace)[2] / (v * BATCH))
    )
    if max(*counts, single) > 2**20:
        raise RuntimeError("INCONCLUSIVE: above 2^20 paths at one level")
    start = perf_counter()
    multi = np.array(
        [
            sum(
                sample(method, j, key(552203 + namespace, method, index, rep, j), n)[
                    :, 0
                ].mean(0)
                for j, n in enumerate(counts)
            )
            for rep in range(32)
        ]
    )
    multi_time = perf_counter() - start
    start = perf_counter()
    plain = np.array(
        [
            sample(
                method,
                level,
                key(552204 + namespace, method, index, rep, level),
                single,
                False,
            )[:, 1].mean(0)
            for rep in range(32)
        ]
    )
    single_time = perf_counter() - start
    return dict(
        kind="accuracy",
        method=NAMES[method],
        eps=eps,
        level=level,
        weak_bound=bound,
        counts=counts.tolist(),
        costs=costs.tolist(),
        single_count=single,
        multi=score(multi, ref, eps),
        single=score(plain, ref, eps),
        multi_work=float(32 * (costs @ counts)),
        single_work=32 * single_cost * single,
        multi_wall=multi_time,
        single_wall=single_time,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("variance", "accuracy"))
    args = parser.parse_args()
    if args.stage == "variance":
        for method in range(len(NAMES)):
            row = variance(method)
            print(json.dumps(row), flush=True)
            if row["status"] != "PASS":
                return 1
        return 0
    ref = reference()
    print(json.dumps(ref), flush=True)
    if ref["status"] != "PASS":
        return 1
    for method in range(len(NAMES)):
        for index in range(len(EPS)):
            row = accuracy(method, index, ref)
            print(json.dumps(row), flush=True)
            if row["multi"]["status"] != "PASS":
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
