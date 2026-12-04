"""Reproduce the finer-level nonlinear MLMC study with independent key namespaces."""

import argparse
import json

import numpy as np

from validation._mlmc import key
from validation.mlmc_nonlinear import (
    BANDS,
    BATCH,
    EPS,
    NAMES,
    accuracy,
    reference,
    sample,
)

LEVELS = np.arange(6, 10)
RESAMPLES = 2000


def resample(values, seed, *, cv=False):
    """Resample whole paths independently within each method and level."""
    rng = np.random.default_rng(seed)
    n = len(values)
    draws = []
    for _ in range(RESAMPLES // 16):
        batch = values[rng.integers(n, size=(16, n))]
        centred = batch - batch.mean(axis=1, keepdims=True)
        squared = centred**2
        if cv:
            draws.extend(squared.std(axis=1, ddof=1) / squared.mean(axis=1))
        else:
            draws.extend(squared.sum(axis=1) / (n - 1))
    return np.asarray(draws)


def emit(**row):
    print(json.dumps(row), flush=True)


def path_count():
    sizes = [16384]
    for method, name in enumerate(NAMES):
        for level in LEVELS:
            data = sample(method, int(level), key(561100, method, level), 2048)[:, 0, 0]
            upper = float(
                np.quantile(resample(data, 561200 + 10 * method + level, cv=True), 0.95)
            )
            required = int(np.ceil((upper / 0.025) ** 2))
            emit(
                kind="pilot",
                method=name,
                level=int(level),
                upper_cv=upper,
                required=required,
            )
            sizes.append(required)
    return BATCH * ((max(sizes) + BATCH - 1) // BATCH)


def interval(draws):
    return np.quantile(draws, (0.005, 0.995), axis=0).T.tolist()


def study(method, name, count):
    rows, draws = [], []
    for level in LEVELS:
        data = sample(method, int(level), key(561300, method, level), count)[:, 0]
        centred = data - data.mean(0)
        var = data.var(0, ddof=1)
        draws.append(resample(centred, 561400 + 10 * method + level))
        skew_free = centred**2
        rse = skew_free.std(0, ddof=1) / (np.sqrt(count) * var)
        boot_rse = draws[-1].std(0, ddof=1) / var
        row = dict(
            paths=count,
            mean=data.mean(0).tolist(),
            variance=var.tolist(),
            kurtosis=(np.mean(skew_free**2, axis=0) / skew_free.mean(0) ** 2).tolist(),
            rse=rse.tolist(),
            boot_rse=boot_rse.tolist(),
        )
        emit(kind="level", method=name, level=int(level), **row)
        rows.append(row)
    v = np.array([row["variance"] for row in rows])
    draws = np.array(draws)
    scale = LEVELS - LEVELS.mean()
    log_v, log_draws = -np.log2(v), -np.log2(draws)
    adjacent, adj_draws = np.diff(log_v, axis=0), np.diff(log_draws, axis=0)
    beta = scale @ log_v / (scale @ scale)
    beta_draws = np.einsum("l,lbo->bo", scale, log_draws) / (scale @ scale)

    h = 2.0**-LEVELS
    asym = h ** (2 + method)
    fit_values = v[:, 0] / asym
    fit_draws = draws[:, :, 0] / asym[:, None]
    inv_se = 1 / fit_draws.std(axis=1, ddof=1)
    design = np.column_stack((np.ones_like(h), h))
    fit = np.linalg.pinv(inv_se[:, None] * design) * inv_se
    band = BANDS[method]
    lo, hi = interval(adj_draws[-1])[0]
    precision = max(max(row["rse"][0], row["boot_rse"][0]) for row in rows)
    status = "PASS"
    if precision > 0.04 or hi < band[0] or lo > band[1]:
        status = "FAIL"
    elif not band[0] <= lo <= hi <= band[1]:
        status = "INCONCLUSIVE"
    emit(
        kind="rate",
        method=name,
        status=status,
        band=band,
        max_rse=precision,
        beta=beta.tolist(),
        beta_interval=interval(beta_draws),
        adjacent=adjacent.tolist(),
        adjacent_interval=[interval(q) for q in adj_draws],
        coefficients=(fit @ fit_values).tolist(),
        coefficient_interval=interval((fit @ fit_draws).T),
    )
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("variance", "accuracy"))
    parser.add_argument("--method", choices=NAMES)
    args = parser.parse_args()
    if args.stage == "variance":
        count = path_count()
        statuses = [study(method, name, count) for method, name in enumerate(NAMES)]
        return int(any(status != "PASS" for status in statuses))
    ref = reference(namespace=4000)
    emit(**ref)
    if ref["status"] != "PASS":
        return 1
    for method, name in enumerate(NAMES):
        if args.method is not None and name != args.method:
            continue
        for index in range(len(EPS)):
            row = accuracy(method, index, ref, namespace=4000)
            emit(**row)
            if row["multi"]["status"] != "PASS":
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
