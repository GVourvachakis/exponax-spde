"""Reproduce the fixed-count MLMC verification (CPU, x64)."""

import argparse
import json

import numpy as np

from validation._mlmc import EPS, NAMES, accuracy_study, key, sample, slope

LEVELS = np.arange(4, 8)
BANDS = {0: (0.8, 1.2), 1: (1.7, 2.3)}


def variance_level(case, level, count):
    """Bootstrap equal-sized groups of independent fine/coarse pairs."""
    data = sample(case, level, key(540101, case, level), count)[:, 0]
    centred = data - data.mean()
    squared = centred**2
    variance = data.var(ddof=1)
    groups = centred.reshape(-1, 1024)
    first = groups.mean(axis=1)
    second = squared.reshape(groups.shape).mean(axis=1)
    rng = np.random.default_rng(540102 + 10 * case + level)
    indices = rng.integers(len(groups), size=(1200, len(groups)))
    # Recentring in each draw keeps the bootstrap on the variance statistic.
    draws = (second[indices].mean(axis=1) - first[indices].mean(axis=1) ** 2) * (
        count / (count - 1)
    )
    return (
        dict(
            level=int(level),
            count=count,
            variance=float(variance),
            kurtosis=float(np.mean(squared**2) / squared.mean() ** 2),
            rse=float(squared.std(ddof=1) / (np.sqrt(count) * variance)),
            boot_rse=float(draws.std(ddof=1) / variance),
        ),
        draws,
    )


def fixed_variance(case, count):
    values = []
    draws = []
    for level in LEVELS:
        row, bootstrap = variance_level(case, int(level), count)
        values.append(row)
        draws.append(bootstrap)
    weights = LEVELS - LEVELS.mean()
    boot_beta = weights @ -np.log2(draws) / (weights @ weights)
    lo, hi = np.quantile(boot_beta, [0.005, 0.995])
    band = BANDS.get(case)
    precision = max(max(row["rse"], row["boot_rse"]) for row in values)
    verdict = "PASS" if precision <= 0.04 else "FAIL"
    if band and verdict == "PASS":
        if hi < band[0] or lo > band[1]:
            verdict = "FAIL"
        elif not (band[0] <= lo <= hi <= band[1]):
            verdict = "INCONCLUSIVE"
    return dict(
        kind="fixed_variance",
        method=NAMES[case],
        count=count,
        levels=values,
        beta=slope([row["variance"] for row in values]),
        interval=[float(lo), float(hi)],
        band=band,
        max_rse=precision,
        verdict=verdict,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=int, choices=(2**19, 2**20), required=True)
    parser.add_argument("--stage", choices=("variance", "accuracy"), required=True)
    args = parser.parse_args()
    for case in range(len(NAMES)):
        if args.stage == "variance":
            row = fixed_variance(case, args.paths)
            print(json.dumps(row), flush=True)
            if row["verdict"] != "PASS":
                return 1
        else:
            for index in range(len(EPS)):
                row = accuracy_study(case, index, seed_offset=10000)
                print(json.dumps(dict(kind="accuracy", **row)), flush=True)
                if row["multi"]["verdict"] != "PASS":
                    return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
