"""Measure pilot-selected coarsest levels for fixed-grid nonlinear MLMC."""

from time import perf_counter

import numpy as np
from scipy.stats import t as student_t

from validation._mlmc import key
from validation.mlmc_fine import emit
from validation.mlmc_nonlinear import BATCH, EPS, NAMES, PILOT, cost, sample, score

FINEST = ((4, 5, 6, 7), (5, 5, 6, 6))
REPETITIONS = 32


def pilot(method):
    rows = []
    for level in range(8):

        def draw(coupled, level=level):
            return sample(
                method, level, key(573100, method, level, int(coupled)), PILOT, coupled
            )[:, 0 if coupled else 1, 0]

        plain = draw(False)
        correction = draw(True) if level else plain
        single_cost = cost(method, level, False, namespace=21000)
        row = dict(
            level=level,
            paths=PILOT,
            payoff_variance=float(plain.var(ddof=1)),
            correction_mean=float(correction.mean()),
            correction_variance=float(correction.var(ddof=1)),
            single_cost=single_cost,
            coupled_cost=cost(method, level, True, namespace=21000)
            if level
            else single_cost,
        )
        emit(kind="pilot", method=NAMES[method], **row)
        rows.append(row)
    return rows


def weak_bound(rows, level):
    return max(
        (abs(row["correction_mean"]) + 2 * np.sqrt(row["correction_variance"] / PILOT))
        * 2.0 ** (row["level"] - level)
        for row in rows[max(1, level - 2) : level + 1]
    )


def reference(rows):
    level = 7
    weak = weak_bound(rows, level)
    if weak >= min(EPS) / 10:
        return dict(
            kind="reference", level=level, weak_bound=weak, status="INCONCLUSIVE"
        )
    paths = np.concatenate(
        [
            sample(1, level, key(573200, block), 131072, False)[:, 1]
            for block in range(4)
        ]
    )
    se = paths.std(0, ddof=1) / np.sqrt(len(paths))
    return dict(
        kind="reference",
        level=level,
        weak_bound=weak,
        paths=len(paths),
        mean=paths.mean(0).tolist(),
        se=se.tolist(),
        radius=float(student_t.ppf(0.9875, len(paths) - 1) * se[0] + weak),
        status="PASS" if se[0] <= min(EPS) / 5 else "INCONCLUSIVE",
    )


def hierarchy(rows, first, last):
    baseline, *later = rows[first : last + 1]
    variance = np.array(
        [baseline["payoff_variance"], *(r["correction_variance"] for r in later)]
    )
    costs = np.array([baseline["single_cost"], *(r["coupled_cost"] for r in later)])
    return variance, costs


def allocation(variance, costs, budget):
    return BATCH * np.ceil(
        np.sqrt(variance / costs) * np.sqrt(variance * costs).sum() / (budget * BATCH)
    ).astype(int)


def evaluate(method, index, ref, rows, first, last, estimator):
    eps = EPS[index]
    variance, costs = hierarchy(rows, first, last)
    counts = allocation(variance, costs, eps**2 / 4)
    if counts.max() > 2**20:
        raise RuntimeError("INCONCLUSIVE: above 2^20 paths at one level")
    start = perf_counter()
    outcomes = np.array(
        [
            sum(
                sample(
                    method,
                    level,
                    key(573300, method, index, estimator, rep, level),
                    count,
                    level != first,
                )[:, int(level == first)].mean(0)
                for level, count in zip(range(first, last + 1), counts, strict=True)
            )
            for rep in range(REPETITIONS)
        ]
    )
    return dict(
        l0=first,
        paths=counts.tolist(),
        work=float(REPETITIONS * (costs @ counts)),
        wall=perf_counter() - start,
        **score(outcomes, ref, eps),
    )


def main():
    pilots = [pilot(method) for method in range(len(NAMES))]
    ref = reference(pilots[1])
    emit(**ref)
    if ref["status"] != "PASS":
        return 1
    for method, rows in enumerate(pilots):
        name = NAMES[method]
        for index, (eps, last) in enumerate(zip(EPS, FINEST[method], strict=True)):
            weak = weak_bound(rows, last)
            if weak > eps / 2:
                emit(
                    kind="weak",
                    method=name,
                    eps=eps,
                    level=last,
                    weak_bound=weak,
                    status="INCONCLUSIVE",
                )
                return 1
            work = [
                float(np.sqrt(v * c).sum() ** 2)
                for v, c in (hierarchy(rows, first, last) for first in range(last))
            ]
            best = int(np.argmin(work))
            selected = evaluate(method, index, ref, rows, best, last, 0)
            row = dict(
                kind="accuracy",
                method=name,
                eps=eps,
                level=last,
                weak_bound=weak,
                selected=selected,
                criteria=work,
            )
            if selected["status"] != "PASS":
                emit(**row)
                return 1
            row["base0"] = (
                evaluate(method, index, ref, rows, 0, last, 1) if best else selected
            )
            row["single"] = evaluate(method, index, ref, rows, last, last, 2)
            emit(**row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
