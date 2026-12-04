"""Repeat the nonlinear accuracy gates through the experimental public API."""

import json
from time import perf_counter

import jax.numpy as jnp
import numpy as np
from scipy.stats import t as student_t

from exponax_spde.experimental import mlmc
from validation._mlmc import key
from validation.mlmc_coarsest import FINEST, REPETITIONS
from validation.mlmc_nonlinear import EPS, NAMES, model

REFERENCE_MEAN = 0.848609816898533
REFERENCE_RADIUS = 0.0006435435881696687


def etd1(dt):
    return model(0, round(-np.log2(dt)))


def taylor2(dt):
    return model(1, round(-np.log2(dt)))


def initial(key):
    del key
    x = 2 * jnp.pi * jnp.arange(64) / 64
    return (0.7 + 0.2 * jnp.cos(x))[None, :]


def payoff(u):
    return jnp.mean(u * u)


def accuracy(method, index):
    eps, last = EPS[index], FINEST[method][index]
    factory = (etd1, taylor2)[method]
    results = []
    begin = perf_counter()
    for rep in range(REPETITIONS):
        try:
            result = mlmc(
                factory,
                initial,
                payoff,
                t_final=1,
                h0=1,
                target_rmse=eps,
                key=key(583400, method, index, rep),
                finest_level=last,
            )
        except ValueError as exc:
            return dict(
                method=NAMES[method],
                eps=eps,
                level=last,
                repetitions=len(results),
                status="INCONCLUSIVE",
                reason=str(exc),
                seconds=perf_counter() - begin,
            )
        results.append(result._asdict())
        print(
            json.dumps(
                dict(kind="rep", method=NAMES[method], eps=eps, rep=rep, **results[-1])
            ),
            flush=True,
        )
    sq = np.square([(r["estimate"] - REFERENCE_MEAN) / eps for r in results])
    ratio = sq.mean()
    se = sq.std(ddof=1) / np.sqrt(REPETITIONS)
    limit = student_t.ppf(0.975, REPETITIONS - 1) * se
    upper = (np.sqrt(ratio + limit) + REFERENCE_RADIUS / eps) ** 2
    lower = max(0, np.sqrt(max(0, ratio - limit)) - REFERENCE_RADIUS / eps) ** 2
    return dict(
        method=NAMES[method],
        eps=eps,
        level=last,
        repetitions=REPETITIONS,
        ratio=float(ratio),
        se=float(se),
        upper=float(upper),
        rmse_over_eps=float(np.sqrt(ratio)),
        seconds=perf_counter() - begin,
        status="PASS" if upper <= 1.5 else "FAIL" if lower > 1.5 else "INCONCLUSIVE",
    )


def main():
    for method in range(len(NAMES)):
        for index in range(len(EPS)):
            row = accuracy(method, index)
            print(json.dumps(dict(kind="accuracy", **row)), flush=True)
            if row["status"] != "PASS":
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
