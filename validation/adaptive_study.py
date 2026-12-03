"""Reproduce the adaptive-versus-fixed diagnostics in CPU float64."""

import json
from time import perf_counter

import jax
import numpy as np

from validation._adaptive import END, LENGTH, J, N, adaptive, fixed

PATHS = 128
BATCH = 16
REFINEMENT = 4


def run_batch(noise_type, stiff):
    seed = jax.random.fold_in(
        jax.random.key(541010), int(noise_type == "multiplicative")
    )
    seed = jax.random.fold_in(seed, int(stiff))
    keys = jax.vmap(lambda i: jax.random.fold_in(seed, i))(np.arange(PATHS)).reshape(
        -1, BATCH
    )
    ref = jax.jit(jax.vmap(fixed(noise_type, stiff, 1, REFINEMENT)))
    truth = np.concatenate([np.asarray(ref(batch)[0]) for batch in keys])
    if not np.all(np.isfinite(truth)):
        raise RuntimeError("The fixed reference must remain finite.")

    state_based = jax.jit(jax.vmap(adaptive(noise_type, stiff, refinement=REFINEMENT)))

    def adapt(batch):
        return state_based(batch, batch, np.full(BATCH, END + 1), np.full(BATCH, -1))

    methods = [("adaptive", None, adapt)]
    for tamed in (False, True):
        for level in range(J + 1):
            width = 2 ** (J - level) * REFINEMENT
            method = jax.jit(
                jax.vmap(fixed(noise_type, stiff, width, REFINEMENT, tamed=tamed))
            )
            methods.append(("tamed fixed" if tamed else "fixed", level, method))

    outputs = [
        jax.block_until_ready([method(batch) for batch in keys])
        for _, _, method in methods
    ]
    elapsed = [[] for _ in methods]
    for rep in range(5):
        for i in np.roll(np.arange(len(methods)), rep):
            method = methods[i][2]
            start = perf_counter()
            jax.block_until_ready([method(batch) for batch in keys])
            elapsed[i].append(perf_counter() - start)

    for (name, level, _), measured, time in zip(methods, outputs, elapsed, strict=True):
        if level is None:
            present = np.concatenate([np.asarray(batch.state) for batch in measured])
            finite = np.concatenate(
                [np.asarray(batch.tick == END) for batch in measured]
            )
            useful = sum(int(batch.steps.sum()) for batch in measured)
            executed = sum(int(batch.steps.max()) * BATCH for batch in measured)
            backstops = sum(int(batch.backstops.sum()) for batch in measured)
        else:
            present = np.concatenate([np.asarray(batch[0]) for batch in measured])
            finite = np.concatenate([np.asarray(batch[2]) for batch in measured])
            useful = executed = PATHS * END // 2 ** (J - level)
            backstops = 0

        finite &= np.all(np.isfinite(present), axis=(1, 2))
        dif = np.fft.irfft(present[finite] - truth[finite], n=N, axis=-1)
        squared = LENGTH * np.mean(dif**2, axis=(1, 2))
        rms = np.sqrt(squared.mean()) if squared.size else None
        rse = (
            squared.std(ddof=1) / (2 * np.sqrt(squared.size) * rms**2)
            if rms and squared.size > 1
            else None
        )
        yield dict(
            noise=noise_type,
            stiff=stiff,
            method=name,
            level=level,
            paths=PATHS,
            failures=int((~finite).sum()),
            rms=None if rms is None else float(rms),
            rse=None if rse is None else float(rse),
            backstops=backstops,
            drift_evals=useful,
            controller_drift_evals=useful if level is None else 0,
            executed_step_lanes=executed,
            efficiency=useful / executed,
            median_s=float(np.median(time)),
            iqr_s=float(np.subtract(*np.quantile(time, [0.75, 0.25]))),
        )


def main():
    for noise in ("additive", "multiplicative"):
        for stiff in (False, True):
            for row in run_batch(noise, stiff):
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
