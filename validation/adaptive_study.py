"""Reproduce the adaptive-versus-fixed diagnostics in CPU float64."""

import argparse
import json
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from validation._adaptive import (
    END,
    H_MAX,
    LENGTH,
    J,
    N,
    adaptive,
    fixed,
    initial,
    stepper,
)
from validation._adaptive_gather import apply, coefficients, drift_and_choice, gathered

PATHS = 128
BATCH = 16
REFINEMENT = 4


def run_batch(noise_type, stiff, geometry=None):
    d, n = geometry or (1, N)
    paths, batch_size = (32, 4) if geometry else (PATHS, BATCH)
    seed = jax.random.key(551010 if geometry else 541010)
    if geometry:
        seed = jax.random.fold_in(seed, d)
    seed = jax.random.fold_in(seed, int(noise_type == "multiplicative"))
    seed = jax.random.fold_in(seed, int(stiff))
    keys = jax.vmap(lambda i: jax.random.fold_in(seed, i))(np.arange(paths)).reshape(
        -1, batch_size
    )
    ref = jax.jit(jax.vmap(fixed(noise_type, stiff, 1, REFINEMENT, d=d, n=n)))
    truth = np.concatenate([np.asarray(ref(batch)[0]) for batch in keys])
    if not np.all(np.isfinite(truth)):
        raise RuntimeError("The fixed reference must remain finite.")

    def batched(make):
        run = jax.jit(
            jax.vmap(make(noise_type, stiff, refinement=REFINEMENT, d=d, n=n))
        )

        def replay(batch):
            return run(
                batch, batch, np.full(batch_size, END + 1), np.full(batch_size, -1)
            )

        return replay

    methods = [("switch" if geometry else "adaptive", None, batched(adaptive))]
    if geometry:
        methods.insert(0, ("gather", None, batched(gathered)))
    for tamed in (False, True):
        for level in range(J + 1):
            width = 2 ** (J - level) * REFINEMENT
            method = jax.jit(
                jax.vmap(
                    fixed(noise_type, stiff, width, REFINEMENT, tamed=tamed, d=d, n=n)
                )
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
        actual = {}
        if level is None:
            if name == "gather":
                stats = [np.asarray(batch[1]) for batch in measured]
                measured = [batch[0] for batch in measured]
            present = np.concatenate([np.asarray(batch.state) for batch in measured])
            finite = np.concatenate(
                [np.asarray(batch.tick == END) for batch in measured]
            )
            useful = sum(int(batch.steps.sum()) for batch in measured)
            executed = sum(int(batch.steps.max()) * batch_size for batch in measured)
            if name == "gather":
                executed = sum(
                    int(batch.max(axis=0).sum()) * batch_size for batch in stats
                )
            backstops = sum(int(batch.backstops.sum()) for batch in measured)
            if geometry:
                actual = dict(
                    scheme_branch_lanes=executed * (J + 2 if name == "switch" else 1),
                    cubic_calls=executed * (J + 3 if name == "switch" else 1),
                    requested_fine_draws=(
                        paths * END * REFINEMENT
                        if name == "gather"
                        else executed * (2 ** (J + 1)) * REFINEMENT
                    ),
                )
        else:
            present = np.concatenate([np.asarray(batch[0]) for batch in measured])
            finite = np.concatenate([np.asarray(batch[2]) for batch in measured])
            useful = executed = paths * END // 2 ** (J - level)
            if geometry:
                actual = dict(
                    scheme_branch_lanes=executed,
                    cubic_calls=executed,
                    requested_fine_draws=paths * END * REFINEMENT,
                )
            backstops = 0

        axes = tuple(range(1, present.ndim))
        finite &= np.all(np.isfinite(present), axis=axes)
        dif = np.fft.irfftn(
            present[finite] - truth[finite], s=(n,) * d, axes=tuple(range(-d, 0))
        )
        squared = LENGTH**d * np.mean(dif**2, axis=axes)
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
            paths=paths,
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
            **(
                dict(
                    kind="rollout",
                    d=d,
                    n=n,
                    step_s=float(np.median(time)) / useful,
                    **actual,
                )
                if geometry
                else {}
            ),
        )


def one_step(noise, stiff, d, n):
    """Time the one-step map alone on identical states and supplied kicks."""
    u = initial(stiff, d, n)
    level, backstop, _, _ = drift_and_choice(u, 0, 0, d, n, stiff)
    table = coefficients(stiff, d, n)
    fixed_step = stepper(
        noise, stiff, H_MAX / 2 ** int(level), tamed=bool(backstop), d=d, n=n
    )
    batch = 4
    states = jnp.broadcast_to(u, (batch, *u.shape))
    keys = jax.random.split(jax.random.key(551011 + d), batch)
    kicks = jax.vmap(fixed_step.sample_increment)(keys)

    def advance(u, kick):
        j, tame, physical, cubic = drift_and_choice(u, 0, 0, d, n, stiff)
        return apply(u, kick, j, tame, physical, cubic, table, noise, d, n)

    methods = [jax.jit(jax.vmap(f)) for f in (fixed_step.step_with_increment, advance)]
    times = [[], []]
    for f in methods:
        jax.block_until_ready(f(states, kicks))
    for rep in range(5):
        for i in (0, 1) if rep % 2 == 0 else (1, 0):
            begin = perf_counter()
            for _ in range(30):
                jax.block_until_ready(methods[i](states, kicks))
            times[i].append((perf_counter() - begin) / (batch * 30))
    return dict(
        kind="one_step",
        d=d,
        n=n,
        noise=noise,
        stiff=stiff,
        level=int(level),
        fixed_s=float(np.median(times[0])),
        gather_s=float(np.median(times[1])),
        fixed_iqr_s=float(np.subtract(*np.quantile(times[0], [0.75, 0.25]))),
        gather_iqr_s=float(np.subtract(*np.quantile(times[1], [0.75, 0.25]))),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-two", action="store_true")
    args = parser.parse_args()
    for geometry in ((1, 256), (2, 64)) if args.phase_two else (None,):
        for noise in ("additive", "multiplicative"):
            for stiff in (False, True):
                for row in run_batch(noise, stiff, geometry):
                    print(json.dumps(row, allow_nan=False), flush=True)
                if geometry:
                    print(json.dumps(one_step(noise, stiff, *geometry)), flush=True)


if __name__ == "__main__":
    main()
