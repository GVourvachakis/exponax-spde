"""Measure validation-only adaptive direct draws and compare endpoint moments."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from validation._adaptive import (
    END,
    H_MAX,
    fixed,
    initial,
    record,
    start_replay,
    stepper,
)
from validation._adaptive_direct import direct
from validation._adaptive_gather import gathered

PATHS, BATCH, REFINEMENT = 32, 4, 4


def fixed_direct(noise, stiff, level, tamed, d, n):
    method = stepper(noise, stiff, H_MAX / 2**level, tamed=tamed, d=d, n=n)
    state = initial(stiff, d, n)

    def run(key):
        def advance(r):
            new = method.step_with_increment(
                r.state, method.sample_increment(jax.random.fold_in(key, r.steps))
            )
            return record(r, new, level, False, -1)

        return jax.lax.while_loop(
            lambda r: (r.tick < END) & jnp.all(jnp.isfinite(r.state)),
            advance,
            start_replay(state),
        )

    return run


def keys(seed, d, noise, stiff):
    key = jax.random.key(seed)
    for token in (d, int(noise == "multiplicative"), int(stiff)):
        key = jax.random.fold_in(key, token)
    return jax.vmap(lambda i: jax.random.fold_in(key, i))(jnp.arange(PATHS)).reshape(
        -1, BATCH
    )


def moment_samples(states, d, n):
    u = np.fft.irfftn(states, s=(n,) * d, axes=tuple(range(-d, 0)))
    axes = tuple(range(1, u.ndim))
    return np.column_stack((np.mean(u**2, axis=axes), np.mean(u**4, axis=axes)))


def moments(name, states, finite, d, n, references):
    estimates = moment_samples(states[finite], d, n)
    result = dict(kind="moments", method=name, failures=int((~finite).sum()))
    if len(estimates) < 2:
        return result
    mean = estimates.mean(0)
    se = estimates.std(0, ddof=1) / np.sqrt(len(estimates))
    result.update(mean=mean.tolist(), se=se.tolist())
    for other, values in references.items():
        if len(values) < 2:
            continue
        delta = mean - values.mean(0)
        combined_se = np.hypot(se, values.std(0, ddof=1) / np.sqrt(len(values)))
        result[f"minus_{other}"] = dict(delta=delta.tolist(), se=combined_se.tolist())
    return result


def study(d, n, noise, stiff, archive):
    archived = [
        row
        for line in archive.read_text().splitlines()
        if (row := json.loads(line)).get("kind") == "rollout"
        and row["d"] == d
        and row["noise"] == noise
        and row["stiff"] == stiff
    ]
    baseline = next(row for row in archived if row["method"] == "gather")
    cases = {
        label: min(
            (
                row
                for row in archived
                if row["method"] == label
                and not row["failures"]
                and row["rms"] <= baseline["rms"]
            ),
            key=lambda row: row["level"],
        )
        for label in ("fixed", "tamed fixed")
    }
    methods = {
        name: jax.jit(jax.vmap(direct(noise, stiff, computed=computed, d=d, n=n)))
        for name, computed in (("gather", False), ("compute", True))
    }
    for name, row in cases.items():
        run = jax.jit(
            jax.vmap(
                fixed_direct(noise, stiff, row["level"], name == "tamed fixed", d, n)
            )
        )
        methods[name] = lambda batch, run=run: (run(batch), None)
    batches = keys(572300, d, noise, stiff)
    outputs = {
        name: jax.block_until_ready([run(batch) for batch in batches])
        for name, run in methods.items()
    }
    names = list(methods)
    times = {name: [] for name in names}
    for rep in range(5):
        for name in names[rep % len(names) :] + names[: rep % len(names)]:
            start = perf_counter()
            jax.block_until_ready([methods[name](batch) for batch in batches])
            times[name].append(perf_counter() - start)

    for name in names:
        rows = [r for r, _ in outputs[name]]
        useful = sum(int(r.steps.sum()) for r in rows)
        executed = sum(int(r.steps.max()) * BATCH for r in rows)
        failures = sum(int((r.tick != END).sum()) for r in rows)
        old = cases.get(name, baseline)
        yield dict(
            kind="timing",
            method=name,
            level=old["level"],
            rms=old["rms"],
            failures=failures,
            steps=useful,
            step_lanes=executed,
            efficiency=useful / executed,
            backstops=sum(int(r.backstops.sum()) for r in rows),
            median=float(np.median(times[name])),
            iqr=float(np.subtract(*np.quantile(times[name], (0.75, 0.25)))),
        )

    coupled = jax.jit(jax.vmap(gathered(noise, stiff, refinement=REFINEMENT, d=d, n=n)))
    fine = jax.jit(jax.vmap(fixed(noise, stiff, 1, REFINEMENT, d=d, n=n)))
    ref_keys = keys(572301, d, noise, stiff)
    replay = [
        coupled(batch, batch, jnp.full((BATCH,), END + 1), jnp.full((BATCH,), -1))[0]
        for batch in ref_keys
    ]
    reference = [fine(batch) for batch in ref_keys]
    comparisons = dict(
        coupled=(
            np.concatenate([r.state for r in replay]),
            np.concatenate([r.tick == END for r in replay]),
        ),
        fine=(
            np.concatenate([r[0] for r in reference]),
            np.concatenate([r[2] for r in reference]),
        ),
    )
    ref_moments = {
        name: moment_samples(states[finite], d, n)
        for name, (states, finite) in comparisons.items()
    }
    for name in ("gather", "compute"):
        rows = [r for r, _ in outputs[name]]
        yield moments(
            name,
            np.concatenate([r.state for r in rows]),
            np.concatenate([r.tick == END for r in rows]),
            d,
            n,
            ref_moments,
        )
    for name, (states, finite) in comparisons.items():
        yield moments(name, states, finite, d, n, {})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension", type=int, choices=(1, 2))
    parser.add_argument(
        "--archive", type=Path, required=True, help="Prior coupled RMS rows"
    )
    args = parser.parse_args()
    for d, n in ((1, 256), (2, 64)):
        if args.dimension is not None and d != args.dimension:
            continue
        for noise in ("additive", "multiplicative"):
            for stiff in (False, True):
                for row in study(d, n, noise, stiff, args.archive):
                    print(
                        json.dumps(dict(d=d, n=n, noise=noise, stiff=stiff, **row)),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
