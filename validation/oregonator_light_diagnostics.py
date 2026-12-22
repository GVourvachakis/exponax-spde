"""Registered #221 D1/D2 studies, retaining only per-path summaries."""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import binomtest

import exponax_spde as spde
from validation.oregonator_light_calibration import LENGTH, PROBES, N

TAU, WEIGHTS = 0.25, (0.01, 0.02, 0.01)
SIZES = (64, 128, 256, 512, 2048)
LEVELS = (0.03228, 0.03365, 0.03503, 0.03640)
SEEDS = {
    1: (221160201, 221160202, 221160203, 221160204),
    2: (221160211, 221160212, 221160213, 221160214),
}
PILOT, BOOTSTRAPS, CAP = 1024, 2000, 8192
CHUNK = {1: 32, 2: 16}


def _steady_start(stepper, bump=False):
    x = jnp.arange(stepper.num_points) * stepper.domain_extent / stepper.num_points
    equilibrium = stepper.equilibrium[0]
    if bump:
        distance = (x - 12 + LENGTH / 2) % LENGTH - LENGTH / 2
        return jnp.stack(
            (
                equilibrium + 0.9 * jnp.exp(-(distance**2) / (2 * 0.8**2)),
                jnp.full_like(x, equilibrium),
            )
        )
    return jnp.stack(
        (equilibrium + 0.0002 * jnp.cos(x), jnp.full_like(x, equilibrium - 0.0001))
    )


def _d1():
    n, mean = 16, 0.002
    light = spde.OregonatorLightProcess(correlation_time=TAU, mode_variances=WEIGHTS)
    steppers = [
        spde.StochasticOregonator(
            1,
            2 * np.pi,
            n,
            1 / count,
            epsilon=0.1,
            f=3,
            q=0.002,
            diffusivity=(1, 1),
            phi=mean,
            order=2,
            dealiasing_fraction=0.5,
            sigma=(0, 0),
        )
        for count in SIZES
    ]
    initial = _steady_start(steppers[-1])

    def path(key):
        start = light.stationary_state(key=jax.random.fold_in(key, 0))
        light_key, chemistry_key = (
            jax.random.fold_in(key, 1),
            jax.random.fold_in(key, 2),
        )

        def advance(z, i):
            return light.advance(z, 1 / 2048, key=jax.random.fold_in(light_key, i)), z

        _, coordinates = jax.lax.scan(advance, start, jnp.arange(2048))

        def solve(stepper, count):
            fields = jax.lax.map(
                lambda z: light.field(z, mean=mean, num_points=n),
                coordinates[:: 2048 // count],
            )

            def step(u, inputs):
                i, field = inputs
                u = stepper.step_with_light(
                    u, field, key=jax.random.fold_in(chemistry_key, i)
                )
                return u, None

            return jax.lax.scan(step, initial, (jnp.arange(count), fields))[0]

        terminals = jnp.stack(
            [
                solve(stepper, count)
                for stepper, count in zip(steppers, SIZES, strict=True)
            ]
        )
        finite = jnp.all(jnp.isfinite(terminals), axis=(1, 2))
        mse = jnp.mean((terminals[:-1] - terminals[-1]) ** 2, axis=(1, 2))
        return jnp.concatenate((mse, finite))

    return jax.jit(jax.vmap(path))


def _d2():
    light = spde.OregonatorLightProcess(correlation_time=TAU, mode_variances=WEIGHTS)
    steppers = [
        spde.StochasticOregonator(
            1,
            LENGTH,
            N,
            1 / 800,
            epsilon=0.05,
            f=2.5,
            q=0.002,
            phi=mean,
            diffusivity=(1, 0),
            sigma=(0, 0),
            order=2,
            dealiasing_fraction=0.5,
        )
        for mean in LEVELS
    ]
    initial = jnp.stack([_steady_start(stepper, bump=True) for stepper in steppers])
    i_probe = jnp.array(PROBES)
    means = jnp.array(LEVELS)
    dt = 1 / 800

    def path(key):
        z = light.stationary_state(key=jax.random.fold_in(key, 0))
        light_key, chemistry_key = (
            jax.random.fold_in(key, 1),
            jax.random.fold_in(key, 2),
        )

        def advance(carry, i):
            u, z, times, valid = carry
            unit_light = light.field(z, mean=1.0, num_points=N)
            subkey = jax.random.fold_in(chemistry_key, i)
            updated = jnp.stack(
                [
                    stepper.step_with_light(u[j], means[j] * unit_light, key=subkey)
                    for j, stepper in enumerate(steppers)
                ]
            )
            z = light.advance(z, dt, key=jax.random.fold_in(light_key, i))
            old, new = u[:, 0, i_probe], updated[:, 0, i_probe]
            crosses = (old < 0.2) & (new >= 0.2)
            fraction = (0.2 - old) / jnp.where(crosses, new - old, 1.0)
            times = jnp.where(jnp.isinf(times) & crosses, dt * (i + fraction), times)
            return (
                updated,
                z,
                times,
                valid & jnp.all(jnp.isfinite(updated), axis=(1, 2)),
            ), None

        (_, _, times, valid), _ = jax.lax.scan(
            advance,
            (initial, z, jnp.full((4, 2), jnp.inf), jnp.ones((4,), dtype=bool)),
            jnp.arange(8000),
        )
        success = valid & jnp.isfinite(times[:, 1]) & (times[:, 0] < times[:, 1])
        speed = jnp.where(success, 6 / (times[:, 1] - times[:, 0]), 0.0)
        return jnp.concatenate((success, speed, valid))

    return jax.jit(jax.vmap(path))


def _sample(batch, seed, size, chunk, timeout, output):
    root = jax.random.key(seed)
    completed = []
    stopped = False
    for start in range(0, size, chunk):
        if time.process_time() >= timeout:
            stopped = True
            break
        keys = jax.vmap(lambda i: jax.random.fold_in(root, i))(
            jnp.arange(start, min(size, start + chunk))
        )
        completed.append(np.asarray(batch(keys)))
        if start % 256 == 0:
            print(f"seed {seed}: {start + len(completed[-1])}/{size}", flush=True)
    data = np.concatenate(completed) if completed else np.empty((0, 0))
    np.save(output, data, allow_pickle=False)
    return data, stopped


def _d1_stats(data, seed, confidence=0.99):
    finite = data[:, 4:].all(axis=1)
    original = data[finite, :4]
    only = len(original)
    if not only:
        return {
            "paths": len(data),
            "valid": 0,
            "pole_failures": (1 - data[:, 4:]).sum(axis=0).tolist(),
            "unresolved": True,
        }, None
    rng = np.random.default_rng(seed)
    means = original.mean(axis=0)
    error = original.std(axis=0, ddof=1) / np.sqrt(only) / (2 * np.sqrt(means))
    boots = np.empty((BOOTSTRAPS, 4))
    cv = np.empty_like(boots)
    for i in range(BOOTSTRAPS):
        x = original[rng.integers(only, size=only)]
        m = x.mean(axis=0)
        boots[i] = np.sqrt(m)
        cv[i] = x.std(axis=0, ddof=1) / m / 2
    reg = np.log(1 / np.asarray(SIZES[1:4]))
    reg -= reg.mean()
    slope = float(np.log(np.sqrt(means[1:])) @ reg / (reg @ reg))
    slopes = np.log(boots[:, 1:]) @ reg / (reg @ reg)
    lo, hi = np.quantile(slopes, [(1 - confidence) / 2, (1 + confidence) / 2])
    rse = error / np.sqrt(means)
    size = np.ceil(
        (np.quantile(cv, 0.95, axis=0) / 0.025) ** 2 * len(data) / only
    ).astype(int)
    return {
        "paths": len(data),
        "valid": only,
        "pole_failures": (1 - data[:, 4:]).sum(axis=0).tolist(),
        "rms": np.sqrt(means).tolist(),
        "se": error.tolist(),
        "rse": rse.tolist(),
        "slope": slope,
        "slope_interval": [lo, hi],
        "flag": bool(hi < 0.8 or lo > 1.2),
        "cv95": np.quantile(cv, 0.95, axis=0).tolist(),
        "planned_sizes": size.tolist(),
    }, int(size.max())


def _d2_stats(data, seed):
    successes = data[:, :4]
    speed = data[:, 4:8]
    valid = data[:, 8:]
    n = len(data)
    rng = np.random.default_rng(seed)
    count = successes.sum(axis=0)
    probability = count / n
    avg = np.divide(speed.sum(axis=0), count, out=np.full(4, np.nan), where=count > 0)
    errors = np.sqrt(probability * (1 - probability) / n)
    conditional_se = np.full(4, np.nan)
    for j in range(4):
        if count[j] > 1:
            conditional_se[j] = speed[successes[:, j].astype(bool), j].std(
                ddof=1
            ) / np.sqrt(count[j])
    boots = np.full((BOOTSTRAPS, 4), np.nan)
    cvs = np.full_like(boots, np.inf)
    for i in range(BOOTSTRAPS):
        index = rng.integers(n, size=n)
        s, x = successes[index], speed[index]
        totals = s.sum(axis=0)
        m = np.divide(x.sum(axis=0), totals, out=np.full(4, np.nan), where=totals > 0)
        boots[i] = m
        enough = totals > 1
        influence = x[:, enough] - s[:, enough] * m[enough]
        cvs[i, enough] = (
            influence.std(axis=0, ddof=1) / (totals[enough] / n) / np.abs(m[enough])
        )
    # Use an order statistic so unresolved bootstrap resamples stay infinite.
    cv95 = np.sort(cvs, axis=0)[int(np.ceil(0.95 * BOOTSTRAPS)) - 1]
    cv_binomial = np.sqrt(
        np.divide(
            1 - probability, probability, out=np.full(4, np.inf), where=probability > 0
        )
    )
    sizes = np.ceil((np.maximum(cv95, cv_binomial) / 0.025) ** 2)
    target = int(sizes.max()) if np.isfinite(sizes).all() else None
    summaries = []
    for j, mean in enumerate(LEVELS):
        interval = binomtest(int(count[j]), n).proportion_ci(
            confidence_level=0.99, method="exact"
        )
        values = boots[np.isfinite(boots[:, j]), j]
        speed_interval = (
            np.quantile(values, [0.005, 0.995]).tolist() if len(values) else None
        )
        summaries.append(
            {
                "mean": mean,
                "paths": n,
                "crossings": int(count[j]),
                "pole_failures": int(n - valid[:, j].sum()),
                "probability": probability[j],
                "binomial_se": errors[j],
                "binomial_interval": [interval.low, interval.high],
                "probability_rse": errors[j] / probability[j]
                if probability[j] > 0
                else None,
                "conditional_speed": avg[j] if count[j] > 0 else None,
                "speed_interval": speed_interval,
                "speed_se": conditional_se[j] if count[j] > 1 else None,
                "speed_rse": conditional_se[j] / avg[j] if count[j] > 1 else None,
                "speed_cv95": cv95[j] if np.isfinite(cv95[j]) else None,
                "probability_cv": cv_binomial[j]
                if np.isfinite(cv_binomial[j])
                else None,
                "planned_paths": int(sizes[j]) if np.isfinite(sizes[j]) else None,
            }
        )
    brackets = [
        [LEVELS[i], LEVELS[i + 1]]
        for i in range(3)
        if (probability[i] - 0.5) * (probability[i + 1] - 0.5) <= 0
    ]
    return {
        "paths": n,
        "levels": summaries,
        "half_probability_brackets": brackets,
    }, target


def run(study, output, worker_hours):
    output.mkdir(parents=True, exist_ok=True)
    sample = (_d1 if study == 1 else _d2)()
    stats = _d1_stats if study == 1 else _d2_stats
    seed, boot, fresh, fresh_boot = SEEDS[study]
    budget = time.process_time() + 3600 * worker_hours
    summary = {}
    needed = None
    start = time.monotonic()
    cpu = time.process_time()
    for phase in ("pilot", "evaluation"):
        if phase == "pilot":
            n, key, bootstrap = PILOT, seed, boot
        else:
            n, key, bootstrap = (
                min(CAP, 256 * max(1, (needed + 255) // 256))
                if needed is not None
                else CAP,
                fresh,
                fresh_boot,
            )
        data, stopped = _sample(
            sample, key, n, CHUNK[study], budget, output / f"d{study}-{phase}.npy"
        )
        row, planned = stats(data, bootstrap) if len(data) else ({"paths": 0}, None)
        summary[phase] = dict(row, requested=n, stopped=stopped)
        if phase == "pilot":
            needed = planned
            summary["planned_before_cap"] = needed
        summary["elapsed_seconds"] = time.monotonic() - start
        summary["cpu_seconds"] = time.process_time() - cpu
        summary["unresolved_sizing"] = needed is None or needed > CAP
        (output / f"d{study}.json").write_text(json.dumps(summary, indent=2))
        if stopped:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=int, choices=(1, 2))
    parser.add_argument("output", type=Path)
    parser.add_argument("--worker-hours", type=float, required=True)
    args = parser.parse_args()
    if not jax.config.jax_enable_x64:
        raise RuntimeError("The registered studies require float64.")
    run(args.study, args.output, args.worker_hours)
