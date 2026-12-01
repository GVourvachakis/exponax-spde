"""Fixed-grid diagnostics with common reference paths and joint coarsening."""

import csv
import subprocess
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
from test_taylor_extension import CLASSES, LENGTH
from test_wagner_platen_order import HS, LEVELS, bootstrap_slopes, display, statistics

from exponax_spde.noise import Conservative, Matern, Modes

NAMES = (*CLASSES, "chen-stocbench")
METHODS = ("Taylor2", "Taylor4", "ETDRK2")


def _geometry(index):
    name = NAMES[index]
    d = (
        2
        if name in ("navier-stokes", "kolmogorov", "vector-burgers", "chen-stocbench")
        else 1
    )
    n, batch = (64, 8) if name == "chen-stocbench" else (16, 32)
    sigma, amplitude = (1, 0) if name == "chen-stocbench" else (0.35, 0.1)
    return d, n, batch, sigma, amplitude


def _case(index):
    name = NAMES[index]
    d, n, batch, sigma, amplitude = _geometry(index)
    options = {
        "navier-stokes": {"diffusivity": 0.05, "drag": -0.1},
        "kolmogorov": {
            "diffusivity": 0.05,
            "drag": -0.1,
            "injection_mode": 2,
            "injection_scale": 0.1,
        },
        "cahn-hilliard": {"diffusivity": 0.05, "gamma": 0.1},
        "swift-hohenberg": {"reactivity": 0.2},
        "vector-burgers": {"diffusivity": 0.15, "convection_scale": 0.5},
        "height-ks": {
            "second_order_scale": 0.1,
            "fourth_order_scale": 0.1,
            "gradient_norm_scale": 0.5,
        },
        "chen-stocbench": {"diffusivity": 0.001, "drag": -0.1},
    }[name]
    spectrum = Matern(4)
    if name == "cahn-hilliard":
        spectrum = Conservative(spectrum)
    elif name == "vector-burgers":
        spectrum = Matern(7)
    elif name == "chen-stocbench":
        spectrum = Modes(
            [(6, 0), (7, 0), (5, 5), (8, 8)], [LENGTH**2 / 2] * 4, reflect=False
        )
    fraction = 2 / 3 if name == "chen-stocbench" else 0.5
    cls = CLASSES["navier-stokes" if name == "chen-stocbench" else name]

    def model(level, scheme="etdrk_taylor", order=4):
        return cls(
            d,
            LENGTH,
            n,
            2.0**-level,
            sigma=sigma,
            noise_spectrum=spectrum,
            dealiasing_fraction=fraction,
            scheme=scheme,
            order=order,
            **options,
        )

    x = jnp.arange(n) * (LENGTH / n)
    parts = jnp.stack(jnp.meshgrid(*([amplitude * jnp.cos(x)] * d), indexing="ij"))
    initial = parts if name == "vector-burgers" else parts.mean(axis=0, keepdims=True)
    if name == "chen-stocbench":
        initial = jnp.zeros_like(initial)
    return model, n, d, batch, ex.fft(initial, num_spatial_dims=d)


@lru_cache(maxsize=2)
def _run(index):
    model, n, d, batch, initial = _case(index)
    fine, block = model(11), model(7)
    start = jnp.broadcast_to(initial, (batch, *initial.shape))
    zero = jax.tree.map(
        lambda leaf: jnp.zeros((batch, *leaf.shape), leaf.dtype),
        fine.sample_increment(jax.random.key(0)),
    )
    advance = jax.vmap(fine.step_with_increment)
    block_coarsen = jax.vmap(fine.coarsen_increments, in_axes=1)
    append_block = jax.vmap(block.coarsen_increments, in_axes=1)
    candidates = [
        tuple(
            jax.vmap(step.step_with_increment)
            for step in (model(level, order=2), model(level), model(level, "etdrk", 2))
        )
        for level in LEVELS
    ]
    spins = tuple((start, start, start) for _ in LEVELS)

    def simulate(keys):
        def do_block(carry, index):
            reference, states, pending = carry

            def fine_step(state, offset):
                subkeys = jax.vmap(
                    lambda key: jax.random.fold_in(key, 16 * index + offset)
                )(keys)
                draw = jax.vmap(fine.sample_increment)(subkeys)
                return advance(state, draw), draw

            ref, draws = jax.lax.scan(fine_step, reference, jnp.arange(16))
            kick = block_coarsen(draws)
            next_states, next_pending = [], []
            for level, old, partial, steppers in zip(
                LEVELS, states, pending, candidates, strict=True
            ):
                complete = append_block(
                    jax.tree.map(lambda a, b: jnp.stack((a, b)), partial, kick)
                )
                stride = 2 ** (7 - level)

                def update(operand, steppers=steppers):
                    prev, draw = operand
                    return (
                        steppers[0](prev[0], draw),
                        steppers[1](prev[1], draw),
                        steppers[2](prev[2], draw.convolution),
                    ), zero

                ready, remainder = jax.lax.cond(
                    (index + 1) % stride == 0,
                    update,
                    lambda pair: pair,
                    (old, complete),
                )
                next_states.append(ready)
                next_pending.append(remainder)
            return (ref, tuple(next_states), tuple(next_pending)), None

        (reference, estimates, _), _ = jax.lax.scan(
            do_block, (start, spins, (zero,) * len(LEVELS)), jnp.arange(128)
        )
        weights = jnp.full(n // 2 + 1, 2).at[0].set(1).at[-1].set(1)
        fields = jnp.stack([jnp.stack(row) for row in estimates])
        squared = weights * jnp.abs(fields - reference) ** 2 * LENGTH**d / n ** (2 * d)
        return squared.sum(axis=tuple(range(-d - 1, 0)))

    return jax.jit(simulate), batch


def extension_diagnostic(index):
    """Report L² terminal errors using raw-rFFT Parseval factor L^d/N^(2d)."""
    solve, batch = _run(index)
    key = jax.random.fold_in(jax.random.key(4703), index)
    keys = jax.random.split(key, 1024).reshape(-1, batch)
    squared = np.concatenate([np.asarray(solve(chunk)) for chunk in keys], axis=-1)
    return report_diagnostic(index, squared)


def report_diagnostic(index, squared):
    d, n, _, sigma, amplitude = _geometry(index)
    rows = []
    for name, row in zip(METHODS, squared.transpose(1, 0, 2), strict=True):
        finite = np.isfinite(row).all(axis=1)
        if not finite.all():
            print(f"{NAMES[index]} {name} DIAGNOSTIC: finite levels {finite.tolist()}")
            continue
        rms, rse = statistics(row)
        slope = np.polyfit(np.log(HS), np.log(rms), 1)[0]
        fit, adjacent = bootstrap_slopes(row, seed=4704)
        fitted_ci = np.quantile(fit, [0.005, 0.995])
        local = np.diff(np.log(rms)) / np.diff(np.log(HS))
        intervals = np.quantile(adjacent, [0.005, 0.995], axis=0).T
        print(
            f"{NAMES[index]} {name} DIAGNOSTIC p={slope:.9g} "
            f"99% CI [{display(fitted_ci)}]; "
            f"RMS [{display(rms)}]; RSE [{display(rse)}]; "
            f"local [{display(local)}] 99% intervals [{display(intervals)}]"
        )
        for i, h in enumerate(HS):
            rows.append(
                {
                    "case": NAMES[index],
                    "method": name,
                    "d": d,
                    "N": n,
                    "sigma": sigma,
                    "initial_amplitude": amplitude,
                    "trajectory_seed": 4703,
                    "case_fold": index,
                    "bootstrap_seed": 4704,
                    "paths": row.shape[1],
                    "h": float(h),
                    "rms": float(rms[i]),
                    "rse": float(rse[i]),
                    "fitted_slope": float(slope),
                    "fitted_ci_low": float(fitted_ci[0]),
                    "fitted_ci_high": float(fitted_ci[1]),
                    "local_slope_to_next": float(local[i]) if i < len(local) else "",
                    "local_ci_low": float(intervals[i, 0]) if i < len(local) else "",
                    "local_ci_high": float(intervals[i, 1]) if i < len(local) else "",
                }
            )
    return rows


def write_summary(path, case, rows):
    if len(rows) != len(METHODS) * len(HS):
        raise RuntimeError(f"Incomplete diagnostic for {case}; summary left intact.")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    updated = [{"commit": commit, **row} for row in rows]
    if path.exists():
        with path.open(newline="") as stream:
            updated.extend(row for row in csv.DictReader(stream) if row["case"] != case)
    updated.sort(
        key=lambda row: (
            NAMES.index(row["case"]),
            METHODS.index(row["method"]),
            -float(row["h"]),
        )
    )
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=updated[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(updated)
    temporary.replace(path)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=NAMES)
    parser.add_argument(
        "--output", type=Path, default=Path("validation/periodic_taylor_study.csv")
    )
    args = parser.parse_args()
    write_summary(args.output, args.case, extension_diagnostic(NAMES.index(args.case)))
