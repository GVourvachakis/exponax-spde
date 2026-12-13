"""Run #190b Stage B with the reviewed fixture, seeds and observation sets."""

import argparse
import json
import math
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import jax
import numpy as np

import exponax_spde
from validation._sh_gl_coupling import EPSILONS, LENGTH, fixture, integrated_exponential
from validation.collect_test_evidence import verify_checkout_installation
from validation.sh_gl_pilot import CONTROLS, coupled_statistics

PATHS = 1024
BATCH = 32
BOOTSTRAP_ROUNDS = 20_000
BOOTSTRAP_BATCH = 250
SEED = 104190301
BOOTSTRAP_SEED = 104190302


class GateFailure(RuntimeError):
    """A registered production gate failed."""


def checked_provenance(s0_path):
    root = Path(__file__).resolve().parents[1]
    verify_checkout_installation(root, exponax_spde.__file__)
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise ValueError("The registered run requires CPU float64.")

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(root), *args], text=True
        ).strip()

    if git("status", "--porcelain"):
        raise ValueError("Use a clean checkout for the registered run.")
    commit, tree = git("rev-parse", "HEAD", "HEAD:exponax_spde").splitlines()
    s0 = json.loads(s0_path.read_text())
    s0_commit = s0["provenance"].split("`")[1]
    rows = s0["rows"]
    if len(rows) != len(EPSILONS) or any(row[2] != "PASS" for row in rows):
        raise ValueError("Production requires passing results for all four S0 rungs.")
    if git(
        "diff",
        "--name-only",
        s0_commit,
        commit,
        "--",
        "exponax_spde",
        "tests/test_stochastic/test_sh_gl_coupling.py",
        "validation/_sh_gl_coupling.py",
    ):
        raise ValueError("The executable S0 gate differs from the checked tree.")
    packages = (
        "jax",
        "jaxlib",
        "numpy",
        "exponax",
        "exponax-spde",
        "equinox",
        "physverify",
    )
    versions = ", ".join(f"{p} {version(p)}" for p in packages)
    return (
        f"Executed commit `{commit}` · executed library tree `{tree}` · "
        f"library clean · Python {platform.python_version()}, {versions} · "
        "CPU, x64 enabled."
    )


def draw(index, control=None):
    s2, r2, swift, amplitude = coupled_statistics(
        index, control, seed=SEED, paths=PATHS, batch_size=BATCH, wide_amplitude=True
    )
    if not all(np.isfinite(values).all() for values in (s2, r2, swift, amplitude)):
        raise GateFailure(
            f"Nonfinite path statistics at ε={EPSILONS[index]}, {control}"
        )
    return s2, r2, swift, amplitude


def rms(squared):
    return float(np.sqrt(np.mean(squared)))


def ladder_slope(values):
    log_epsilon = np.log(np.array(EPSILONS[1:]))
    centered = log_epsilon - log_epsilon.mean()
    return np.log(values[..., 1:]) @ (centered / (centered @ centered))


def bootstrap_rms(rng, squared):
    """Independent whole-path resamples by epsilon without storing all indices."""
    result = []
    for rung in squared.T:
        parts = []
        for _ in range(BOOTSTRAP_ROUNDS // BOOTSTRAP_BATCH):
            indices = rng.integers(PATHS, size=(BOOTSTRAP_BATCH, PATHS))
            parts.append(np.sqrt(rung[indices].mean(axis=1)))
        result.append(np.concatenate(parts))
    return np.stack(result, axis=-1)


def paired_changes(rng, baseline, controls):
    """Use one resampled path list for all comparisons at the smallest ε."""
    pairs = np.column_stack([baseline, *controls.values()])
    batches = []
    for _ in range(BOOTSTRAP_ROUNDS // BOOTSTRAP_BATCH):
        indices = rng.integers(PATHS, size=(BOOTSTRAP_BATCH, PATHS))
        means = pairs[indices].mean(axis=1)
        batches.append(np.sqrt(means[:, 1:] / means[:, :1]) - 1)
    intervals = np.quantile(np.concatenate(batches), [0.005, 0.995], axis=0).T
    return dict(zip(controls, intervals.tolist(), strict=True))


def band_diagnostic(index, baseline, refined):
    """At T₀ extra circular GL modes contribute twice their complex power."""
    s2, r2 = baseline[:2]
    refined_s2, refined_r2 = refined[:2]
    n = fixture(EPSILONS[index]).carrier
    modes = np.r_[np.arange(-4 * n, -2 * n), np.arange(2 * n, 4 * n)]
    tail_variance = float(
        2 / LENGTH * integrated_exponential(2 * (1 - modes**2), 1).sum()
    )
    return {
        "epsilon": EPSILONS[index],
        "s2": rms(refined_s2[:, 0]),
        "r2": rms(refined_r2[:, 0]),
        "s2_change": rms(refined_s2[:, 0]) / rms(s2[:, 0]) - 1,
        "r2_change": rms(refined_r2[:, 0]) / rms(r2[:, 0]) - 1,
        "tail_variance": tail_variance,
        "predicted_r2_change": math.sqrt(1 + tail_variance / np.mean(r2[:, 0])) - 1,
    }


def evaluate(result):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    baselines = []
    result["ladder"] = []
    for i, epsilon in enumerate(EPSILONS):
        baseline = draw(i)
        s2, r2, sh, gl = baseline
        # The baseline supports both views on exactly the same observation set.
        np.testing.assert_array_equal(s2[:, 0], s2[:, 1])
        np.testing.assert_array_equal(r2[:, 0], r2[:, 1])
        square = s2[:, 0]
        rse = float(square.std(ddof=1) / (2 * math.sqrt(PATHS) * square.mean()))
        row = dict(
            epsilon=epsilon,
            s2=rms(square),
            r2=rms(r2[:, 0]),
            s2_rse=rse,
            sh_power=sh.mean(axis=0).tolist(),
            gl_power=gl.mean(axis=0).tolist(),
        )
        result["ladder"].append(row)
        baselines.append(baseline)
        print("Baseline", json.dumps(row), flush=True)
        if rse > 0.04:
            raise GateFailure(f"Observed S₂ relative SE exceeded 4% at ε={epsilon}.")

    boot = bootstrap_rms(rng, np.column_stack([item[0][:, 0] for item in baselines]))
    central = np.array([row["s2"] for row in result["ladder"]])
    ratios = central[1:] / central[:-1]
    upper = np.quantile(boot[:, 1:] / boot[:, :-1], 1 - 0.01 / 3, axis=0)
    result["m1"] = [dict(ratio=r, upper=u) for r, u in zip(ratios, upper, strict=True)]
    print("M1", json.dumps(result["m1"]), flush=True)
    if np.any(upper >= 1):
        raise GateFailure("M1 one-sided upper bound reached or exceeded 1.")
    result["m2"] = dict(
        slope=float(ladder_slope(central)),
        lower=float(np.quantile(ladder_slope(boot), 0.01)),
    )
    result["r2_slope"] = float(
        ladder_slope(np.array([row["r2"] for row in result["ladder"]]))
    )
    print("M2", json.dumps(result["m2"]), flush=True)
    if result["m2"]["lower"] < 0.25:
        raise GateFailure("M2 one-sided slope lower bound was below 0.25.")

    smallest = len(EPSILONS) - 1
    base_s2, base_r2 = baselines[smallest][:2]
    refinements = {}
    result["n1"] = {}
    for control in CONTROLS:
        refined = draw(smallest, control)
        refinements[control] = refined
        s2, r2 = refined[:2]
        row = {
            "fixed_s2": rms(s2[:, 1]),
            "fixed_change": rms(s2[:, 1]) / rms(base_s2[:, 0]) - 1,
            "full_s2": rms(s2[:, 0]),
            "full_change": rms(s2[:, 0]) / rms(base_s2[:, 0]) - 1,
            "full_r2_change": rms(r2[:, 0]) / rms(base_r2[:, 0]) - 1,
        }
        result["n1"][control] = row
        print("N1", control, json.dumps(row), flush=True)
        if abs(row["fixed_change"]) > 0.05:
            raise GateFailure(
                f"N1 fixed observation S₂ changed by more than 5%: {control}"
            )
    intervals = paired_changes(
        rng, base_s2[:, 0], {name: data[0][:, 1] for name, data in refinements.items()}
    )
    for name, interval in intervals.items():
        result["n1"][name]["fixed_interval"] = interval

    result["gl_bands"] = []
    for index, baseline in enumerate(baselines):
        refined = (
            refinements["double-gl-grid"]
            if index == smallest
            else draw(index, "double-gl-grid")
        )
        row = band_diagnostic(index, baseline, refined)
        result["gl_bands"].append(row)
        print("GL band", json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("s0_results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("The run destination already exists.")
    result = {
        "provenance": checked_provenance(args.s0_results),
        "paths": PATHS,
        "seed": SEED,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_rounds": BOOTSTRAP_ROUNDS,
    }
    try:
        evaluate(result)
    except GateFailure as exc:
        result.update(status="FAIL, specification error", reason=str(exc))
        raise
    else:
        result["status"] = "PASS"
    finally:
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
