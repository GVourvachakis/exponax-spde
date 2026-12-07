"""Summarise the locked build's notebook timings, including old stable logs."""

import argparse
import re
from pathlib import Path

NOTEBOOK_CLASSES = {
    "quickstart": "quick",
    "exact_diffusion": "quick",
    "gray_scott_covariance": "standard",
    "fisher_kpp_front": "quick",
    "brusselator_modes": "standard",
    "swift_hohenberg_onset": "quick",
    "two_dimensional_turbulence": "standard",
    "ks_roughening": "long",
    "cahn_hilliard_cook_nucleation": "long",
    "validate_stochastic_allen_cahn": "long",
}
CLASS_SECONDS = {"quick": 30, "standard": 120, "long": 600}
SMOKE_SECONDS = {
    "quickstart": 30,
    "exact_diffusion": 30,
    "gray_scott_covariance": 30,
    "fisher_kpp_front": 30,
    "brusselator_modes": 30,
    "swift_hohenberg_onset": 30,
    "two_dimensional_turbulence": 120,
    "ks_roughening": 30,
    "cahn_hilliard_cook_nucleation": 60,
    "validate_stochastic_allen_cahn": 240,
}
STABLE_FULL_SECONDS = 30 * 60
FULL_SECONDS = 45 * 60
SHARD_SECONDS = 20 * 60

# Longest first, assigned to the least loaded shard. Provisional probe baseline.
SHARD_BASELINE = {
    "examples/cahn_hilliard_cook_nucleation.ipynb": 293.66,
    "validation/validate_stochastic_allen_cahn.ipynb": 286.83,
    "examples/ks_roughening.ipynb": 117.13,
    "examples/two_dimensional_turbulence.ipynb": 44.77,
    "examples/swift_hohenberg_onset.ipynb": 12.86,
    "examples/quickstart.ipynb": 10.00,
    "examples/exact_diffusion.ipynb": 9.0,
    "examples/gray_scott_covariance.ipynb": 8.0,
    "examples/fisher_kpp_front.ipynb": 5.0,
    "examples/brusselator_modes.ipynb": 9.0,
}
SHARDS = (
    ("examples/cahn_hilliard_cook_nucleation.ipynb",),
    ("validation/validate_stochastic_allen_cahn.ipynb",),
    (
        "examples/ks_roughening.ipynb",
        "examples/two_dimensional_turbulence.ipynb",
        "examples/swift_hohenberg_onset.ipynb",
        "examples/quickstart.ipynb",
        "examples/exact_diffusion.ipynb",
        "examples/brusselator_modes.ipynb",
        "examples/gray_scott_covariance.ipynb",
        "examples/fisher_kpp_front.ipynb",
    ),
)


def timing_summary(log, caption, smoke):
    times = re.findall(
        r"^(\w+)\.ipynb (?:executed in ([\d.]+)s|"
        r"exceeded its ([\d.]+)s execution cap|execution failed \(exit (\d+)\))$",
        log,
        re.M,
    )
    lines = [f"### {caption}", ""]
    warnings = []
    if not times:
        return lines + ["Static build. No notebook execution.", ""], warnings
    lines += ["| Notebook | Class | Seconds | Cap |", "| --- | --- | ---: | --- |"]
    for name, value, timed_out, status in times:
        kind = NOTEBOOK_CLASSES.get(name)
        cap = SMOKE_SECONDS.get(name) if smoke else CLASS_SECONDS.get(kind)
        spent = float(value or timed_out or 0)
        above = cap is not None and spent > 0.75 * cap
        against_cap = "—" if cap is None else f"{cap}s"
        if timed_out or (cap is not None and spent > cap):
            against_cap += " (over)"
        measured = value or (
            f">{timed_out}" if timed_out else f"failed (exit {status})"
        )
        if above:
            against_cap += " **(above 75%)**"
            warnings.append(f"{name}.ipynb took {measured}s of its {cap}s cap")
        lines.append(f"| {name} | {kind or '—'} | {measured} | {against_cap} |")
    total = sum(float(value) for _, value, _, _ in times if value)
    if any(not value for _, value, _, _ in times):
        total_line = f"Completed notebook execution total: {total:.2f}s. Gate failed."
    else:
        total_line = f"Notebook execution total: {total:.2f}s"
        if not smoke:
            cap = STABLE_FULL_SECONDS if caption == "Stable" else FULL_SECONDS
            total_line += f" of {cap}s"
            if total > cap:
                total_line += " (over)"
        total_line += "."
    return lines + ["", total_line, ""], warnings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("caption")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    lines, warnings = timing_summary(args.log.read_text(), args.caption, args.smoke)
    if args.summary is None:
        print(*lines, sep="\n")
    else:
        with args.summary.open("a", encoding="utf-8") as summary:
            print(*lines, sep="\n", file=summary)
    for warning in warnings:
        print(f"::warning::{warning}")


if __name__ == "__main__":
    main()
