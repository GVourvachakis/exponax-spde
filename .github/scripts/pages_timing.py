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
    "advection_diffusion_phase": "quick",
    "wall_bounded_diffusion": "quick",
    "water_wave_theories": "standard",
    "vector_burgers_gradient": "standard",
    "reaction_ou_splitting": "quick",
    "cole_hopf_controls": "standard",
    "additive_order_comparison": "standard",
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
    "advection_diffusion_phase": 30,
    "wall_bounded_diffusion": 30,
    "water_wave_theories": 30,
    "vector_burgers_gradient": 30,
    "reaction_ou_splitting": 30,
    "cole_hopf_controls": 30,
    "additive_order_comparison": 30,
    "swift_hohenberg_onset": 30,
    "two_dimensional_turbulence": 120,
    "ks_roughening": 30,
    "cahn_hilliard_cook_nucleation": 60,
    "validate_stochastic_allen_cahn": 240,
}
STABLE_FULL_SECONDS = 30 * 60
FULL_SECONDS = 45 * 60
SHARD_SECONDS = 20 * 60

# Longest first, assigned to the least loaded shard. Round-76/77 PR probes.
SHARD_BASELINE = {
    "examples/cahn_hilliard_cook_nucleation.ipynb": 240.20,
    "validation/validate_stochastic_allen_cahn.ipynb": 247.38,
    "examples/ks_roughening.ipynb": 99.72,
    "examples/two_dimensional_turbulence.ipynb": 37.66,
    "examples/swift_hohenberg_onset.ipynb": 11.75,
    "examples/quickstart.ipynb": 9.25,
    "examples/exact_diffusion.ipynb": 5.32,
    "examples/gray_scott_covariance.ipynb": 6.23,
    "examples/fisher_kpp_front.ipynb": 10.59,
    "examples/brusselator_modes.ipynb": 11.84,
    "examples/additive_order_comparison.ipynb": 13.45,
    "examples/advection_diffusion_phase.ipynb": 8.24,
    "examples/cole_hopf_controls.ipynb": 15.86,
    "examples/reaction_ou_splitting.ipynb": 9.54,
    "examples/vector_burgers_gradient.ipynb": 5.63,
    "examples/wall_bounded_diffusion.ipynb": 8.74,
    "examples/water_wave_theories.ipynb": 55.0,
}
SHARDS = (
    (
        "validation/validate_stochastic_allen_cahn.ipynb",
        "examples/quickstart.ipynb",
        "examples/gray_scott_covariance.ipynb",
        "examples/exact_diffusion.ipynb",
    ),
    (
        "examples/cahn_hilliard_cook_nucleation.ipynb",
        "examples/fisher_kpp_front.ipynb",
        "examples/wall_bounded_diffusion.ipynb",
        "examples/vector_burgers_gradient.ipynb",
    ),
    (
        "examples/ks_roughening.ipynb",
        "examples/water_wave_theories.ipynb",
        "examples/two_dimensional_turbulence.ipynb",
        "examples/cole_hopf_controls.ipynb",
        "examples/additive_order_comparison.ipynb",
        "examples/brusselator_modes.ipynb",
        "examples/swift_hohenberg_onset.ipynb",
        "examples/reaction_ou_splitting.ipynb",
        "examples/advection_diffusion_phase.ipynb",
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
