"""Summarise the locked build's notebook timings, including old stable logs."""

import argparse
import re
from pathlib import Path

NOTEBOOK_CLASSES = {
    "quickstart": "quick",
    "swift_hohenberg_onset": "quick",
    "two_dimensional_turbulence": "standard",
    "ks_roughening": "long",
    "cahn_hilliard_cook_nucleation": "long",
    "validate_stochastic_allen_cahn": "long",
}
CLASS_SECONDS = {"quick": 30, "standard": 120, "long": 540}
SMOKE_EXCEPTIONS = {
    "two_dimensional_turbulence": 120,
    "validate_stochastic_allen_cahn": 120,
}
FULL_SECONDS = 30 * 60


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("caption")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    times = re.findall(
        r"^(\w+)\.ipynb (?:executed in ([\d.]+)s|"
        r"exceeded its ([\d.]+)s execution cap|execution failed \(exit (\d+)\))$",
        args.log.read_text(),
        re.M,
    )
    print(f"### {args.caption}\n")
    if not times:
        print("Static build. No notebook execution.\n")
        return
    print("| Notebook | Class | Seconds | Cap |")
    print("| --- | --- | ---: | --- |")
    for name, value, timed_out, status in times:
        kind = NOTEBOOK_CLASSES.get(name)
        cap = SMOKE_EXCEPTIONS.get(name, 30) if args.smoke else CLASS_SECONDS.get(kind)
        over = timed_out or (cap is not None and value and float(value) > cap)
        against_cap = "—" if cap is None else f"{cap}s" + (" (over)" if over else "")
        measured = value or (
            f">{timed_out}" if timed_out else f"failed (exit {status})"
        )
        print(f"| {name} | {kind or '—'} | {measured} | {against_cap} |")
    total = sum(float(value) for _, value, _, _ in times if value)
    if any(not value for _, value, _, _ in times):
        print(f"\nCompleted notebook execution total: {total:.2f}s. Gate failed.\n")
        return
    print(f"\nNotebook execution total: {total:.2f}s", end="")
    if not args.smoke:
        print(
            f" of {FULL_SECONDS}s" + (" (over)" if total > FULL_SECONDS else ""), end=""
        )
    print(".\n")


if __name__ == "__main__":
    main()
