"""Compare #187's frozen lattice sums with the exact finite-annulus integral."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RING_LINE = re.compile(
    r"^dk=1/(\d+): sums (\[[^\]]+\]), radial fractions \[[^\]]+\], slope=(-?[\d.]+)$",
    re.MULTILINE,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evidence", type=Path, default=ROOT / "docs" / "validation_evidence.csv"
    )
    args = parser.parse_args()
    with args.evidence.open(encoding="utf-8", newline="") as stream:
        (ring,) = (
            row["Evidence"]
            for row in csv.DictReader(stream)
            if row["Check"] == "test_swift_hohenberg_linear_consistency_diagnostic"
            and row["Verdict"] == "DIAGNOSTIC"
        )

    r_abs = 2.0 ** -np.arange(4, 11, 2)
    roots = np.sqrt(r_abs)
    angles = np.arctan(0.5625 / roots) + np.arctan(0.4375 / roots)
    integral = angles / (2 * roots)
    fraction = angles / np.pi

    entries = RING_LINE.findall(ring)
    if [int(spacing) for spacing, _, _ in entries] != [32, 64, 128]:
        raise ValueError("Expected the three registered lattice spacings.")
    print("DIAGNOSTIC. Relative difference = lattice sum / annulus integral - 1.")
    print("| Δk | Damping 1/16 | Damping 1/64 | Damping 1/256 | Damping 1/1024 |")
    print("| --- | ---: | ---: | ---: | ---: |")
    slopes = []
    for spacing, values, old_slope in entries:
        sums = np.array(json.loads(values))
        if sums.shape != r_abs.shape:
            raise ValueError(f"Expected four damping values for Δk=1/{spacing}.")
        relative = (sums - integral) / integral
        differences = " | ".join(f"{value:+.8g}" for value in relative)
        print(f"| 1/{spacing} | {differences} |")
        corrected = np.polyfit(np.log(r_abs), np.log(sums / fraction), 1)[0]
        slopes.append((spacing, old_slope, corrected))

    print("\n| Δk | Original exponent | Annulus-corrected exponent |")
    print("| --- | ---: | ---: |")
    for spacing, old_slope, corrected in slopes:
        print(f"| 1/{spacing} | {old_slope} | {corrected:.8f} |")


if __name__ == "__main__":
    main()
