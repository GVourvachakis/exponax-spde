"""D22 register for package-owned restrictions and signature-only limits."""

import csv
from pathlib import Path

with Path(__file__).with_suffix(".csv").open(encoding="utf-8", newline="") as stream:
    reader = csv.reader(stream)
    next(reader)  # Column names
    SCOPE_REGISTER = tuple(tuple(row) for row in reader)
