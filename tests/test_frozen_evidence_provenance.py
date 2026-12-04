"""Keep test provenance separate from the historical reference run."""

import re
from pathlib import Path


def test_frozen_evidence_provenance_is_collector_format():
    summary = Path(__file__).resolve().parents[1] / "docs" / "validation_summary.md"
    historical, tests = summary.read_text().split("## Frozen test evidence")
    old, new = (
        next(line.strip() for line in part.splitlines() if "Executed commit" in line)
        for part in (historical, tests)
    )
    assert new != old
    assert re.fullmatch(
        r"Executed commit `[a-f0-9]{40}` · executed library tree `[a-f0-9]{40}` · "
        r"library clean · Python [^,]+, jax [^,]+, jaxlib [^,]+, numpy [^,]+, "
        r"exponax [^,]+, exponax-spde [^,]+, equinox [^,]+, physverify [^·]+"
        r" · CPU, x64 enabled\.",
        new,
    ), new
