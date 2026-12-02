"""Check budget selection and the labelled stationary comparisons."""

from csv import DictReader

import numpy as np

from validation.stocbench_pilot import (
    BASELINE,
    REFERENCE,
    budget_configs,
    equal_rms_configs,
    write_summary,
)


def test_equal_rms_selects_coarsest_finite_qualifiers_for_both_plans():
    errors = {
        BASELINE: np.array([4.0]),
        ("ETDRK1", 9): np.array([9.0]),
        ("ETDRK2", 7): np.array([np.nan]),
        ("Taylor2", 5): np.array([5.0]),
        ("Taylor2", 6): np.array([4.0]),
        ("Taylor2", 7): np.array([3.0]),
        ("Taylor4", 3): np.array([5.0]),
        ("Taylor4", 4): np.array([1.0]),
    }
    matched = (("Taylor2", 6), ("Taylor4", 4))
    assert equal_rms_configs(errors) == matched
    largest = {"Taylor4": 3}
    for plan in ("trimmed", "full"):
        original = budget_configs(largest, plan)
        assert BASELINE in original and REFERENCE in original
        assert budget_configs(largest, plan, matched) == original + list(matched)
    assert equal_rms_configs(errors | {BASELINE: np.array([np.nan])}) == ()


def test_budget_comparison_without_fine_reference(tmp_path):
    trimmed = budget_configs({"Taylor4": 5}, "trimmed", statistics_reference=None)
    assert trimmed == [BASELINE, ("Taylor4", 5)]
    assert REFERENCE not in trimmed
    series = np.ones((200, 8, 3))
    spectrum = np.tile([0.0, 1.0, 2.0], (200, 8, 1))
    stationary = {
        BASELINE: (series, spectrum),
        ("Taylor4", 5): (series[:75], spectrum[:75]),
        ("Taylor4", 6): (series, 2 * spectrum),
    }
    output = tmp_path / "statistics.csv"
    write_summary(output, (), {}, {}, {}, {}, stationary, statistics_reference=None)
    with output.open() as stream:
        rows = list(DictReader(stream))
    assert not any(row["reference_ratio"] for row in rows)
    shells = {row["shell"] for row in rows if row["metric"] == "ratio_to_em"}
    assert shells == {"1", "2"}
    compared = [row for row in rows if row["method"] == "Taylor4"]
    assert any(
        row["m"] == "5" and row["metric"] == "completed_time" and row["value"] == "37.5"
        for row in compared
    )
    assert [
        (float(row["value"]), float(row["se"]))
        for row in compared
        if row["metric"] == "ratio_to_em"
    ] == [(2, 0), (2, 0)]
