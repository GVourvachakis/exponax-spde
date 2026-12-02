"""Check which measured points are included in each budget plan."""

import numpy as np

from validation.stocbench_pilot import (
    BASELINE,
    REFERENCE,
    budget_configs,
    equal_rms_configs,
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
