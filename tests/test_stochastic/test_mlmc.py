"""MLMC verifies coupling, correction variance and repeated estimator error."""

import json

import numpy as np
import pytest

from validation._mlmc import EPS, NAMES, accuracy_study, key, sample, variance_study


@pytest.mark.parametrize("case", [2, 3], ids=["array", "joint"])
def test_mlmc_exact_linear_correction(case):
    """Exact symbol and exact OU noise agree on the same path at all steps."""
    maximum = [
        float(np.max(abs(sample(case, j, key(530301, case, j), 256, exact=True)[:, 0])))
        for j in (1, 3, 5)
    ]
    print(
        json.dumps(
            dict(kind="exact_ou", method=NAMES[case], levels=[1, 3, 5], maximum=maximum)
        )
    )
    assert max(maximum) <= 1e-12


@pytest.mark.slow
@pytest.mark.parametrize("case,band", [(0, (0.8, 1.2)), (1, (1.7, 2.3))])
def test_mlmc_geometric_variance_decay(case, band):
    """The weak payoff coupling has beta one for EM and two for Milstein."""
    measured = variance_study(case)
    print(json.dumps(dict(kind="variance", band=band, **measured)))
    lo, hi = measured["interval"]
    assert measured["max_rse"] <= 0.04 and band[0] <= lo <= hi <= band[1]


@pytest.mark.slow
@pytest.mark.parametrize("case", range(len(NAMES)), ids=NAMES)
@pytest.mark.parametrize("index", range(len(EPS)), ids=tuple(map(str, EPS)))
def test_mlmc_repeated_accuracy(case, index):
    """Compare 32 independent estimators to the analytic second moment."""
    result = accuracy_study(case, index)
    print(json.dumps(dict(kind="accuracy", **result)))
    assert result["multi"]["verdict"] == "PASS", result["multi"]["verdict"]
