"""Check the interpolation rules for the timed adaptive comparisons."""

import pytest

from validation.adaptive_direct_study import matched_time


def test_matched_time_interpolates_in_log_space_without_extrapolation():
    fine = dict(rms=1.0, median=8.0, failures=0)
    coarse = dict(rms=4.0, median=2.0, failures=0)
    assert matched_time(fine, coarse, 2.0) == pytest.approx(4.0)
    assert matched_time(fine, coarse, 5.0) is None
    assert matched_time(fine, None, 2.0) is None
    assert matched_time(fine, {**coarse, "failures": 1}, 2.0) is None
