"""Validation for the opt-in Wick drift."""

import numpy as np

from ._scope import _SCOPE_URL


def _validate_wick_variance(variance, dimensions):
    if variance is None:
        return None
    if dimensions not in (1, 2):
        raise ValueError(
            "Wick drift requires one or two dimensions. [mathematical] "
            "In three dimensions Wick ordering alone is insufficient. See "
            f"{_SCOPE_URL}"
        )
    value = np.asarray(variance)
    if (
        value.ndim != 0
        or value.dtype.kind not in "iuf"
        or not np.isfinite(value)
        or value < 0
    ):
        raise ValueError("wick_variance must be a finite non-negative real scalar.")
    return float(value)
