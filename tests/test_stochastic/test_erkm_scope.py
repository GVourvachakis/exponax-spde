"""Warn only when a mask and spatial noise invalidate the local expansion."""

import warnings

import pytest

from exponax_spde import SchemeScopeWarning, StochasticAllenCahn
from exponax_spde.noise import Modes


@pytest.mark.parametrize(
    "options,expected",
    [
        ({}, True),
        ({"dealiasing_fraction": 1.0}, True),
        ({"noise_spectrum": Modes([(0,)])}, False),
        ({"dealiasing_fraction": None}, False),
        ({"dealiasing_fraction": 1.25}, False),
        ({"lambda_": 0.0}, False),
    ],
)
def test_erkm_scope_warning(options, expected):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", SchemeScopeWarning)
        StochasticAllenCahn(
            1, 6.28, 8, 0.01, scheme="erkm15", noise_type="multiplicative", **options
        )
    messages = [str(x.message) for x in caught if x.category is SchemeScopeWarning]
    assert bool(messages) is expected
    if expected:
        assert (
            "dealiasing_fraction=None" in messages[0] and "scheme='ewp'" in messages[0]
        )
