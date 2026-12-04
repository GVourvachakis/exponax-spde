"""Check the replacement of the coarsest correction by an uncoupled payoff."""

import numpy as np

from validation.mlmc_coarsest import allocation, hierarchy
from validation.mlmc_nonlinear import BATCH


def test_coarsest_level_uses_single_payoff_and_cost():
    rows = [
        dict(payoff_variance=9, single_cost=1, correction_variance=90, coupled_cost=2),
        dict(payoff_variance=4, single_cost=2, correction_variance=30, coupled_cost=3),
        dict(payoff_variance=2, single_cost=4, correction_variance=1, coupled_cost=6),
    ]
    v, c = hierarchy(rows, 1, 2)
    np.testing.assert_array_equal(v, [4, 1])
    np.testing.assert_array_equal(c, [2, 6])
    counts = allocation(v, c, 0.005)
    assert np.all(counts > 0) and np.all(counts % BATCH == 0)
    assert np.sum(v / counts) <= 0.005
