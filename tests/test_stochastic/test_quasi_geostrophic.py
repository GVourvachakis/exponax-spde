"""Registered finite-grid gates for stochastic β-plane quasi-geostrophy."""

import jax
import numpy as np
import pytest

from validation.quasi_geostrophic_study import DEFORMATIONS, registered_order_result

pytestmark = pytest.mark.skipif(
    not jax.config.jax_enable_x64, reason="Registered float64 comparisons."
)


@pytest.fixture(scope="module")
def verified_order():
    """Require the deterministic Q5 ladder before any stochastic check."""
    return tuple(registered_order_result(f) for f in DEFORMATIONS)


def test_qg_nonlinear_deterministic_order(verified_order):
    """Q5 uses independent DOP853 on the exact retained-mode convolution."""
    for f, (errors, rates, shift) in zip(DEFORMATIONS, verified_order, strict=True):
        print(
            f"Q5 F={f}: errors={errors}; rates={rates.tolist()}; "
            f"reference shift={shift:.12g}; shift fraction={shift / errors[-1]:.12g}",
            flush=True,
        )
    for errors, rates, shift in verified_order:
        assert np.all((rates >= 3.9) & (rates <= 4.1))
        assert errors[2] <= 2e-8
        assert shift < 0.01 * errors[-1]
