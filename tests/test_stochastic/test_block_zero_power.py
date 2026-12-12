"""Regression checks for zero and nonzero power at a large growth rate."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exponax_spde import StochasticComplexGinzburgLandau

pytestmark = pytest.mark.skipif(
    not jax.config.x64_enabled, reason="The propagator requires float64."
)


def test_zero_power_skips_overflowing_covariance_weights():
    stepper = StochasticComplexGinzburgLandau(
        1, 2 * np.pi, 8, 1, mu=400, alpha=1, g=0, sigma=0
    )
    initial = jnp.ones((2, 8), dtype=jnp.float64)
    key = jax.random.key(960001)
    result = jax.jit(lambda u, k: stepper(u, key=k))(initial, key)
    assert np.isfinite(np.asarray(result)).all()
    assert not np.any(np.asarray(stepper.sample_increment(key)))


def test_nonzero_power_rejects_nonfinite_covariance():
    with (
        np.errstate(over="ignore", invalid="ignore"),
        pytest.raises(ValueError, match="The convolution covariance must be finite"),
    ):
        StochasticComplexGinzburgLandau(
            1, 2 * np.pi, 8, 1, mu=400, alpha=1, g=0, sigma=0.1
        )
