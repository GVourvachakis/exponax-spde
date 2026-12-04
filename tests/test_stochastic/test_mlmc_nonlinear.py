"""Check the nonlinear payoff and array/joint coarse replay."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from validation.mlmc_nonlinear import kernel, model


@pytest.mark.parametrize("method", [0, 1], ids=["ETDRK1", "Taylor2"])
def test_nonlinear_mlmc_pair(method):
    """Both payoff coordinates use spatial means, with no volume factor."""
    key = jax.random.key(552001)
    fine, coarse = model(method, 1), model(method, 0)
    x = 2 * np.pi * np.arange(64) / 64
    init = jnp.asarray(np.fft.rfft(0.7 + 0.2 * np.cos(x))[None, :])
    w0, w1 = jax.random.split(jax.random.fold_in(key, 0))
    first, second = fine.sample_increment(w0), fine.sample_increment(w1)
    pair = jax.tree.map(lambda x, y: jnp.stack((x, y)), first, second)
    u = fine.step_with_increment(fine.step_with_increment(init, first), second)
    v = coarse.step_with_increment(init, fine.coarsen_increments(pair))
    u, v = np.fft.irfft(np.asarray(u)), np.fft.irfft(np.asarray(v))
    expected = np.mean([u**2, u**4], axis=(1, 2))
    correction = expected - np.mean([v**2, v**4], axis=(1, 2))
    diff, payoff = kernel(method, 1, True)(key[None])
    np.testing.assert_allclose(payoff[0], expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(diff[0], correction, rtol=0, atol=1e-14)


def test_fine_bootstrap_variance_uses_whole_paths():
    """Resample the same path indices for two affine-related payoffs."""
    from validation.mlmc_fine import RESAMPLES, resample

    values = np.asarray([0.0, 1.0, 2.0, 5.0])
    data = np.column_stack((values, 2 * values + 1))
    result = resample(data, 561200)
    indices = np.random.default_rng(561200).integers(4, size=(RESAMPLES, 4))
    np.testing.assert_array_equal(result[:, 0], np.var(values[indices], axis=1, ddof=1))
    np.testing.assert_array_equal(result[:, 1], 4 * result[:, 0])
