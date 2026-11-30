from math import hypot
from statistics import NormalDist

import jax
import numpy as np
import pytest
from physverify import check_order_mc
from test_additive_convergence import additive_order_samples
from test_multiplicative_noise import (
    _paired_order_slopes,
    gbm_order_samples,
    multiplicative_order_samples,
)


def independent_level_order(hs, levels, key, sample_squared, expected, band):
    """Fit independent RMS estimates, coupling scheme and reference within a path."""
    squared = np.stack(
        [sample_squared(jax.random.fold_in(key, level), level) for level in levels]
    )
    rms = np.sqrt(squared.mean(axis=1))
    stderr = squared.std(axis=1, ddof=1) / (2 * np.sqrt(squared.shape[1]) * rms)
    lower, upper = band
    result = check_order_mc(
        hs,
        rms,
        stderr,
        expected,
        tol_low=expected - lower,
        tol_high=upper - expected,
        level=0.99,
    )
    return result, float(np.max(stderr / rms))


@pytest.mark.parametrize(
    ("power", "n_levels", "status"),
    [(1.0, 4, "PASS"), (2.0, 4, "FAIL"), (1.0, 3, "INCONCLUSIVE")],
)
def test_independent_level_order_power_law(power, n_levels, status):
    hs = 2.0 ** -np.arange(4)

    def sample_squared(key, level):
        return hs[level] ** (2 * power) * (1 + jax.random.uniform(key, (128,)))

    result, _ = independent_level_order(
        hs, range(n_levels), jax.random.key(42), sample_squared, 1.0, (0.8, 1.2)
    )
    assert result.status == status


def test_independent_level_order_statistical_inconclusive():
    hs = 2.0 ** -np.arange(4)
    rms = hs**1.1
    result = check_order_mc(
        hs, rms, 0.1 * rms, 1.0, tol_low=0.2, tol_high=0.2, level=0.99
    )
    half_width = NormalDist().inv_cdf(0.995) * result.fitted_se
    assert 0.8 < result.fitted - half_width < 1.2 < result.fitted + half_width
    assert result.status == "INCONCLUSIVE"


def test_independent_level_order_invalid_band():
    with pytest.raises(ValueError):
        independent_level_order(
            [0.1, 0.05, 0.025],
            range(3),
            jax.random.key(42),
            lambda key, level: np.array([1.0, 2.0, 3.0]),
            1.0,
            (1.1, 1.2),
        )


@pytest.mark.slow
@pytest.mark.parametrize("case", ("gbm-milstein", "additive", "multiplicative-em"))
def test_independent_strong_order_cross_check(case):
    """Compare a frozen paired study with independent levels and RMS SEs."""
    if case == "gbm-milstein":
        seed, bootstrap_seed, repeats, paths = 224, 225, 500, 6912
        levels, expected, band = (16, 32, 64, 128, 256), 1.0, (0.85, 1.20)
        hs, errors, _ = gbm_order_samples(jax.random.PRNGKey(seed), 32768)
        paired = errors[1]

        def sample(key, level):
            return gbm_order_samples(key, paths, sorted({level, 256}))[1][1, 0]

    elif case == "additive":
        seed, bootstrap_seed, repeats, paths = 806, 812, 1000, 4608
        levels, expected, band = (128, 64, 32, 16), 1.0, (0.75, np.inf)
        hs, errors, _ = additive_order_samples(jax.random.PRNGKey(seed), 4096)
        paired = errors[0]

        def sample(key, level):
            return additive_order_samples(key, paths, (level, 2))[1][0, 0]

    else:
        seed, bootstrap_seed, repeats, paths = 262, 263, 1000, 4096
        levels = (32, 64, 128, 256, 512)
        expected, band = 0.5, (0.35, 0.70)
        hs, errors, _ = multiplicative_order_samples(jax.random.PRNGKey(seed), paths)
        paired = errors[0]

        def sample(key, level):
            return multiplicative_order_samples(key, paths, (level, 2 * level))[1][0, 0]

    result, max_rse = independent_level_order(
        hs,
        levels,
        jax.random.fold_in(jax.random.PRNGKey(seed), 9200),
        sample,
        expected,
        band,
    )
    shared_order = np.polyfit(np.log(hs), 0.5 * np.log(paired.mean(axis=1)), 1)[0]
    slopes = _paired_order_slopes(
        hs, paired[None], seed=bootstrap_seed, resamples=repeats
    )[0]
    shared_interval = np.quantile(slopes, [0.025, 0.975])
    half = NormalDist().inv_cdf(0.995) * result.fitted_se
    z = abs(result.fitted - shared_order) / hypot(result.fitted_se, slopes.std(ddof=1))
    print(
        f"{case}: M={paths} per level; independent {result.fitted:.6f} "
        f"99% CI [{result.fitted - half:.6f}, {result.fitted + half:.6f}] "
        f"{result.status}; shared {shared_order:.6f} "
        f"95% CI [{shared_interval[0]:.6f}, {shared_interval[1]:.6f}]; "
        f"max RMS RSE={max_rse:.4%}; agreement z={z:.4f}"
    )
    assert result.status == "PASS", result.message
    assert max_rse <= 0.04
    assert z <= 3
