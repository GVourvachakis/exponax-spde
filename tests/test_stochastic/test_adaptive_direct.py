"""Exact and distributional checks for validation-only direct adaptive stepping."""

import json
from statistics import NormalDist

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from validation._adaptive import (
    END,
    H_MAX,
    H_MIN,
    LENGTH,
    OUTPUT_TICKS,
    J,
    initial,
    stepper,
)
from validation._adaptive_direct import (
    SIGMA,
    apply_direct,
    coefficient_map,
    direct,
    draw_increment,
)
from validation._adaptive_gather import drift_and_choice

PATHS = 8192
BATCH = 128
TIMES = np.arange(1, 5) * OUTPUT_TICKS * H_MIN


def relative_error(actual, expected):
    return float(np.max(abs(actual - expected)) / np.max(abs(expected)))


@pytest.mark.parametrize("d,n", [(1, 256), (2, 64)])
@pytest.mark.parametrize("noise", ["additive", "multiplicative"])
def test_direct_step_coefficients(d, n, noise):
    """Use public increments and a public ETDRK1 step, also at the stiff backstop."""
    maximum = np.zeros(3)
    for stiff in (False, True):
        start = initial(stiff, d, n)
        _, _, p, f = drift_and_choice(start, 0, 0, d, n, stiff)
        get = coefficient_map(noise, stiff, d, n, computed=False)
        calculate = coefficient_map(noise, stiff, d, n, computed=True)
        for level in range(J + 1):
            tamed = stiff and level == J
            model = stepper(noise, stiff, H_MAX / 2**level, tamed=tamed, d=d, n=n)
            key = jax.random.fold_in(jax.random.key(562100), d)
            key = jax.random.fold_in(
                jax.random.fold_in(key, int(noise == "multiplicative")), level
            )
            increment = model.sample_increment(key)
            a, b = get(level), calculate(jnp.asarray(level))
            x = apply_direct(start, increment, a, tamed, p, f, d, n, noise)
            y = apply_direct(start, increment, b, tamed, p, f, d, n, noise)
            expected = model.step_with_increment(start, increment)
            sampled = draw_increment(key, a.amplitude, d, n)
            maximum = np.maximum(
                maximum,
                (
                    relative_error(x, y),
                    relative_error(a.amplitude, b.amplitude),
                    max(
                        relative_error(sampled, increment), relative_error(x, expected)
                    ),
                ),
            )
    print(
        json.dumps(
            dict(gather_compute=maximum[0], amplitude=maximum[1], public=maximum[2])
        )
    )
    assert np.max(maximum) <= 1e-13


def run_linear(noise, computed, seed):
    fn = jax.jit(
        jax.vmap(
            direct(
                noise,
                False,
                computed=computed,
                linear=True,
                mean_only=noise == "multiplicative",
            )
        )
    )
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.key(seed), i))(
        jnp.arange(PATHS)
    ).reshape(-1, BATCH)
    outputs, levels = [], np.zeros(J + 1, dtype=int)
    first = None
    for keys_batch in keys:
        result, counts = jax.device_get(fn(keys_batch))
        assert np.all(result.tick == END)
        np.testing.assert_array_equal(
            result.output_times, np.tile(np.arange(5) * OUTPUT_TICKS, (BATCH, 1))
        )
        outputs.append(result.outputs[:, 1:, 0])
        levels += counts.sum(axis=0)
        if first is None:
            first = result.decision[0]
        np.testing.assert_array_equal(result.decision, np.full(BATCH, first))
    assert np.count_nonzero(levels) >= 2
    return np.concatenate(outputs), levels, first


def real_coordinates(hat):
    """Convert raw rFFT to the grid-mean orthonormal real basis."""
    n = 2 * (hat.shape[-1] - 1)
    return (
        np.concatenate(
            (
                hat[..., :1].real,
                np.sqrt(2) * hat[..., 1:-1].real,
                -np.sqrt(2) * hat[..., 1:-1].imag,
                hat[..., -1:].real,
            ),
            axis=-1,
        )
        / n
    )


@pytest.mark.slow
@pytest.mark.parametrize("computed", [False, True], ids=("gather", "compute"))
def test_direct_heat_law(computed):
    """Gaussian mean and variance in every real coordinate at every output.

    A real grid-mean normalised white coordinate has variance 1/N. Dividing by
    dx gives 1/L. The exact modal generator -nu*k^2 then gives the integrated
    covariance, even along a state-predictable sequence of stopping times.
    """
    hat, levels, first = run_linear("additive", computed, 562200)
    values = real_coordinates(hat)
    k = np.r_[0, np.arange(1, 8), np.arange(1, 8), 8]
    rate = 0.1 * k**2
    t = TIMES[:, None]
    decay = np.exp(-t * rate)
    integ = np.broadcast_to(t, decay.shape).copy()
    integ[:, 1:] = -np.expm1(-2 * t * rate[1:]) / (2 * rate[1:])
    mean = decay * real_coordinates(np.asarray(initial(False))[0])
    variance = SIGMA**2 / LENGTH * (1 + k**2) ** -3.0 * integ
    mean_se = np.sqrt(variance / PATHS)
    variance_se = variance * np.sqrt(2 / (PATHS - 1))
    mean_z = (values.mean(0) - mean) / mean_se
    variance_z = (values.var(0, ddof=1) - variance) / variance_se
    threshold = NormalDist().inv_cdf(1 - 0.01 / (2 * 256))
    print(
        json.dumps(
            dict(
                max_mean_z=float(np.max(abs(mean_z))),
                max_variance_z=float(np.max(abs(variance_z))),
                threshold=threshold,
                levels=levels.tolist(),
                first=int(first),
                mean=mean.tolist(),
                variance=variance.tolist(),
                mean_se=mean_se.tolist(),
                variance_se=variance_se.tolist(),
                mean_z=mean_z.tolist(),
                variance_z=variance_z.tolist(),
            )
        )
    )
    assert np.max(abs(mean_z)) <= threshold
    assert np.max(abs(variance_z)) <= threshold


@pytest.mark.slow
def test_direct_geometric_control():
    """Mean-only noise scales the heat solution by geometric Brownian motion."""
    hat, levels, _ = run_linear("multiplicative", True, 562201)
    scalar = np.asarray(hat[..., 0].real) / np.asarray(initial(False)[0, 0].real)
    stats = np.stack((scalar, scalar**2), axis=-1)
    errors = stats.mean(0) - np.column_stack(
        (np.ones_like(TIMES), np.exp(SIGMA**2 / LENGTH * TIMES))
    )
    se = stats.std(0, ddof=1) / np.sqrt(PATHS)
    assert np.all(np.isfinite(stats))
    print(
        json.dumps(
            dict(
                errors=errors.tolist(),
                se=se.tolist(),
                z=(errors / se).tolist(),
                levels=levels.tolist(),
            )
        )
    )
