"""Exact and distributional checks for validation-only direct adaptive stepping."""

import json
from decimal import Decimal, localcontext
from functools import cache
from statistics import NormalDist

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from exponax import spectral
from scipy.stats import chi2, norm

from exponax_spde._adaptive import _draw_increment as draw_increment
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
    update_terms,
)
from validation._adaptive_gather import drift_and_choice

PATHS = 8192
BATCH = 128
TIMES = np.arange(1, 5) * OUTPUT_TICKS * H_MIN


def relative_error(actual, expected):
    return float(np.max(abs(actual - expected)) / np.max(abs(expected)))


@cache
def decimal_coefficients(d, n, stiff, level):
    """Reference on the binary grid inputs, with no rounded exponential output."""
    derivative = spectral.build_derivative_operator(d, LENGTH, n)
    k2 = np.asarray(-jnp.sum(derivative**2, axis=0).real)
    symbol = np.asarray(-0.1 * k2[None, ...] + (2 if stiff else 1))
    dec = Decimal.from_float
    with localcontext() as ctx:
        ctx.prec = 50
        h = dec(H_MAX / 2**level)
        dx_d = dec((LENGTH / n) ** d)
        result = []
        for k, rate in zip(k2.flat, symbol.flat, strict=True):
            z = h * dec(float(rate))
            intensity = (1 + dec(float(k))) ** -3 / dx_d
            prop = z.exp()
            cube = h * (prop - 1) / z if z else h
            ou = h * ((2 * z).exp() - 1) / (2 * z) if z else h
            result.append(
                (
                    prop,
                    cube,
                    dec(SIGMA) * (intensity * ou).sqrt(),
                    (intensity * h).sqrt(),
                )
            )
    return tuple(zip(*result, strict=True))


def entry_error(values, expected):
    with localcontext() as ctx:
        ctx.prec = 50
        return max(
            float(abs(Decimal.from_float(float(got)) / want - 1))
            for got, want in zip(np.asarray(values).real.flat, expected, strict=True)
        )


def supplied_steps(d, n, noise, seed, *, reference):
    rows = []
    for stiff in (False, True):
        start = initial(stiff, d, n)
        _, _, p, f = drift_and_choice(start, 0, 0, d, n, stiff)
        get = coefficient_map(noise, stiff, d, n, computed=False)
        calculate = coefficient_map(noise, stiff, d, n, computed=True)
        for level in range(J + 1):
            tamed = stiff and level == J
            model = stepper(noise, stiff, H_MAX / 2**level, tamed=tamed, d=d, n=n)
            key = jax.random.fold_in(jax.random.key(seed), d)
            key = jax.random.fold_in(
                jax.random.fold_in(key, int(noise == "multiplicative")), level
            )
            increment = model.sample_increment(key)
            a, b = get(level), calculate(jnp.asarray(level))
            x = apply_direct(start, increment, a, tamed, p, f, d, n, noise)
            y = apply_direct(start, increment, b, tamed, p, f, d, n, noise)
            expected = model.step_with_increment(start, increment)
            sampled = draw_increment(key, a.amplitude, d, n)
            pieces = [
                np.abs(t)
                for t in update_terms(start, increment, a, tamed, p, f, d, n, noise)
            ]
            scale = sum(pieces)
            if noise == "multiplicative":
                scale += np.abs(increment)
            delta = float(np.max(np.abs(x - y)))
            row = dict(
                stiff=stiff,
                level=level,
                tamed=tamed,
                delta=delta,
                output_scale=float(np.max(np.abs(y))),
                scale=float(np.max(scale)),
                propagation=float(pieces[0].max()),
                cubic=float(pieces[1].max()),
                output_relative=relative_error(x, y),
                amplitude_exact=bool(np.array_equal(a.amplitude, b.amplitude)),
                public_exact=bool(
                    np.array_equal(x, expected) and np.array_equal(sampled, increment)
                ),
            )
            if reference:
                prop, cube, add, mult = decimal_coefficients(d, n, stiff, level)
                amp = add if noise == "additive" else mult
                for name, coeff in (("gather", a), ("compute", b)):
                    row[name] = [
                        entry_error(coeff.propagate, prop),
                        entry_error(coeff.cubic, cube),
                        entry_error(coeff.amplitude, amp),
                    ]
            rows.append(row)
    return rows


@pytest.mark.parametrize("d,n", [(1, 256), (2, 64)])
@pytest.mark.parametrize("noise", ["additive", "multiplicative"])
def test_direct_historical_output_normalisation(d, n, noise):
    """Round-56 metric is recorded only, not a gate under cancellation."""
    rows = supplied_steps(d, n, noise, 562100, reference=False)
    print(json.dumps(dict(old_verdict="FAIL, specification error", rows=rows)))


@pytest.mark.parametrize("d,n", [(1, 256), (2, 64)])
@pytest.mark.parametrize("noise", ["additive", "multiplicative"])
def test_direct_step_coefficients(d, n, noise):
    """Gate coefficients first, then compare against the un-cancelled scale."""
    rows = supplied_steps(d, n, noise, 572100, reference=True)
    print(json.dumps(dict(rows=rows)))
    for row in rows:
        assert np.all(np.asarray(row["gather"]) <= [1e-15, 1e-14, 1e-15]), row
        assert np.all(np.asarray(row["compute"]) <= 1e-15), row
        assert row["amplitude_exact"] and row["public_exact"], row
        assert row["delta"] <= 1e-14 * row["scale"], row


def run_linear(noise, computed, seed, *, stiff=False, geometric=False, scrambled=False):
    fn = jax.jit(
        jax.vmap(
            direct(
                noise,
                stiff,
                computed=computed,
                linear=True,
                mean_only=noise == "multiplicative",
                geometric=geometric,
                scrambled=scrambled,
            )
        )
    )
    root = jax.random.key(seed)
    if scrambled:
        root = jax.random.fold_in(root, int(noise == "multiplicative"))
    keys = jax.vmap(lambda i: jax.random.fold_in(root, i))(jnp.arange(PATHS)).reshape(
        -1, BATCH
    )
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
    if not stiff:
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
    check_heat(computed)


def check_heat(computed, *, stiff=False, scrambled=False, seed=None):
    hat, levels, first = run_linear(
        "additive",
        computed,
        seed
        if seed is not None
        else (582500 if scrambled else 572200 if stiff else 562200),
        stiff=stiff,
        scrambled=scrambled,
    )
    values = real_coordinates(hat)
    k = np.r_[0, np.arange(1, 8), np.arange(1, 8), 8]
    rate = 0.1 * k**2
    t = TIMES[:, None]
    decay = np.exp(-t * rate)
    integ = np.broadcast_to(t, decay.shape).copy()
    integ[:, 1:] = -np.expm1(-2 * t * rate[1:]) / (2 * rate[1:])
    mean = decay * real_coordinates(np.asarray(initial(stiff))[0])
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
    if stiff or scrambled:
        assert_bonferroni(mean_z, variance_z)
    else:
        assert np.max(abs(mean_z)) <= threshold
        assert np.max(abs(variance_z)) <= threshold
    return levels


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


def assert_bonferroni(mean_z, variance_z):
    # The variance pivot is exactly chi-square, not its normal approximation.
    pivot = PATHS - 1 + np.sqrt(2 * (PATHS - 1)) * variance_z
    p_mean = (2 * norm.sf(np.abs(mean_z))).min()
    p_var = (
        2 * np.minimum(chi2.cdf(pivot, PATHS - 1), chi2.sf(pivot, PATHS - 1))
    ).min()
    cutoff = 0.01 / 272
    print(
        json.dumps(dict(p_mean=float(p_mean), p_variance=float(p_var), cutoff=cutoff))
    )
    assert min(p_mean, p_var) >= cutoff


@pytest.mark.slow
@pytest.mark.parametrize("computed", [False, True], ids=("gather", "compute"))
def test_direct_stiff_heat_law(computed):
    """Check all heat coordinates starting from the stiff initial condition."""
    check_heat(computed, stiff=True)


@pytest.mark.slow
@pytest.mark.parametrize("computed", [False, True], ids=("gather", "compute"))
def test_direct_exact_geometric_law(computed):
    """The log multiplier is normal with mean -s²t/2 and variance s²t."""
    check_geometric(computed)


def check_geometric(computed, *, scrambled=False, seed=None):
    hat, levels, first = run_linear(
        "multiplicative",
        computed,
        seed if seed is not None else (582500 if scrambled else 572201),
        geometric=True,
        scrambled=scrambled,
    )
    scalar = hat[..., 0].real / np.asarray(initial(False)[0, 0].real)
    assert np.all(np.isfinite(scalar) & (scalar > 0))
    values = np.log(scalar)
    variance = SIGMA**2 / LENGTH * TIMES
    mean = -variance / 2
    mean_z = (values.mean(0) - mean) / np.sqrt(variance / PATHS)
    variance_z = (values.var(0, ddof=1) - variance) / (
        variance * np.sqrt(2 / (PATHS - 1))
    )
    print(
        json.dumps(
            dict(
                mean=mean.tolist(),
                variance=variance.tolist(),
                mean_z=mean_z.tolist(),
                variance_z=variance_z.tolist(),
                levels=levels.tolist(),
                first=int(first),
            )
        )
    )
    assert_bonferroni(mean_z, variance_z)
    return levels
