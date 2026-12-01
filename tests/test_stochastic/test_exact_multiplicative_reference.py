"""Pathwise heat-flow reference for multiplicative mean-mode-only noise."""

from functools import lru_cache
from math import hypot, sqrt
from statistics import NormalDist

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_galilean_reference import verdict
from test_independent_order import independent_level_order
from test_wagner_platen_order import (
    BATCH,
    HS,
    LEVELS,
    bootstrap_slopes,
    display,
    statistics,
)

from exponax_spde import StochasticAllenCahn
from exponax_spde.noise import Modes

N = 16
LENGTH = 2 * np.pi
NU = 0.1
S = 0.4
SCHEMES = ("Euler–Maruyama", "Milstein")
BANDS = ((0.4, 0.6), (0.85, 1.15))
PATHS = 7040  # Frozen from the disjoint squared-error pilot.


def model(h, milstein, fraction=2 / 3):
    return StochasticAllenCahn(
        1,
        LENGTH,
        N,
        h,
        lambda_=0,
        diffusivity=NU,
        noise_type="multiplicative",
        mean_noise=True,
        use_taming=False,
        use_milstein=milstein,
        sigma=S * sqrt(LENGTH),
        noise_spectrum=Modes([(0,)]),
        order=2,
        dealiasing_fraction=fraction,
    )


def initial():
    x = jnp.arange(N) * (LENGTH / N)
    return ex.fft((0.3 + 0.6 * jnp.cos(x) - 0.1 * jnp.sin(3 * x))[None])


def raw_dc(state, value):
    return jnp.zeros_like(state).at[0, 0].set(N * value / sqrt(LENGTH))


@pytest.mark.parametrize("fraction", (0.5, 2 / 3, 1.0))
def test_constant_noise_commutes_with_heat_and_dealiasing(fraction):
    """A constant product has the original frequency support."""
    initial_hat = initial()
    h, delta_beta = 1 / 8, 0.23
    deterministic = jnp.exp(-NU * h * jnp.arange(N // 2 + 1) ** 2) * initial_hat
    expected = deterministic * (1 + S * delta_beta)
    step = model(h, False, fraction)
    actual = jax.jit(lambda u, kick: step.step_with_increment(u, kick))(
        initial_hat, raw_dc(initial_hat, delta_beta)
    )
    np.testing.assert_allclose(
        np.asarray(actual), np.asarray(expected), rtol=0, atol=1e-14
    )


def test_periodic_dc_noise_normalisation():
    """The rFFT DC is a sum of N normals, with variance N.

    The sampler multiplies the DC by sqrt(h/dx). Dividing by N
    to obtain the constant physical value gives variance h/L.
    The increment is sigma-free, so the step itself supplies sigma.
    """
    h = 1 / 8
    key = jax.random.key(4715)
    raw = np.asarray(model(h, True).sample_increment(key))
    white = np.asarray(jax.random.normal(key, (N,), dtype=jnp.float64))
    dc = white.sum() * sqrt(h / (LENGTH / N))
    np.testing.assert_allclose(raw[0, 0], dc, rtol=1e-14)
    np.testing.assert_array_equal(raw[..., 1:], 0)


@lru_cache(maxsize=7)
def simulate(levels):
    start = initial()
    heat_terminal = start * jnp.exp(-NU * jnp.arange(N // 2 + 1) ** 2)
    weights = (LENGTH / N**2) * jnp.full(N // 2 + 1, 2.0).at[0].set(1).at[-1].set(1)
    steppers = tuple(
        tuple(model(2.0**-level, m) for m in (False, True)) for level in levels
    )

    def path(key):
        fine = jax.random.normal(key, (128,), dtype=jnp.float64) / sqrt(128)
        exact = heat_terminal * jnp.exp(S * fine.sum() - S * S / 2)
        errors = []
        for level, variants in zip(levels, steppers, strict=True):
            coarse = fine.reshape(2**level, -1).sum(axis=-1)
            raw = jax.vmap(lambda dw: raw_dc(start, dw))(coarse)

            def terminal(step, raw=raw):
                def advance(state, kick):
                    return step.step_with_increment(state, kick), None

                return jax.lax.scan(advance, start, raw)[0]

            row = [
                jnp.sum(weights * jnp.abs(terminal(step) - exact) ** 2)
                for step in variants
            ]
            errors.append(jnp.asarray(row))
        return jnp.stack(errors)

    return jax.jit(jax.vmap(path))


def squared_errors(key, paths, levels=LEVELS):
    result = simulate(levels)
    blocks = jax.random.split(key, paths).reshape(-1, BATCH)
    return np.concatenate([np.asarray(result(block)) for block in blocks]).transpose(
        1, 2, 0
    )


@pytest.mark.slow
def test_exact_multiplicative_convergence():
    """Fit terminal physical L2 RMS against the exact Ito integrating factor."""
    paired_square = squared_errors(jax.random.key(4712), PATHS)
    paired = []
    failures = []
    for name, band, errors in zip(
        SCHEMES, BANDS, paired_square.transpose(1, 0, 2), strict=True
    ):
        rms, rse = statistics(errors)
        slope = np.polyfit(np.log(HS), np.log(rms), 1)[0]
        fit, adjacent = bootstrap_slopes(errors, seed=4714)
        ci = np.quantile(fit, [0.005, 0.995])
        local = np.diff(np.log(rms)) / np.diff(np.log(HS))
        local_ci = np.quantile(adjacent, [0.005, 0.995], axis=0).T
        status = verdict(slope, ci, band)
        if max(rse) > 0.04 and status == "PASS":
            status = "INCONCLUSIVE"
        paired.append((slope, fit.std(ddof=1)))
        print(
            f"{name}, M={PATHS}, paired {status}: slope={slope:.9g} "
            f"99% CI [{display(ci)}]; RMS [{display(rms)}]; RSE [{display(rse)}]; "
            f"local [{display(local)}] 99% intervals [{display(local_ci)}]"
        )
        if status != "PASS":
            failures.append(f"{name} paired {status}")
    assert not failures, "; ".join(failures)

    seed = jax.random.key(4713)
    samples = {
        level: squared_errors(jax.random.fold_in(seed, level), PATHS, (level,))[0]
        for level in LEVELS
    }
    for i, (name, band) in enumerate(zip(SCHEMES, BANDS, strict=True)):
        result, rse_max = independent_level_order(
            HS,
            LEVELS,
            seed,
            lambda _key, level, method=i: samples[level][method],
            (0.5, 1)[i],
            band,
        )
        rms, rse = statistics(np.stack([samples[level][i] for level in LEVELS]))
        local = np.diff(np.log(rms)) / np.diff(np.log(HS))
        half = NormalDist().inv_cdf(0.995) * result.fitted_se
        slope, se = paired[i]
        z = abs(slope - result.fitted) / hypot(se, result.fitted_se)
        print(
            f"{name}, M={PATHS}, independent {result.status}: "
            f"slope={result.fitted:.9g} "
            f"99% CI [{display([result.fitted - half, result.fitted + half])}]; "
            f"RMS [{display(rms)}]; RSE [{display(rse)}]; "
            f"local [{display(local)}]; z={z:.9g}"
        )
        if result.status != "PASS" or rse_max > 0.04 or z > 3:
            failures.append(
                f"{name} independent {result.status}; RSE={rse_max:.3g}; z={z:.3g}"
            )
    assert not failures, "; ".join(failures)
