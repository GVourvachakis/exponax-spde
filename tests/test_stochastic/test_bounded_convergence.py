"""Coupled strong error and the conditional Itô energy budget on a bounded grid."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _registry import BATCH, chunks
from scipy.fft import idct

from exponax_spde import bounded
from exponax_spde.noise import Modes

FACTORS = (8, 4, 2, 1)
PILOT_PATHS = 1024
STRONG_PATHS = 1600
BUDGET_PATHS = 64


def bounded_trial():
    m, length, steps, end, sigma = 12, 2 * np.pi, 64, 0.25, 0.15
    nu, gamma = 0.2, 0.025
    dt, dx = end / steps, length / m
    k2 = (np.pi * np.arange(m) / length) ** 2
    kinetic = nu * (gamma * k2 - 1)
    linear = -k2 * kinetic
    propagator = jnp.asarray(np.exp(dt * linear))
    mask = jnp.arange(m) <= m / 2 - 1
    q = np.r_[0, 1, 4, np.zeros(m - 3)]
    spectral_rate = sigma**2 * q / dx
    eigenvectors_squared = idct(np.eye(m), norm="ortho", axis=1).T ** 2

    def power(h):
        z = 2 * h * linear
        return (
            h
            * spectral_rate
            * np.divide(np.expm1(z), z, out=np.ones_like(z), where=z != 0)
        )

    def energy(c, kick):
        projected = bounded.to_physical(c * mask, "neumann")
        point_power = eigenvectors_squared @ kick
        quartic = projected**4 + 6 * projected**2 * point_power + 3 * point_power**2
        return dx * jnp.sum(0.5 * kinetic * (c**2 + kick) + nu / 4 * quartic)

    def budget_rate(c):
        projected = bounded.to_physical(c * mask, "neumann")
        chemical = kinetic * c + nu * mask * bounded.to_coefficients(
            projected**3, "neumann"
        )
        deterministic = -jnp.sum(k2 * chemical**2)
        point_rate = eigenvectors_squared @ spectral_rate
        trace = 0.5 * jnp.sum(
            kinetic * spectral_rate + 3 * nu * projected**2 * point_rate
        )
        return dx * (deterministic + trace)

    models = tuple(
        bounded.StochasticCahnHilliard(
            1,
            length,
            m,
            factor * dt,
            diffusivity=nu,
            gamma=gamma,
            sigma=sigma,
            noise_spectrum=Modes([(1,), (2,)], weights=[1, 4]),
        )
        for factor in FACTORS
    )
    kicks = tuple(power(dt * factor) for factor in FACTORS)
    grid = (np.arange(m) + 0.5) / m
    start = bounded.to_coefficients(
        jnp.asarray(0.35 + 0.2 * np.cos(np.pi * grid) + 0.1 * np.cos(2 * np.pi * grid))[
            None
        ],
        "neumann",
    )
    zero = jnp.zeros_like(start)

    def path(key):
        def advance(carry, index):
            rng, states, partial, totals = carry
            rng, subkey = jax.random.split(rng)
            inc = models[-1].sample_increment(subkey)
            results = []
            for factor, model, kick, state, acc, total in zip(
                FACTORS, models, kicks, states, partial, totals, strict=True
            ):
                accumulated = propagator * acc + inc

                def update(values, model=model, kick=kick):
                    u, noise, total = values
                    a = model.step_with_increment(u, zero)
                    residual = (
                        energy(a, kick)
                        - energy(u, jnp.zeros(m))
                        - model.dt * budget_rate(u)
                    )
                    return a + noise, zero, total + residual

                results.append(
                    jax.lax.cond(
                        (index + 1) % factor == 0,
                        update,
                        lambda values: values,
                        (state, accumulated, total),
                    )
                )
            return (rng, *map(tuple, zip(*results, strict=True))), None

        (_, terminal, _, residuals), _ = jax.lax.scan(
            advance,
            (key, (start,) * 4, (zero,) * 4, (jnp.asarray(0.0),) * 4),
            jnp.arange(steps),
        )
        strong = jnp.mean(jnp.diff(jnp.stack(terminal), axis=0) ** 2, axis=(1, 2))
        return jnp.concatenate((strong, jnp.stack(residuals)))

    return jax.jit(lambda key: jax.vmap(path)(jax.random.split(key, BATCH)))


def order_fit(samples, *, rms, seed):
    h = np.asarray(FACTORS[: samples.shape[1]])
    log_h = np.log(h)
    weights = (log_h - log_h.mean()) / np.sum((log_h - log_h.mean()) ** 2)
    mean = samples.mean(0)
    se = samples.std(0, ddof=1) / np.sqrt(len(samples))
    rse = se / abs(mean)
    transform = np.sqrt if rms else np.abs
    scale = 0.5 if rms else 1.0
    order = np.log(transform(mean)) @ weights
    rng = np.random.default_rng(seed)
    slopes = []
    for _ in range(20):
        boot = samples[rng.integers(len(samples), size=(100, len(samples)))].mean(1)
        slopes.extend(np.log(transform(boot)) @ weights)
    lo, hi = np.quantile(slopes, [0.025, 0.975])
    return order, lo, hi, mean, se, scale * rse


@pytest.mark.slow
def test_bounded_coupled_strong_order():
    """Compare adjacent coupled ETD1 levels, with exact OU propagation.

    The RMS is the square root of the mean Euclidean coefficient error
    divided by the grid size by orthonormal Parseval. Size from the paired
    pilot CV and the factor 1/2 in the delta-method RMS SE.
    """
    samples = chunks(bounded_trial(), STRONG_PATHS, 320262)[:, :3]
    order, lo, hi, mean, se, rse = order_fit(samples, rms=True, seed=320264)
    print(
        f"bounded strong: paths={len(samples)}, RMS={np.sqrt(mean)}, "
        f"SE={se / (2 * np.sqrt(mean))}, "
        f"slope={order:.5f}, CI=[{lo:.5f},{hi:.5f}], RSE={rse}"
    )
    assert 0.8 <= lo <= hi <= 1.2
    assert np.max(rse) <= 0.04


@pytest.mark.slow
def test_bounded_conditional_ito_budget():
    """Compare the exact conditional quartic moment against the Itô rate.

    On the forced subspace P O=O. Each point's variance is the sum of the
    OU coefficient powers times squared basis functions. The quartic trace
    uses 6(Pa)²s²+3s⁴ and the H⁻¹ dissipation uses κ|δE/δu|². Couple all
    levels before accumulating residuals and fitting their absolute means.
    """
    samples = chunks(bounded_trial(), BUDGET_PATHS, 320263)[:, 3:]
    order, lo, hi, mean, se, rse = order_fit(samples, rms=False, seed=320265)
    print(
        f"DIAGNOSTIC bounded budget: paths={len(samples)}, residual={mean}, "
        f"SE={se}, slope={order:.5f}, CI=[{lo:.5f},{hi:.5f}], RSE={rse}"
    )
    assert lo >= 0.8
    assert np.max(rse) <= 0.04
