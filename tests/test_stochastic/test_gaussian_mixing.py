"""Matched Gaussian moment checks beyond damping and turnover times."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_gaussian_laws import (
    L,
    batches,
    moment_samples,
    real_basis,
    target,
    transforms,
)

from exponax_spde import StochasticBurgers, StochasticNavierStokesVorticity
from exponax_spde.noise import Modes

LEVELS = (2, 3, 4)
HORIZONS = (20, 14)
MIXING_PATHS = (4160, 4608)


def mixing_paths(d):
    n = 16
    horizon = HORIZONS[d - 1]
    modes, forms, basis = real_basis(n, d, 4)
    pack, unpack = transforms(n, d, basis)
    k2 = np.square(modes).sum(axis=1)
    covariance, damping = target(d, k2)
    cos = np.asarray(forms) == "cos"
    spectrum = Modes(
        [tuple(k) for k in modes[cos]],
        weights=(2 * damping * covariance)[cos],
        reflect=False,
    )
    model = StochasticBurgers if d == 1 else StochasticNavierStokesVorticity
    extra = {"conservative": True, "mean_noise": False} if d == 1 else {"drag": -0.05}
    steppers = tuple(
        model(
            d,
            L,
            n,
            2.0**-j,
            diffusivity=0.1,
            order=4,
            dealiasing_fraction=2 / 3,
            sigma=1,
            noise_spectrum=spectrum,
            **extra,
        )
        for j in LEVELS
    )
    fine = steppers[-1]
    groups = 2 ** (LEVELS[-1] - LEVELS[0])

    def path(key):
        start, noise = jax.random.split(key)
        y0 = jax.random.normal(start, (len(k2),)) * jnp.sqrt(covariance)
        u0 = pack(y0)

        def segment(states, key):
            kicks = jax.vmap(fine.sample_increment)(jax.random.split(key, groups))
            result = []
            for j, model, state in zip(LEVELS, steppers, states, strict=True):
                ratio = 2 ** (LEVELS[-1] - j)
                increments = (
                    jax.vmap(fine.coarsen_increments)(
                        kicks.reshape(-1, ratio, *u0.shape)
                    )
                    if ratio > 1
                    else kicks
                )

                def step(u, w, model=model):
                    return model.step_with_increment(u, w), None

                result.append(jax.lax.scan(step, state, increments)[0])
            return tuple(result), None

        states, _ = jax.lax.scan(
            segment,
            (u0,) * len(steppers),
            jax.random.split(noise, horizon * 2 ** LEVELS[0]),
        )
        return jnp.stack([y0, *map(unpack, states)])

    return jax.jit(jax.vmap(path)), modes, forms, k2, covariance, damping


@pytest.mark.slow
@pytest.mark.parametrize("d", [1, 2])
def test_matched_gaussian_mixing_horizon(d):
    """The conservative drift and matched OU generator preserve the same law."""
    f, modes, forms, k2, covariance, damping = mixing_paths(d)
    horizon = HORIZONS[d - 1]
    paths = MIXING_PATHS[d - 1]
    y = batches(f, jax.random.fold_in(jax.random.key(5203), d), paths)
    square, moments = moment_samples(y, k2, covariance, d)
    expected_e = (covariance if d == 1 else covariance / k2).sum() / 2
    turnover = L / (2 * np.pi * np.sqrt(k2.min())) / np.sqrt(2 * expected_e / L**d)
    assert horizon >= max(2 / damping.min(), 5 * turnover)
    expected = [1, expected_e] if d == 1 else [1, expected_e, covariance.sum() / 2]
    ratios = moments.mean(axis=0) / expected
    se = moments.std(axis=0, ddof=1) / (np.sqrt(paths) * expected)
    zs = (ratios - 1) / se
    mode_ratio = square.mean(axis=0) / covariance
    mode_se = square.std(axis=0, ddof=1) / (np.sqrt(paths) * covariance)
    mode_z = (mode_ratio - 1) / mode_se
    bias = abs(ratios[1:, 0] - 1)
    slope = np.polyfit(-np.asarray(LEVELS) * np.log(2), np.log(bias), 1)[0]
    relevant = bool(np.any(abs(zs[1:-1, 0]) > 3))
    print(
        json.dumps(
            dict(
                d=d,
                paths=paths,
                horizon=horizon,
                damping_min=float(damping.min()),
                turnover=turnover,
                levels=LEVELS,
                ratios=ratios.tolist(),
                se=se.tolist(),
                z=zs.tolist(),
                modes=modes.tolist(),
                forms=forms,
                mode_ratios=mode_ratio.tolist(),
                mode_se=mode_se.tolist(),
                max_mode_z=float(np.max(abs(mode_z[-1]))),
                max_rse=float(np.max(mode_se[-1] / mode_ratio[-1])),
                slope=slope,
                slope_resolved=relevant,
            )
        )
    )
    assert abs(zs[-1, 0]) <= 3
    assert np.max(abs(mode_z[-1])) <= 4
    assert np.max(mode_se[-1] / mode_ratio[-1]) <= 0.04
