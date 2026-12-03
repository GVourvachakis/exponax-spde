"""Paired time-discretisation diagnostics for the matched Burgers Gaussian."""

import json
from statistics import NormalDist

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_gaussian_laws import L, batches, real_basis, target, transforms

from exponax_spde import StochasticBurgers
from exponax_spde.noise import Modes

LEVELS = (2, 3, 4, 5, 6, 7)
SCHEMES = (("etdrk", 4), ("etdrk_taylor", 2), ("etdrk_taylor", 4))
PATHS = 4096


def coupled_paths(scheme, order):
    n = 16
    k, form, basis = real_basis(n, 1, 4)
    pack, unpack = transforms(n, 1, basis)
    k2 = k[:, 0] ** 2
    covariance, damping = target(1, k2)
    assert tuple(form) == ("cos", "sin") * 4
    spectrum = Modes(
        [tuple(mode) for mode in k[::2]], (2 * damping * covariance)[::2], reflect=False
    )

    def stepper(j, scheme, order):
        return StochasticBurgers(
            1,
            L,
            n,
            2.0**-j,
            diffusivity=0.1,
            sigma=1,
            conservative=True,
            mean_noise=False,
            dealiasing_fraction=2 / 3,
            noise_spectrum=spectrum,
            scheme=scheme,
            order=order,
        )

    fine = stepper(LEVELS[-1], "etdrk_taylor", 4)
    models = tuple(stepper(j, scheme, order) for j in LEVELS)
    group = 2 ** (LEVELS[-1] - LEVELS[0])

    def path(key):
        begin, kicks = jax.random.split(key)
        y = jax.random.normal(begin, (len(k2),)) * jnp.sqrt(covariance)
        start = pack(y)

        def segment(states, key):
            noise = jax.vmap(fine.sample_increment)(jax.random.split(key, group))
            out = []
            for j, solver, state in zip(LEVELS, models, states, strict=True):
                ratio = 2 ** (LEVELS[-1] - j)
                grouped = jax.tree.map(
                    lambda x, ratio=ratio: x.reshape((-1, ratio, *x.shape[1:])), noise
                )
                pair = (
                    jax.vmap(fine.coarsen_increments)(grouped) if ratio > 1 else noise
                )
                increments = pair.convolution if scheme == "etdrk" else pair

                def step(u, w, solver=solver):
                    return solver.step_with_increment(u, w), None

                out.append(jax.lax.scan(step, state, increments)[0])
            return tuple(out), None

        states, _ = jax.lax.scan(
            segment,
            (start,) * len(models),
            jax.random.split(kicks, 20 * 2 ** LEVELS[0]),
        )
        return jnp.stack([y, *map(unpack, states)])

    return jax.jit(jax.vmap(path)), covariance


@pytest.mark.slow
@pytest.mark.parametrize("scheme,order", SCHEMES)
def test_burgers_coupled_bias_and_symmetry(scheme, order):
    """The paired powers target 2C, while the cos/sin differences target zero."""
    f, variance = coupled_paths(scheme, order)
    y = batches(f, jax.random.key(530201), PATHS)
    sq = y**2
    p = (sq[..., ::2] + sq[..., 1::2]) / (2 * variance[::2])
    values = np.concatenate((p.mean(axis=-1, keepdims=True), p), axis=-1)
    mean = values.mean(axis=0)
    se = values.std(axis=0, ddof=1) / np.sqrt(PATHS)
    diff = values[:, 1:-1] - values[:, 2:]
    corrections = diff.mean(axis=0)
    correction_se = diff.std(axis=0, ddof=1) / np.sqrt(PATHS)
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.polyfit(-np.asarray(LEVELS[:-1]), np.log2(abs(corrections)), 1)[0]
    s = (sq[..., ::2] - sq[..., 1::2]) / (2 * variance[::2])
    sym = s.mean(axis=0)
    sym_se = s.std(axis=0, ddof=1) / np.sqrt(PATHS)
    z = sym / sym_se
    threshold = NormalDist().inv_cdf(1 - 0.01 / (2 * 72))
    rse = float(np.max(se / mean))
    print(
        json.dumps(
            dict(
                kind="burgers",
                scheme=scheme,
                order=order,
                paths=PATHS,
                levels=LEVELS,
                mean=mean.tolist(),
                se=se.tolist(),
                sym=sym.tolist(),
                sym_se=sym_se.tolist(),
                sym_z=z.tolist(),
                threshold=threshold,
                max_rse=rse,
                corrections=corrections.tolist(),
                correction_se=correction_se.tolist(),
                slope=[float(t) if np.isfinite(t) else None for t in slope],
                resolved=(
                    np.sum(abs(corrections) > 3 * correction_se, axis=0) >= 2
                ).tolist(),
            )
        )
    )
    assert rse <= 0.04
    assert np.max(abs(z[1:])) <= threshold, "translation symmetry"
