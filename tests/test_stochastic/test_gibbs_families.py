"""Translation-invariant Gibbs moments and paired weak-bias diagnostics."""

import json
from itertools import product
from statistics import NormalDist

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_allen_cahn_gibbs import (
    GIBBS_PATHS,
    GRIDS,
    LEVELS,
    MODELS,
    coordinates,
    modal_powers,
    reference,
    simulation,
    stepper,
)
from test_gaussian_laws import L, transforms
from test_wagner_platen_order import BATCH


def bonferroni(family_size):
    return NormalDist().inv_cdf(1 - 0.01 / (2 * family_size))


def names(n):
    return [
        "u(0)",
        "u(0)^2",
        "DC squared",
        *[f"k={k} power" for k in range(1, n // 4)],
        "mean(u²)",
        "mean(u⁴)",
    ]


@pytest.mark.slow
@pytest.mark.parametrize("n", GRIDS)
def test_gibbs_translation_covariance(n):
    """Each cosine/sine OU pair is an isotropic normal in L² coordinates."""
    h = 2.0 ** -LEVELS[-1]
    nu, a, _, eps = MODELS[1]
    solver = stepper(n, 1, 1, h, noisy=True)
    _, basis = coordinates(n, n // 4 - 1)
    _, unpack = transforms(n, 1, basis)
    draws = jax.jit(jax.vmap(lambda key: unpack(solver.sample_increment(key))[1:]))
    key = jax.random.fold_in(jax.random.key(530101), n)
    paths = 262144
    y = np.concatenate(
        [
            np.asarray(draws(jax.random.split(k, 4096)))
            for k in jax.random.split(key, paths // 4096)
        ]
    ).reshape(paths, -1, 2)
    c, s = y.transpose(2, 0, 1)
    rates = -nu * np.arange(1, n // 4) ** 2 - a
    v = 2 * eps * np.expm1(2 * rates * h) / (2 * rates)
    powers = np.stack(
        ((c**2).mean(axis=0), (s**2).mean(axis=0), (c * s).mean(axis=0)), axis=-1
    )
    target = np.stack((v, v, np.zeros_like(v)), axis=-1)
    se = (v[:, None] / np.sqrt(paths)) * np.sqrt([2, 2, 1])
    z = (powers - target) / se
    threshold = bonferroni(30)
    print(
        json.dumps(
            dict(
                kind="noise",
                n=n,
                paths=paths,
                target=target.tolist(),
                measured=powers.tolist(),
                means=y.mean(axis=0).tolist(),
                se=se.tolist(),
                z=z.tolist(),
                threshold=threshold,
            )
        )
    )
    assert np.max(abs(z)) <= threshold


def family(y, n, seed):
    obs = modal_powers(y)
    mean = obs.mean(axis=0)
    se = obs.std(axis=0, ddof=1) / np.sqrt(len(obs))
    expected, ref_se, ess = reference(n, 1, seed, powers=True)
    z = (mean - expected) / np.hypot(se, ref_se)
    difference = y[:, 3:-2:2] - y[:, 4:-2:2]
    symmetry = difference.mean(axis=0)
    sym_se = difference.std(axis=0, ddof=1) / np.sqrt(len(y))
    return dict(
        n=n,
        names=names(n),
        paths=len(y),
        mean=mean.tolist(),
        se=se.tolist(),
        reference=expected.tolist(),
        ref_se=ref_se.tolist(),
        z=z.tolist(),
        symmetry=symmetry.tolist(),
        sym_se=sym_se.tolist(),
        sym_z=(symmetry / sym_se).tolist(),
        ess=ess,
        max_rse=float(np.max(se[1:] / mean[1:])),
    )


@pytest.mark.slow
@pytest.mark.parametrize("n", GRIDS)
def test_gibbs_bonferroni_families(n):
    y, _ = simulation(
        n,
        1,
        1,
        LEVELS[-1],
        GIBBS_PATHS[n],
        jax.random.fold_in(jax.random.key(530102), n),
    )
    record = family(y, n, 530103 + n)
    power_threshold, sym_threshold = bonferroni(20), bonferroni(10)
    print(
        json.dumps(
            dict(
                kind="gibbs_gate",
                **record,
                power_threshold=power_threshold,
                sym_threshold=sym_threshold,
            )
        )
    )
    assert record["ess"] >= 4096 and record["max_rse"] <= 0.04
    assert np.max(np.abs(record["sym_z"])) <= sym_threshold, "translation symmetry"
    assert np.max(np.abs(record["z"])) <= power_threshold, "Gibbs moments"


def historical_samples():
    key = jax.random.key(5217)
    for value in (1, 32, 1, 6):
        key = jax.random.fold_in(key, value)
    return simulation(32, 1, 1, 6, GIBBS_PATHS[32], key)[0]


@pytest.mark.slow
def test_gibbs_historical_pair_diagnostic():
    """The old miss is unchanged; only the observable grouping is new."""
    y = historical_samples()
    old_target, old_se, _ = reference(32, 1)
    old_z = (y.mean(axis=0) - old_target) / np.hypot(
        y.std(axis=0, ddof=1) / np.sqrt(len(y)), old_se
    )
    print(
        json.dumps(dict(kind="historical", **family(y, 32, None), old_z=old_z.tolist()))
    )


def diagnostic_paths(n, case, order):
    """Advance each level with the same fine kicks, returning block means."""
    fine = stepper(n, case, order, 2.0 ** -LEVELS[-1], noisy=True)
    models = tuple(stepper(n, case, order, 2.0**-j, noisy=True) for j in LEVELS)
    k2, grid = coordinates(n, n // 4 - 1)
    pack, unpack = transforms(n, 1, grid)
    basis = jnp.asarray(grid)
    start = pack(jnp.zeros(len(k2)))
    steps = 2 ** LEVELS[-1] // 4

    def path(key):
        def segment(states, index):
            keys = jax.vmap(lambda i: jax.random.fold_in(key, i))(
                index * steps + jnp.arange(steps)
            )
            kicks = jax.vmap(fine.sample_increment)(keys)
            out = []
            for j, solver, state in zip(LEVELS, models, states, strict=True):
                ratio = 2 ** (LEVELS[-1] - j)
                grouped = jax.tree.map(
                    lambda x, ratio=ratio: x.reshape((-1, ratio, *x.shape[1:])), kicks
                )
                noise = (
                    jax.vmap(fine.coarsen_increments)(grouped) if ratio > 1 else kicks
                )

                def step(u, w, solver=solver):
                    return solver.step_with_increment(u, w), None

                out.append(jax.lax.scan(step, state, noise)[0])
            return tuple(out)

        def burn(i, states):
            return segment(states, i)

        start_states = (start,) * len(models)
        states = jax.lax.fori_loop(0, 40, burn, start_states)

        def observe(states, i):
            states = segment(states, i + 40)
            y = jnp.stack(list(map(unpack, states)))
            fields = y @ basis
            features = jnp.column_stack(
                (
                    fields[:, 0],
                    fields[:, 0] ** 2,
                    y**2,
                    jnp.mean(fields**2, axis=-1),
                    jnp.mean(fields**4, axis=-1),
                )
            )
            dc = y[:, 0] / np.sqrt(L) if case == 2 else None
            return states, (features, dc)

        def block(states, indices):
            states, (observations, dc) = jax.lax.scan(observe, states, indices)
            return states, (observations.mean(axis=0), dc)

        return jax.lax.scan(block, states, jnp.arange(64).reshape(4, 16))[1]

    return jax.jit(jax.vmap(path))


def coupled_weak_statistics(samples, levels):
    """Regress adjacent correction means, not absolute biases to a reference."""
    paired = samples[:, :-1] - samples[:, 1:]
    correction = paired.mean(axis=0)
    se = paired.std(axis=0, ddof=1) / np.sqrt(len(paired))
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.polyfit(-np.asarray(levels[:-1]), np.log2(abs(correction)), 1)[0]
    return dict(
        corrections=correction.tolist(),
        correction_se=se.tolist(),
        slope=[float(s) if np.isfinite(s) else None for s in slope],
        resolved=(np.sum(abs(correction) > 3 * se, axis=0) >= 2).tolist(),
    )


@pytest.mark.slow
@pytest.mark.parametrize("n,case,order", tuple(product(GRIDS, (1, 2), (1, 2, 4))))
def test_gibbs_coupled_bias_diagnostic(n, case, order):
    key = jax.random.key(530104)
    for value in (n, case, order):
        key = jax.random.fold_in(key, value)
    sample = diagnostic_paths(n, case, order)
    chunks = []
    acov = np.zeros((33, len(LEVELS)))
    crossings = np.zeros(len(LEVELS), dtype=int)
    for keys in jax.random.split(key, 512).reshape(-1, BATCH):
        means, dc = jax.device_get(sample(keys))
        chunks.append(modal_powers(means.mean(axis=1)))
        if case == 2:
            dc = dc.reshape(BATCH, 64, len(LEVELS))
            for lag in range(33):
                acov[lag] += np.mean(dc[:, : 64 - lag] * dc[:, lag:], axis=(0, 1))
            sign = np.zeros((BATCH, len(LEVELS)))
            for values in dc.transpose(1, 0, 2):
                new = np.where(values >= 0.5, 1, np.where(values <= -0.5, -1, sign))
                crossings += np.sum(sign * new < 0, axis=0)
                sign = new
    y = np.concatenate(chunks)
    mean = y.mean(axis=0)
    se = y.std(axis=0, ddof=1) / np.sqrt(len(y))
    target, target_se, ess = reference(n, case, 530105 + n + 100 * case, powers=True)
    mixing = {}
    if case == 2:
        acf = acov[1:] / acov[0]
        positive_prefix = np.cumprod(acf > 0, axis=0)
        mixing = dict(
            iat=(0.25 * (1 + 2 * (acf * positive_prefix).sum(axis=0))).tolist(),
            iat_cutoff=positive_prefix[-1].astype(bool).tolist(),
            crossings=crossings.tolist(),
        )
    print(
        json.dumps(
            dict(
                kind="gibbs_diagnostic",
                n=n,
                case=case,
                order=order,
                levels=LEVELS,
                names=names(n),
                mean=mean.tolist(),
                se=se.tolist(),
                reference=target.tolist(),
                ref_se=target_se.tolist(),
                ess=ess,
                **coupled_weak_statistics(y, LEVELS),
                **mixing,
            )
        )
    )
