"""Independent Table 1 replay and exact heat convergence for ERKM1.5."""

from functools import lru_cache, partial
from math import hypot, sqrt
from statistics import NormalDist

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_exact_multiplicative_reference import LENGTH, NU, N, S, initial, raw_dc
from test_galilean_reference import verdict
from test_independent_order import independent_level_order
from test_multiplicative_wagner_platen import REACTION, SIGMA, H, roll, solver
from test_reaction_diffusion import _precision, spectral_grid
from test_wagner_platen_order import (
    BATCH,
    HS,
    LEVELS,
    bootstrap_slopes,
    display,
    statistics,
)

from exponax_spde import bounded
from exponax_spde.noise import Modes

erkm = partial(solver, scheme="erkm15")
BAND = (1.3, 1.7)
PATHS = 7104  # Frozen by the disjoint preregistered pilot.


def oracle(d, noise=True):
    n = 8
    shape = (n,) * d
    axes = tuple(range(-d, 0))
    rng = np.random.default_rng([5001, d])
    u = 0.2 + 0.1 * rng.normal(size=(1, *shape))
    w = sqrt(H) * 0.2 * rng.normal(size=u.shape)
    integral = H**1.5 * 0.1 * rng.normal(size=u.shape)
    k2, mask = spectral_grid(d, n)
    linear = REACTION - NU * k2

    def fft(x):
        return np.fft.rfftn(x, axes=axes)

    def ifft(x):
        return np.fft.irfftn(x, s=shape, axes=axes)

    def f(x):
        return ifft(mask * fft(-REACTION * ifft(mask * fft(x)) ** 3))

    # Real-grid white has Fourier power N^d. Parseval for its raw
    # amplitude gives point rate sigma² times the mean of q divided by dx^d.
    multiplicity = np.repeat(2, n // 2 + 1)
    multiplicity[[0, -1]] = 1
    rate = SIGMA**2 * np.sum(multiplicity * (1 + k2) ** -4) / LENGTH**d
    if not noise:
        w *= 0
        integral *= 0
        rate = 0
    a0, a1, b0, b1, s0, s1 = np.zeros((6, 6, 6))
    a0[1, 0] = a1[1, 0] = b0[2, 0] = b1[2, 0] = 1
    s0[3, 0], s0[4, 0] = 1, -1
    s1[3, 0], s1[4, 0], s1[5, 0], s1[5, 4] = -1, 1, -1, 1
    alpha = [[0.5, 0.5, 0, 0, 0, 0], [-1, 0, 1, 0, 0, 0], [-0.5, 0, 0, 0.25, 0.25, 0]]
    beta = [
        [0, 1, 0, 0, 0, 0],
        [1, -1, 0, 0, 0, 0],
        [0.5, 0, -0.5, 0, 0, 0],
        [1, 0, 0, -0.5, -0.5, 0],
        [0.5, 0, 0, 0, 0, -0.5],
    ]
    fs, bs, ds = [], [], []
    for i in range(6):
        stage0 = u + sum(
            a0[i, j] * H * ds[j] + (b0[i, j] * H + s0[i, j] * sqrt(H)) * bs[j]
            for j in range(i)
        )
        stage1 = u + sum(
            a1[i, j] * H * ds[j] + (b1[i, j] * H + s1[i, j] * sqrt(H)) * bs[j]
            for j in range(i)
        )
        fs.append(f(stage0))
        bs.append(stage1)
        ds.append(ifft(linear * fft(stage0)) + fs[-1])
    wf = (H, integral / H, H * rate)
    wb = (
        w,
        integral / H,
        rate - w * w / H,
        (integral * rate - w**3 / 3) / H,
        w * rate - w**3 / (3 * H),
    )
    bracket = sum(
        q * np.tensordot(a, fs, axes=1) for a, q in zip(alpha, wf, strict=True)
    )
    bracket += sum(
        q * np.tensordot(a, bs, axes=1) for a, q in zip(beta, wb, strict=True)
    )
    expected = np.exp(H * linear) * fft(u) + np.exp(H / 2 * linear) * (
        fft(bracket) + linear * fft(bs[0] * (integral - H * w / 2))
    )
    return fft(u), (fft(w), fft(integral)), expected


@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("x64,tol", [(True, 1e-12), (False, 1e-5)])
def test_erkm15_supplied_pair_matches_numpy(d, x64, tol):
    with _precision(x64):
        m = erkm(d, 8, H)
        u, pair, expected = oracle(d)
        structure = jax.tree.structure(m.sample_increment(jax.random.key(5002)))
        actual = np.asarray(
            jax.jit(lambda y, inc: m.step_with_increment(y, inc))(
                jnp.asarray(u),
                jax.tree.unflatten(structure, tuple(map(jnp.asarray, pair))),
            )
        )
        discrepancy = np.max(np.abs(actual - expected)) / np.max(np.abs(expected))
        print(f"ERKM1.5 NumPy d={d} x64={x64}: normwise {discrepancy:.9g}")
        assert discrepancy <= tol


def test_erkm15_zero_noise():
    u, pair, expected = oracle(1, noise=False)
    m = erkm(1, 8, H, sigma=0)
    structure = jax.tree.structure(m.sample_increment(jax.random.key(5002)))
    value = np.asarray(
        m.step_with_increment(
            jnp.asarray(u), jax.tree.unflatten(structure, tuple(map(jnp.asarray, pair)))
        )
    )
    np.testing.assert_allclose(value, expected, rtol=1e-12, atol=1e-13)
    heat = erkm(1, 8, H, lambda_=0, sigma=0)
    etdrk = solver(1, 8, H, scheme="etdrk", lambda_=0, sigma=0)
    key = jax.random.key(5002)
    assert (
        np.asarray(heat.step_fourier(jnp.asarray(u), key=key)).tobytes()
        == np.asarray(etdrk.step_fourier(jnp.asarray(u), key=key)).tobytes()
    )


@pytest.mark.parametrize(
    "options,match",
    [
        ({"noise_type": "additive"}, "multiplicative"),
        ({"use_taming": True}, "taming"),
        ({"noise_symmetry": "even"}, "noise_symmetry"),
        ({"use_milstein": True}, "Milstein"),
        ({"order": 2}, "order=1"),
    ],
)
def test_erkm15_rejects(options, match):
    with pytest.raises(ValueError, match=match):
        erkm(1, 8, H, **options)


def test_bounded_rejects_erkm15():
    with pytest.raises((ValueError, TypeError), match="scheme"):
        bounded.StochasticAllenCahn(1, LENGTH, 8, H, scheme="erkm15")


def parseval(n):
    w = jnp.full((n // 2 + 1,), 2.0).at[0].set(1).at[-1].set(1)
    return (LENGTH / n**2) * w


@lru_cache(maxsize=6)
def exact_simulator(levels):
    u = initial()
    heat = u * jnp.exp(-NU * jnp.arange(N // 2 + 1) ** 2)
    weights = parseval(N)
    sigma = S * sqrt(LENGTH)
    methods = tuple(
        erkm(
            1,
            N,
            2.0**-j,
            lambda_=0,
            sigma=sigma,
            noise_spectrum=Modes([(0,)]),
            noise_alpha=1,
            dealiasing_fraction=2 / 3,
        )
        for j in levels
    )
    tree = jax.tree.structure(methods[0].sample_increment(jax.random.key(0)))

    def one(key):
        hf = 1 / 128
        dw, independent = sqrt(hf) * jax.random.normal(key, (2, 128), jnp.float64)
        temporal = hf / 2 * (dw + independent / sqrt(3))
        target = heat * jnp.exp(S * dw.sum() - S * S / 2)
        errors = []
        for j, m in zip(levels, methods, strict=True):
            block = dw.reshape(2**j, -1)
            w = block.sum(axis=1)
            phase = (
                temporal.reshape(block.shape)
                + hf * jnp.arange(block.shape[1] - 1, -1, -1) * block
            ).sum(axis=1)
            arrays = tuple(
                sigma * jax.vmap(lambda x: raw_dc(u, x))(v) for v in (w, phase)
            )
            pair = jax.tree.unflatten(tree, arrays)
            errors.append(jnp.sum(weights * abs(roll(m, u, pair) - target) ** 2))
        return jnp.stack(errors)

    return jax.jit(jax.vmap(one))


def collect(key, paths, levels=LEVELS):
    f = exact_simulator(levels)
    batches = jax.random.split(key, paths).reshape(-1, BATCH)
    return np.concatenate([np.asarray(f(batch)) for batch in batches]).T


def fitted(squared, seed=5014):
    rms, rse = statistics(squared)
    slope = np.polyfit(np.log(HS), np.log(rms), 1)[0]
    boot, local_boot = bootstrap_slopes(squared, seed=seed)
    ci = np.quantile(boot, [0.005, 0.995])
    local = np.diff(np.log(rms)) / np.diff(np.log(HS))
    local_ci = np.quantile(local_boot, [0.005, 0.995], axis=0).T
    return slope, ci, rms, rse, local, local_ci, boot.std(ddof=1)


def print_fit(label, results):
    slope, ci, rms, rse, local, local_ci, _ = results
    print(
        f"{label}: slope={slope:.9g}; 99% CI [{display(ci)}]; RMS [{display(rms)}]; "
        f"RSE [{display(rse)}]; local [{display(local)}]; "
        f"local 99% CI [{display(local_ci)}]"
    )


@pytest.mark.slow
def test_erkm15_exact_order():
    """Compare the exact same Brownian endpoint to lognormal spectral heat."""
    report = fitted(collect(jax.random.key(5012), PATHS))
    slope, ci, _, rse, *_, se = report
    result = verdict(slope, ci, BAND)
    print_fit(f"ERKM1.5 paired {result}", report)
    independent = jax.random.key(5013)
    samples = {
        j: collect(jax.random.fold_in(independent, j), PATHS, (j,))[0] for j in LEVELS
    }
    fit, max_rse = independent_level_order(
        HS, LEVELS, independent, lambda _key, j: samples[j], 1.5, BAND
    )
    rms, rse_i = statistics(np.stack([samples[j] for j in LEVELS]))
    z = abs(slope - fit.fitted) / hypot(se, fit.fitted_se)
    radius = NormalDist().inv_cdf(0.995) * fit.fitted_se
    bounds = [fit.fitted - radius, fit.fitted + radius]
    print(
        f"ERKM1.5 independent {fit.status}: slope={fit.fitted:.9g}; "
        f"99% CI [{display(bounds)}]; RMS [{display(rms)}]; RSE [{display(rse_i)}]; "
        f"local [{display(np.diff(np.log(rms)) / np.diff(np.log(HS)))}]; z={z:.9g}"
    )
    assert result == fit.status == "PASS"
    assert max(max(rse), max_rse) <= 0.04 and z <= 3


@pytest.mark.slow
@pytest.mark.parametrize("n", [8, 16, 64])
def test_erkm15_cubic_diagnostic(n):
    """Use one fine Wiener pair path for all runs and conserve its moments."""
    options = dict(lambda_=1)
    fine = (
        solver(1, n, 2.0**-11, **options) if n < 64 else erkm(1, n, 2.0**-11, **options)
    )
    methods = tuple(erkm(1, n, h, **options) for h in HS)
    others = tuple(solver(1, n, h, **options) for h in HS) if n < 64 else ()
    x = LENGTH / n * jnp.arange(n)
    u = jnp.fft.rfft((0.3 + 0.6 * jnp.cos(x) - 0.1 * jnp.sin(3 * x))[None])
    weights = parseval(n)

    def one(key):
        pair = jax.vmap(fine.sample_increment)(jax.random.split(key, 2**11))
        reference = roll(fine, u, pair)
        values = []
        for i, j in enumerate(LEVELS):
            group = jax.tree.map(lambda x, j=j: x.reshape(2**j, -1, *u.shape), pair)
            kicks = jax.vmap(fine.coarsen_increments)(group)
            v = roll(methods[i], u, kicks)
            differences = [v - reference]
            if others:
                w = roll(others[i], u, kicks)
                differences.extend((w - reference, v - w))
            values.append(
                jnp.stack([jnp.sum(weights * abs(x) ** 2) for x in differences])
            )
        return jnp.stack(values)

    evaluate = jax.jit(jax.vmap(one))
    key = jax.random.fold_in(jax.random.key(5015), n)
    batches = jax.random.split(key, 1024).reshape(-1, BATCH)
    squared = np.concatenate([np.asarray(evaluate(batch)) for batch in batches])
    names = (
        ("ERKM1.5 fine error", "EWP fine error", "EWP minus ERKM1.5")
        if others
        else ("ERKM1.5 fine error",)
    )
    for name, value in zip(names, squared.transpose(2, 1, 0), strict=True):
        assert np.isfinite(value).all()
        print_fit(f"{name} N={n} DIAGNOSTIC", fitted(value))
