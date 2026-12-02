"""Fixed-path and fixed-state verification of the EWP increment trace."""

import warnings
from functools import lru_cache, partial
from math import hypot
from statistics import NormalDist

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_galilean_reference import verdict
from test_independent_order import independent_level_order
from test_multiplicative_erkm import fitted, print_fit
from test_multiplicative_wagner_platen import (
    LENGTH,
    NU,
    REACTION,
    SIGMA,
    H,
    oracle_case,
    roll,
    solver,
)
from test_reaction_diffusion import _precision, spectral_grid
from test_wagner_platen_order import BATCH, HS, LEVELS, display, statistics

from exponax_spde.noise import Modes

INCREMENT = partial(solver, ewp_trace="increment")
BAND = (1.3, 1.7)
PATHS = 1792  # Frozen from the disjoint squared-error pilot.


def geometry(n, d, q=None):
    """From white cell variance 1, each physical impulse is irfft(a) shifted."""
    shape = (n,) * d
    axes = tuple(range(-d, 0))

    def fft(y):
        return np.fft.rfftn(y, axes=axes)

    def ifft(y):
        return np.fft.irfftn(y, s=shape, axes=axes)

    k2, mask = spectral_grid(d, n)
    if q is None:
        q = (1 + k2) ** -4
    directions = np.eye(n**d).reshape(-1, *shape)
    g = ifft(SIGMA * np.sqrt(q / (LENGTH / n) ** d) * fft(directions))
    return fft, ifft, k2, mask, g


@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("x64,tol", [(True, 1e-12), (False, 1e-5)])
def test_increment_trace_numpy_oracle(d, x64, tol):
    u_hat, pair, expected_exact = oracle_case(d)
    fft, ifft, k2, mask, g = geometry(8, d)

    def p(y):
        return ifft(mask * fft(y))

    u, w = ifft(u_hat), ifft(pair[0])
    exact = np.sum(p(u * g) ** 2, axis=0)
    delta = (p(u * w) ** 2 - H * exact) * (-6 * REACTION * p(u)) * H / 4
    expected = expected_exact + np.exp(H / 2 * (REACTION - NU * k2)) * mask * fft(delta)
    with _precision(x64):
        m = INCREMENT(d, 8, H)
        template = m.sample_increment(jax.random.key(5100))
        pair = jax.tree.unflatten(
            jax.tree.structure(template), tuple(map(jnp.asarray, pair))
        )
        actual = np.asarray(
            jax.jit(lambda y, pair: m.step_with_increment(y, pair))(
                jnp.asarray(u_hat), pair
            )
        )
    error = np.max(abs(actual - expected)) / np.max(abs(expected))
    print(f"increment oracle d={d} x64={x64}: {error:.9g}")
    assert error <= tol


def test_increment_trace_dc_ratio():
    n = 8
    q = np.zeros(n // 2 + 1)
    q[0] = 1
    fft, ifft, k2, mask, g = geometry(n, 1, q)
    u_hat = np.fft.rfft((0.4 + 0.2 * np.cos(2 * np.pi * np.arange(n) / n))[None])
    options = dict(noise_spectrum=Modes([(0,)]), noise_alpha=1)
    ex = solver(1, n, H, **options)
    inc = INCREMENT(1, n, H, **options)
    w = 0.04
    pair = jax.tree.structure(ex.sample_increment(jax.random.key(5100)))
    pair = jax.tree.unflatten(
        pair, (jnp.asarray(fft(np.full((1, n), w))), jnp.zeros_like(u_hat))
    )
    delta = np.asarray(
        inc.step_with_increment(u_hat, pair) - ex.step_with_increment(u_hat, pair)
    )
    pu = ifft(mask * u_hat)
    c = np.sum(g[:, 0] ** 2)
    exact = (
        np.exp(H / 2 * (REACTION - NU * k2))
        * mask
        * fft(-6 * REACTION * pu**3 * c)
        * H**2
        / 4
    )
    ratio = w**2 / (H * c)
    np.testing.assert_allclose(delta, (ratio - 1) * exact, rtol=1e-12, atol=1e-14)
    print(f"DC trace ratio {ratio:.12g}")


@pytest.mark.parametrize(
    "scheme,trace", [("etdrk", "exact"), ("erkm15", "increment"), ("ewp", "other")]
)
def test_increment_trace_rejections(scheme, trace):
    with pytest.raises(ValueError, match="ewp_trace"):
        solver(1, 8, H, scheme=scheme, ewp_trace=trace)


def test_increment_trace_no_grid_cost_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        INCREMENT(2, 16, H)
    assert not any("grid-dependent cost" in str(w.message) for w in caught)


def modes(d):
    return [(0,) * d, *[tuple(1 if i == j else 0 for i in range(d)) for j in range(d)]]


@pytest.mark.parametrize(
    "d,n,explicit,index",
    [
        (1, 8, False, 0),
        (1, 8, True, 1),
        (1, 16, False, 2),
        (1, 16, True, 3),
        (2, 8, False, 4),
        (2, 8, True, 5),
    ],
)
def test_increment_trace_unbiased(d, n, explicit, index):
    """Conditional Gaussian square with analytic sqrt(2/M) relative SE."""
    shape = (n,) * d
    coords = np.indices(shape) * LENGTH / n
    y = 0.3 + 0.25 * np.cos(coords[0]) + 0.15 * np.sin(coords[0])
    if d == 2:
        y = y + 0.1 * np.cos(coords[1])
    options = {}
    q = None
    if explicit:
        options = dict(noise_spectrum=Modes(modes(d)), noise_alpha=1)
        q = np.zeros((*shape[:-1], n // 2 + 1))
        for mode in modes(d):
            q[mode] = 1
            if mode[-1] == 0:
                q[tuple(-v % n for v in mode)] = 1
    fft, ifft, _, mask, g = geometry(n, d, q)
    t = np.sum(ifft(mask * fft(g * y)) ** 2, axis=0)
    model = INCREMENT(d, n, H, **options)

    @jax.jit
    def totals(keys):
        w = jax.vmap(model.sample_increment)(keys)[0][:, 0]
        axes = tuple(range(-d, 0))
        grid = jnp.fft.irfftn(w, s=shape, axes=axes)
        projection = jnp.fft.irfftn(
            mask * jnp.fft.rfftn(y * grid, axes=axes), s=shape, axes=axes
        )
        square = projection**2 / H
        return jnp.sum(square, axis=0), jnp.sum(square**2, axis=0)

    paths = 65536
    first = np.zeros(shape)
    second = first.copy()
    key = jax.random.fold_in(jax.random.key(5101), index)
    for batch in jax.random.split(key, paths).reshape(-1, 256):
        a, b = map(np.asarray, totals(batch))
        first += a
        second += b
    mean = first / paths
    observed = np.sqrt(np.maximum(0, (second - first**2 / paths) / (paths - 1)) / paths)
    z = (mean - t) / (t * np.sqrt(2 / paths))
    print(
        f"unbiasedness d={d} N={n} spectrum={'Modes' if explicit else 'Matern'} "
        f"max |z|={np.max(abs(z)):.7g}, max observed RSE={np.max(observed / mean):.7g}"
    )
    print(f"point z: {display(z.ravel())}")
    assert np.max(abs(z)) <= 4 and np.max(observed / mean) <= 0.04


@lru_cache(maxsize=12)
def build_case(n, d, levels, mask=0.5, fine_reference=False):
    """Return one path's squared L2 differences, retaining only this batch."""
    options = dict(lambda_=1, dealiasing_fraction=mask)
    if d == 2:
        options.update(noise_spectrum=Modes(modes(d)), noise_alpha=1)
    fine_level = 11 if fine_reference else 7
    fine = solver(d, n, 2.0**-fine_level, **options)
    methods = tuple(
        (solver(d, n, 2.0**-j, **options), INCREMENT(d, n, 2.0**-j, **options))
        for j in levels
    )
    x = LENGTH / n * jnp.arange(n)
    u = 0.3 + 0.6 * jnp.cos(x) - 0.1 * jnp.sin(3 * x)
    if d == 2:
        u = jnp.broadcast_to(u[:, None], (n, n))
    u = jnp.fft.rfftn(u)[None]
    weights = (LENGTH / n**2) ** d * jnp.full((n // 2 + 1,), 2.0).at[0].set(1).at[
        -1
    ].set(1)

    def one(key):
        pair = jax.vmap(fine.sample_increment)(jax.random.split(key, 2**fine_level))
        ref = roll(fine, u, pair) if fine_reference else None
        values = []
        for j, (a, b) in zip(levels, methods, strict=True):
            groups = jax.tree.map(lambda x, j=j: x.reshape(2**j, -1, *u.shape), pair)
            kicks = (
                jax.vmap(fine.coarsen_increments)(groups) if j < fine_level else pair
            )
            lhs, rhs = roll(a, u, kicks), roll(b, u, kicks)
            differences = (
                (lhs - rhs,) if ref is None else (lhs - rhs, lhs - ref, rhs - ref)
            )
            values.append(
                jnp.stack([jnp.sum(weights * abs(x) ** 2) for x in differences])
            )
        return jnp.stack(values)

    return jax.jit(jax.vmap(one))


def collect(key, paths, n=16, d=1, levels=LEVELS, mask=0.5, fine_reference=False):
    f = build_case(n, d, levels, mask, fine_reference)
    batches = jax.random.split(key, paths).reshape(-1, BATCH if d == 1 else 8)
    return np.concatenate([np.asarray(f(batch)) for batch in batches]).transpose(
        2, 1, 0
    )


@pytest.mark.slow
def test_increment_trace_order():
    """Conditional-centred local RMS O(h²) yields a strong 1.5 difference."""
    report = fitted(collect(jax.random.key(5112), PATHS)[0], seed=5114)
    slope, ci, _, rse, *_, se = report
    result = verdict(slope, ci, BAND)
    print_fit(f"increment trace paired {result}", report)
    independent = jax.random.key(5113)
    samples = {
        j: collect(jax.random.fold_in(independent, j), PATHS, levels=(j,))[0, 0]
        for j in LEVELS
    }
    fit, max_rse = independent_level_order(
        HS, LEVELS, independent, lambda _key, j: samples[j], 1.5, BAND
    )
    rms, rse_i = statistics(np.stack([samples[j] for j in LEVELS]))
    z = abs(slope - fit.fitted) / hypot(se, fit.fitted_se)
    radius = NormalDist().inv_cdf(0.995) * fit.fitted_se
    bounds = [fit.fitted - radius, fit.fitted + radius]
    print(
        f"increment trace independent {fit.status}: slope={fit.fitted:.9g}; "
        f"99% CI [{display(bounds)}]; RMS [{display(rms)}]; RSE [{display(rse_i)}]; "
        f"local [{display(np.diff(np.log(rms)) / np.diff(np.log(HS)))}]; z={z:.9g}"
    )
    assert result == fit.status == "PASS"
    assert max(max(rse), max_rse) <= 0.04 and z <= 3


@pytest.mark.slow
@pytest.mark.parametrize(
    "n,d,mask,reference,seed",
    [
        (8, 1, 0.5, True, 5115),
        (16, 1, 0.5, True, 5115),
        (16, 1, None, False, 5116),
        (64, 2, 0.5, False, 5117),
    ],
)
def test_increment_trace_diagnostic(n, d, mask, reference, seed):
    key = (
        jax.random.fold_in(jax.random.key(seed), n)
        if seed == 5115
        else jax.random.key(seed)
    )
    squared = collect(
        key, 1024 if d == 1 else 128, n, d, mask=mask, fine_reference=reference
    )
    names = (
        ("difference", "exact reference error", "increment reference error")
        if reference
        else ("difference",)
    )
    for name, value in zip(names, squared, strict=True):
        assert np.isfinite(value).all()
        print_fit(
            f"increment trace {name} d={d} N={n} mask={mask} DIAGNOSTIC",
            fitted(value, seed=5114),
        )
