"""Independent Eq. (3) replay and exact heat convergence for multiplicative EWP."""

from functools import lru_cache
from math import hypot, sqrt
from statistics import NormalDist

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_exact_multiplicative_reference import LENGTH, NU, N, S, initial, model, raw_dc
from test_galilean_reference import verdict
from test_independent_order import independent_level_order
from test_reaction_diffusion import _precision, spectral_grid
from test_wagner_platen_order import (
    BATCH,
    HS,
    LEVELS,
    bootstrap_slopes,
    display,
    statistics,
)

from exponax_spde import StochasticAllenCahn, bounded
from exponax_spde.noise import Modes

H = 1 / 32
SIGMA = 0.4
REACTION = 0.4
SCHEMES = ("EWP", "Milstein", "Euler–Maruyama")
ORDERS = (1.5, 1, 0.5)
BANDS = ((1.3, 1.7), (0.85, 1.15), (0.4, 0.6))
PATHS = 9600  # Frozen from the disjoint squared-error pilot.


def solver(d, n, h, **kwargs):
    options = dict(
        diffusivity=NU,
        lambda_=REACTION,
        sigma=SIGMA,
        noise_alpha=4.0,
        dealiasing_fraction=0.5,
        noise_type="multiplicative",
        scheme="ewp",
    )
    return StochasticAllenCahn(d, LENGTH, n, h, **(options | kwargs))


def oracle_case(d):
    n = 8
    shape = (n,) * d
    axes = tuple(range(-d, 0))
    rng = np.random.default_rng([4901, d])
    u = 0.2 + 0.1 * rng.normal(size=(1, *shape))
    w = np.sqrt(H) * 0.2 * rng.normal(size=u.shape)
    t = H**1.5 * 0.1 * rng.normal(size=u.shape)

    def to_hat(x):
        return np.fft.rfftn(x, axes=axes)

    def to_grid(x):
        return np.fft.irfftn(x, s=shape, axes=axes)

    k2, mask = spectral_grid(d, n)
    a = REACTION - NU * k2
    u_hat = to_hat(u)
    p_u = to_grid(mask * u_hat)
    f = -REACTION * mask * to_hat(p_u**3)
    drift = a * u_hat + f
    # For grid white e_i, q enters through sqrt(q/dx^d) before the FFT.
    # Its filtered directions include sigma. The sum of g_i² is the rate c.
    white_basis = np.eye(n**d).reshape(n**d, *shape)
    q = (1 + k2) ** -4
    g = to_grid(SIGMA * np.sqrt(q / (LENGTH / n) ** d) * to_hat(white_basis))
    trace = -6 * REACTION * p_u * np.sum(to_grid(mask * to_hat(u * g)) ** 2, axis=0)
    derivative = (
        -3 * REACTION * p_u**2 * to_grid(mask * (0.5 * H**2 * drift + to_hat(u * t)))
    )
    var = H * np.sum(g**2, axis=0)
    hermite = w + (w**2 - var) / 2 + (w**3 - 3 * var * w) / 6
    bracket = (
        H * f
        + mask * to_hat(derivative + H**2 / 4 * trace)
        + to_hat(u * hermite + to_grid(drift) * (H * w - t))
        + a * to_hat(u * (t - H * w / 2))
    )
    expected = np.exp(H * a) * u_hat + np.exp(H * a / 2) * bracket
    return u_hat, (to_hat(w), to_hat(t)), expected


@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("x64,tol", [(True, 1e-12), (False, 1e-5)])
def test_ewp_supplied_pair_matches_numpy(d, x64, tol):
    with _precision(x64):
        u, pair, expected = oracle_case(d)
        method = solver(d, 8, H)
        topology = jax.tree.structure(method.sample_increment(jax.random.key(4901)))
        inputs = jax.tree.unflatten(topology, tuple(map(jnp.asarray, pair)))
        actual = np.asarray(
            jax.jit(lambda y, inc: method.step_with_increment(y, inc))(
                jnp.asarray(u), inputs
            )
        )
        discrepancy = np.max(np.abs(actual - expected)) / np.max(np.abs(expected))
        print(f"NumPy oracle d={d} x64={x64}: normwise {discrepancy:.9g}")
        assert discrepancy <= tol


def test_zero_noise_heat_is_bit_identical():
    options = {"lambda_": 0, "sigma": 0, "dealiasing_fraction": 2 / 3}
    ewp = solver(1, N, H, **options)
    etdrk = solver(1, N, H, scheme="etdrk", order=2, use_taming=False, **options)
    u = initial()
    key = jax.random.key(4902)
    result = np.asarray(jax.jit(lambda y: ewp.step_fourier(y, key=key))(u))
    observed = np.asarray(jax.jit(lambda y: etdrk.step_fourier(y, key=key))(u))
    assert result.tobytes() == observed.tobytes()


def test_wiener_pair_coarsens_both_leaves():
    method = solver(1, 8, H)
    keys = jax.random.split(jax.random.key(4902), 4)
    pair = jax.vmap(method.sample_increment)(keys)
    coarse = method.coarsen_increments(pair)
    dw, time_integral = map(np.asarray, pair)
    np.testing.assert_allclose(np.asarray(coarse[0]), dw.sum(axis=0), rtol=1e-14)
    expected = np.sum(
        time_integral + H * np.arange(3, -1, -1)[:, None, None] * dw, axis=0
    )
    np.testing.assert_allclose(np.asarray(coarse[1]), expected, rtol=1e-14)


@pytest.mark.parametrize(
    "options,match",
    [
        ({"noise_type": "additive"}, "multiplicative"),
        ({"use_taming": True}, "taming"),
        ({"noise_symmetry": "even"}, "noise_symmetry"),
        ({"use_milstein": True}, "Milstein"),
        ({"order": 2}, "fixed Wagner"),
    ],
)
def test_ewp_rejects_unsupported_options(options, match):
    with pytest.raises(ValueError, match=match):
        solver(1, 8, H, **options)


def test_bounded_rejects_ewp():
    with pytest.raises((TypeError, ValueError), match="scheme"):
        bounded.StochasticAllenCahn(1, LENGTH, 8, H, scheme="ewp")


def roll(stepper, state, increments):
    def advance(value, kick):
        return stepper.step_with_increment(value, kick), None

    return jax.lax.scan(advance, state, increments)[0]


@lru_cache(maxsize=7)
def exact_simulator(levels):
    u = initial()
    heat = u * jnp.exp(-NU * jnp.arange(N // 2 + 1) ** 2)
    multiplicity = jnp.full((N // 2 + 1,), 2.0).at[0].set(1).at[-1].set(1)
    weights = LENGTH / N**2 * multiplicity
    ewp = tuple(
        solver(
            1,
            N,
            2.0**-j,
            lambda_=0,
            sigma=S * sqrt(LENGTH),
            noise_spectrum=Modes([(0,)]),
            noise_alpha=1.0,
            dealiasing_fraction=2 / 3,
        )
        for j in levels
    )
    milstein = tuple(model(2.0**-j, True) for j in levels)
    euler = tuple(model(2.0**-j, False) for j in levels)
    topology = jax.tree.structure(ewp[0].sample_increment(jax.random.key(0)))

    def one(key):
        hf = 1 / 128
        dw, independent = sqrt(hf) * jax.random.normal(key, (2, 128), jnp.float64)
        temporal = hf / 2 * (dw + independent / sqrt(3))
        target = heat * jnp.exp(S * dw.sum() - S * S / 2)
        errors = []
        for level, e, m, em in zip(levels, ewp, milstein, euler, strict=True):
            count = 2**level
            block_w = dw.reshape(count, -1)
            n = block_w.shape[-1]
            w = block_w.sum(axis=1)
            integral = (
                temporal.reshape(count, -1) + hf * jnp.arange(n - 1, -1, -1) * block_w
            ).sum(axis=1)
            raw_w = jax.vmap(lambda x: raw_dc(u, x))(w)
            raw_i = jax.vmap(lambda x: raw_dc(u, x))(integral)
            intensity = S * sqrt(LENGTH)
            pair = jax.tree.unflatten(topology, (intensity * raw_w, intensity * raw_i))
            terminal = (roll(e, u, pair), roll(m, u, raw_w), roll(em, u, raw_w))
            errors.append(
                jnp.asarray([jnp.sum(weights * abs(x - target) ** 2) for x in terminal])
            )
        return jnp.stack(errors)

    return jax.jit(jax.vmap(one))


def collect_exact(key, paths, levels=LEVELS):
    evaluate = exact_simulator(levels)
    batches = jax.random.split(key, paths).reshape(-1, BATCH)
    return np.concatenate([np.asarray(evaluate(group)) for group in batches]).transpose(
        1, 2, 0
    )


@pytest.mark.slow
def test_multiplicative_ewp_exact_order():
    """Use lognormal heat at the same Brownian endpoint, with physical Parseval."""
    pilot_free = collect_exact(jax.random.key(4912), PATHS)
    trial_seed = jax.random.key(4913)
    samples = {
        j: collect_exact(jax.random.fold_in(trial_seed, j), PATHS, (j,))[0]
        for j in LEVELS
    }
    failures = []
    for i, (name, order, band) in enumerate(zip(SCHEMES, ORDERS, BANDS, strict=True)):
        squared = pilot_free[:, i]
        rms, rse = statistics(squared)
        slope = np.polyfit(np.log(HS), np.log(rms), 1)[0]
        slope_draws, locals_draws = bootstrap_slopes(squared, seed=4914)
        ci = np.quantile(slope_draws, [0.005, 0.995])
        adjacent = np.diff(np.log(rms)) / np.diff(np.log(HS))
        local_ci = np.quantile(locals_draws, [0.005, 0.995], axis=0).T
        outcome = verdict(slope, ci, band)
        print(
            f"{name} paired {outcome}: slope={slope:.9g}; 99% CI [{display(ci)}]; "
            f"RMS [{display(rms)}]; RSE [{display(rse)}]; "
            f"local [{display(adjacent)}] 99% intervals [{display(local_ci)}]"
        )
        if outcome != "PASS" or max(rse) > 0.04:
            failures.append(f"{name} paired {outcome}, RSE={max(rse):.3g}")
        fit, rse_max = independent_level_order(
            HS,
            LEVELS,
            trial_seed,
            lambda _key, j, method=i: samples[j][method],
            order,
            band,
        )
        rms, rse = statistics(np.stack([samples[j][i] for j in LEVELS]))
        half = NormalDist().inv_cdf(0.995) * fit.fitted_se
        z = abs(slope - fit.fitted) / hypot(slope_draws.std(ddof=1), fit.fitted_se)
        adjacent = np.diff(np.log(rms)) / np.diff(np.log(HS))
        print(
            f"{name} independent {fit.status}: slope={fit.fitted:.9g}; "
            f"99% CI [{display([fit.fitted - half, fit.fitted + half])}]; "
            f"RMS [{display(rms)}]; RSE [{display(rse)}]; local [{display(adjacent)}]; "
            f"z={z:.9g}"
        )
        if fit.status != "PASS" or rse_max > 0.04 or z > 3:
            failures.append(
                f"{name} independent {fit.status}, RSE={rse_max:.3g}, z={z:.3g}"
            )
    assert not failures, ", ".join(failures)


@pytest.mark.slow
def test_multiplicative_ewp_spatial_cubic_diagnostic():
    """Couple coarse EWP and Milstein to a fine EWP reference."""
    N, FINE, DIAGNOSTIC_PATHS = 8, 11, 1024
    fine = solver(1, N, 2.0**-FINE, lambda_=1)
    methods = tuple(
        (
            solver(1, N, h, lambda_=1),
            solver(
                1,
                N,
                h,
                lambda_=1,
                scheme="etdrk",
                order=2,
                use_taming=False,
                use_milstein=True,
            ),
        )
        for h in HS
    )
    x = LENGTH / N * jnp.arange(N)
    state = jnp.fft.rfft((0.3 + 0.6 * jnp.cos(x) - 0.1 * jnp.sin(3 * x))[None])
    weights = (LENGTH / N**2) * jnp.full((N // 2 + 1,), 2).at[0].set(1).at[-1].set(1)

    def one_path(key):
        pairs = jax.vmap(fine.sample_increment)(jax.random.split(key, 2**FINE))
        target = roll(fine, state, pairs)
        results = []
        for level, (wagner, milstein) in zip(LEVELS, methods, strict=True):
            groups = jax.tree.map(
                lambda jump, level=level: jump.reshape(2**level, -1, *state.shape),
                pairs,
            )
            kicks = jax.vmap(fine.coarsen_increments)(groups)
            errors = (
                roll(wagner, state, kicks) - target,
                roll(milstein, state, kicks[0] / SIGMA) - target,
            )
            results.append(
                jnp.asarray([jnp.sum(weights * abs(error) ** 2) for error in errors])
            )
        return jnp.stack(results)

    evaluate = jax.jit(jax.vmap(one_path))
    samples = []
    for keys in jax.random.split(jax.random.key(4915), DIAGNOSTIC_PATHS).reshape(
        -1, BATCH
    ):
        samples.append(np.asarray(evaluate(keys)))
    full = np.concatenate(samples).transpose(2, 1, 0)
    for name, squared in zip(("EWP", "Milstein"), full, strict=True):
        rms, rse = statistics(squared)
        log_step = np.log(HS)
        slope = np.polyfit(log_step, np.log(rms), 1)[0]
        local = np.diff(np.log(rms)) / np.diff(log_step)
        slopes, local_slopes = bootstrap_slopes(squared, seed=4914)
        ci = np.quantile(slopes, [0.005, 0.995])
        local_ci = np.quantile(local_slopes, [0.005, 0.995], axis=0).T
        print(
            f"{name} DIAGNOSTIC: slope={slope:.9g}; 99% CI [{display(ci)}]; "
            f"RMS [{display(rms)}]; RSE [{display(rse)}]; "
            f"local [{display(local)}] 99% intervals [{display(local_ci)}]"
        )
