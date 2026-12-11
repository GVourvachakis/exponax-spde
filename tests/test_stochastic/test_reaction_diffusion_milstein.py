"""Registered supplied-kick, moment and same-path order gates for #174 PR-3."""

import math
from functools import partial

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_reaction_diffusion_lie import normwise_error, squared_wavenumbers
from test_reaction_diffusion_multiplicative import (
    BOUND,
    DIAGONAL_SIGMA,
    LENGTH,
    LEVELS,
    NU,
    B,
    C,
    N,
    check_family,
    cubic,
    em,
    family,
    initial_hat,
    real_modes,
    requires_x64,
    sample_batches,
)

from exponax_spde import StochasticAllenCahn
from exponax_spde.noise import Modes

PATHS = 16_384
GRID, WIDTH, ALPHA, SIGMA, RATE = 16, 1 / 16, 4, 0.2, 1.8
POLYNOMIAL = (0.0, 0.08, 0.12, -0.7)


def fixture(d):
    x = LENGTH * np.arange(GRID) / GRID
    initial = 0.3 + 0.4 * np.cos(x) + 0.1 * np.cos(5 * x)
    if d == 2:
        initial = initial[:, None] + (0.15 * np.sin(x) - 0.08 * np.sin(5 * x))[None, :]
    axes = tuple(range(-d, 0))
    return initial[None], axes, np.fft.rfftn(initial[None], axes=axes)


def compare_steps(actual, target):
    return max(normwise_error(a, b) for a, b in zip(actual, target, strict=True))


def supplied_steps(model, state, increments):
    return np.asarray(
        jax.jit(jax.vmap(lambda inc: model.step_with_increment(state, inc)))(increments)
    )


@requires_x64
@pytest.mark.parametrize("d", (1, 2))
@pytest.mark.parametrize("order", (2, 4))
@pytest.mark.parametrize("milstein", (False, True), ids=("em", "milstein"))
def test_higher_order_allen_cahn_parity(d, order, milstein):
    """Same cubic split, supplied raw increments and unmasked old-state kick."""
    config = dict(
        diffusivity=NU,
        order=order,
        noise_type="multiplicative",
        use_milstein=milstein,
        sigma=SIGMA,
        noise_alpha=ALPHA,
        mean_noise=True,
        dealiasing_fraction=0.5,
    )
    stock = StochasticAllenCahn(
        d, LENGTH, GRID, WIDTH, lambda_=RATE, use_taming=False, **config
    )
    generic = em(d, GRID, WIDTH, reaction=cubic, first_order_coefficient=RATE, **config)
    _, _, state = fixture(d)
    root = jax.random.fold_in(jax.random.key(832101), d)
    keys = jax.vmap(partial(jax.random.fold_in, root))(jnp.arange(8))
    raw = jax.jit(jax.vmap(stock.sample_increment))(keys)
    error = compare_steps(
        supplied_steps(generic, state, raw), supplied_steps(stock, state, raw)
    )
    print(f"d={d} order={order} milstein={milstein}: 8 draws, max relative {error:.9g}")
    assert error <= BOUND


def polynomial(u):
    return 0.08 * u + 0.12 * u**2 - 0.7 * u**3


def numpy_etdrk3(state, z, d, axes):
    """Cox–Matthews stages with quadrature, not exponax's contour coefficients."""
    wave = [np.fft.fftfreq(GRID, 1 / GRID)] * (d - 1) + [
        np.fft.rfftfreq(GRID, 1 / GRID)
    ]
    mask = np.logical_and.reduce(
        [abs(k) <= 3 for k in np.meshgrid(*wave, indexing="ij")]
    )
    nodes, weights = np.polynomial.legendre.leggauss(32)
    nodes, weights = (1 + nodes) / 2, weights / 2

    def phi(m, z):
        return (
            np.exp(z[..., None] * (1 - nodes)) @ (weights * nodes ** (m - 1))
        ) / math.factorial(m - 1)

    def rhs(u_hat):
        values = np.fft.irfftn(mask * u_hat, s=(GRID,) * d, axes=axes)
        return mask * np.fft.rfftn(polynomial(values), axes=axes)

    f0 = rhs(state)
    f1 = rhs(np.exp(z / 2) * state + (WIDTH / 2) * phi(1, z / 2) * f0)
    drift = np.exp(z) * state
    p1, p2, p3 = (phi(m, z) for m in (1, 2, 3))
    f2 = rhs(drift + WIDTH * p1 * (2 * f1 - f0))
    return drift + WIDTH * (
        (p1 - 3 * p2 + 4 * p3) * f0 + (4 * p2 - 8 * p3) * f1 + (-p2 + 4 * p3) * f2
    )


@pytest.mark.parametrize("d", (1, 2))
@pytest.mark.parametrize("milstein", (False, True), ids=("em", "milstein"))
def test_order3_supplied_increment_oracle(d, milstein):
    """Full-spectrum q sum gives h sum(q)/L^d, with DC and Nyquist once."""
    x64 = jax.config.x64_enabled
    tolerance = BOUND if x64 else 2e-5
    u, axes, state = fixture(d)
    z = WIDTH * (C - NU * squared_wavenumbers(d, GRID))
    q = (1 + squared_wavenumbers(d, GRID)) ** -ALPHA
    full_grid = np.meshgrid(*([np.fft.fftfreq(GRID, 1 / GRID)] * d), indexing="ij")
    variance = WIDTH * np.sum((1 + sum(k**2 for k in full_grid)) ** -ALPHA) / LENGTH**d
    normals = np.random.default_rng(np.random.SeedSequence([832102, d]))
    white = normals.standard_normal((8, 1, *(GRID,) * d))
    raw = np.fft.rfftn(white, axes=axes) * np.sqrt(WIDTH * q / (LENGTH / GRID) ** d)
    dtype = np.complex128 if x64 else np.complex64
    state, raw = state.astype(dtype), raw.astype(dtype)
    stock = ex.stepper.generic.GeneralPolynomialStepper(
        d,
        LENGTH,
        GRID,
        WIDTH,
        order=3,
        linear_coefficients=(C / d, 0, NU),
        polynomial_coefficients=POLYNOMIAL,
        dealiasing_fraction=0.5,
    )
    stock_drift = np.asarray(jax.jit(lambda v: stock.step_fourier(v))(state))
    np_drift = numpy_etdrk3(state.astype(np.complex128), z, d, axes)
    dw = np.fft.irfftn(raw.astype(np.complex128), s=(GRID,) * d, axes=axes)
    kick = SIGMA * u * dw
    if milstein:
        kick += 0.5 * SIGMA**2 * u * (dw**2 - variance)
    noise = np.exp(z) * np.fft.rfftn(kick, axes=axes)
    model = em(
        d,
        GRID,
        WIDTH,
        order=3,
        reaction=polynomial,
        sigma=SIGMA,
        noise_alpha=ALPHA,
        use_milstein=milstein,
    )
    zero = em(
        d,
        GRID,
        WIDTH,
        order=3,
        reaction=polynomial,
        sigma=0,
        noise_alpha=ALPHA,
        use_milstein=milstein,
    )
    actual = supplied_steps(model, state, raw)
    errors = {
        "stock_drift": normwise_error(stock_drift, np_drift),
        "stock_plus_kick": compare_steps(actual, stock_drift + noise),
        "numpy": compare_steps(actual, np_drift + noise),
        "zero_intensity": normwise_error(
            supplied_steps(zero, state, raw[:1])[0], np_drift
        ),
    }
    if not x64:
        replay_key = jax.random.fold_in(jax.random.key(832102), d)
        replay_raw = jax.jit(lambda k: model.sample_increment(k))(replay_key)
        keyed = jax.jit(lambda v, k: model.step_fourier(v, key=k))(state, replay_key)
        errors["replay"] = normwise_error(
            supplied_steps(model, state, replay_raw[None])[0], keyed
        )
        coarse = jax.jit(lambda v: model.coarsen_increments(v))(raw)
        errors["coarsening"] = normwise_error(coarse, raw.sum(axis=0))
        assert actual.dtype == np.complex64
    print(f"d={d} milstein={milstein}: 8 draws, normwise errors={errors}")
    assert max(errors.values()) <= tolerance


def diagonal(h):
    return em(
        1,
        N,
        h,
        sigma=DIAGONAL_SIGMA,
        use_milstein=True,
        noise_spectrum=Modes([(0,)], (1,), reflect=False),
        mean_noise=True,
    )


@requires_x64
@pytest.mark.slow
def test_milstein_diagonal_chain_moments():
    """DC kick has physical variance h/L, so z=σ ΔW has variance b²h.

    Each orthonormal mode multiplies by exp(h A_k) U, where
    U=1+z+(z²-v)/2. Gaussian moments give E[U]=1 and
    E[U²]=1+v+v²/2. Independence raises the moments to the step count.
    """
    start = initial_hat()
    wave = np.repeat(np.arange(4), (1, 2, 2, 2))
    names = ("DC", "cos1", "sin1", "cos2", "sin2", "cos3", "sin3")
    mean = np.exp(C - NU * wave**2) * real_modes(start)
    z, rse, off_support = [], [], []
    for level in LEVELS:
        steps = 2**level
        model = diagonal(1 / steps)

        def one(key, model=model, steps=steps):
            def advance(carry, i):
                state, support_error = carry
                raw = model.sample_increment(jax.random.fold_in(key, i))
                support_error = jnp.maximum(
                    support_error, jnp.max(jnp.abs(raw[..., 1:]))
                )
                return (model.step_with_increment(state, raw), support_error), None

            initial = (jnp.asarray(start), jnp.asarray(0.0))
            state, support = jax.lax.scan(advance, initial, jnp.arange(steps))[0]
            return state[..., :4], support

        def batch(keys):
            raw, support = jax.vmap(one)(keys)
            return jnp.concatenate((raw[:, 0], support[:, None]), axis=-1)

        root = jax.random.fold_in(jax.random.key(832103), level)
        result = sample_batches(jax.jit(batch), root, PATHS)
        off_support.append(np.max(np.abs(result[:, 4])))
        modes = real_modes(result[:, None, :4])
        v = B**2 * model.dt
        power = mean**2 * (1 + v + v**2 / 2) ** steps
        for label, sample, target in (
            ("mean", modes, mean),
            ("second", modes**2, power),
        ):
            observed, stat, precision = family(sample, target)
            z.extend(stat)
            rse.extend(precision)
            for name, result, exact, zv, se in zip(
                names, observed, target, stat, precision, strict=True
            ):
                print(
                    f"j={level} {name} {label}: {result:.9g}/{exact:.9g}, "
                    f"z={zv:.7g}, RSE={se:.7g}"
                )
    print(f"max off-support raw Wiener coefficient={max(off_support):.9g}")
    check_family(z, rse, 70, paths=PATHS)
    assert np.all(np.asarray(off_support) == 0)


@requires_x64
@pytest.mark.slow
def test_milstein_diagonal_paired_strong_order():
    """Couple raw DC increments, recovering beta_T as sqrt(L)/N times their sum."""
    start = initial_hat()
    models = tuple(diagonal(2.0**-level) for level in LEVELS)
    fine = models[-1]
    substeps = 2 ** (LEVELS[-1] - LEVELS[0])
    counts = tuple(2 ** (LEVELS[-1] - level) for level in LEVELS)

    def one(key):
        def block(carry, block_index):
            states, brownian = carry
            indices = substeps * block_index + jnp.arange(substeps)
            keys = jax.vmap(partial(jax.random.fold_in, key))(indices)
            raw = jax.vmap(fine.sample_increment)(keys)
            updated = []
            for state, model, count in zip(states, models, counts, strict=True):
                grouped = raw.reshape(-1, count, 1, N // 2 + 1)
                kicks = jax.vmap(fine.coarsen_increments)(grouped) if count > 1 else raw

                def advance(u, kick, model=model):
                    return model.step_with_increment(u, kick), None

                updated.append(jax.lax.scan(advance, state, kicks)[0])
            return (tuple(updated), brownian + raw[:, 0, 0].real.sum()), None

        initial = (tuple(jnp.asarray(start) for _ in models), jnp.asarray(0.0))
        (states, brownian), _ = jax.lax.scan(block, initial, jnp.arange(2 ** LEVELS[0]))
        return jnp.stack(states)[..., 0, :], brownian * np.sqrt(LENGTH) / N

    @jax.jit
    def batch(keys):
        fields, brownian = jax.vmap(one)(keys)
        propagation = jnp.exp(C - NU * jnp.arange(N // 2 + 1) ** 2)
        target = propagation * start[0] * jnp.exp(B * brownian[:, None] - B**2 / 2)
        error = jnp.fft.irfft(fields - target[:, None, :], n=N)
        return (LENGTH / N) * jnp.sum(error**2, axis=-1)

    squared = sample_batches(batch, jax.random.key(832104), PATHS)
    rms = np.sqrt(squared.mean(axis=0))
    relative_se = squared.std(axis=0, ddof=1) / (2 * np.sqrt(PATHS) * rms**2)
    centred = -np.log(2) * (np.asarray(LEVELS) - np.mean(LEVELS))
    weights = centred / np.sum(centred**2)
    slope = float(np.log(rms) @ weights)
    rng = np.random.default_rng(832105)
    fits = np.concatenate(
        [
            0.5
            * np.log(squared[rng.integers(PATHS, size=(32, PATHS))].mean(axis=1))
            @ weights
            for _ in range(4000 // 32)
        ]
    )
    low, high = np.quantile(fits, (0.005, 0.995))
    print(
        f"RMS={rms.tolist()}, RSE={relative_se.tolist()}, slope={slope:.9g}, "
        f"99% CI=[{low:.9g}, {high:.9g}]"
    )
    if not np.isfinite([*rms, *relative_se, slope, low, high]).all():
        pytest.fail("FAIL: nonfinite order result")
    if not 0.85 <= slope <= 1.15:
        pytest.fail("FAIL: the fitted slope is outside [0.85, 1.15]")
    if not (0.85 <= low <= high <= 1.15) or relative_se.max() > 0.04:
        pytest.fail("INCONCLUSIVE: slope interval or relative SE")
