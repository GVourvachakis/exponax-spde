"""Contracts shared by the scalar stochastic steppers."""

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _registry import (
    ALLEN_CAHN,
    BATCH,
    BURGERS,
    DIFFUSION,
    KS_CONSERVATIVE,
    KS_HEIGHT,
    POWER_CASES,
    REGISTRY,
    SPLIT_TRANSFORMS,
    chunks,
    initial,
)

# Frozen sizes from round-24 pilots and the round-25 exact-law or pilot plans.
PATHS = {
    0: 4160,
    1: 3584,
    2: 3520,
    3: 3200,
    4: 3200,
    10: 7936,
    11: 1408,
    12: 7424,
    13: 640,
    14: 448,
    15: 384,
    20: 3968,
    21: 4096,
    22: 3520,
    23: 3456,
    24: 3264,
    30: 3200,
    31: 3200,
    32: 3200,
    33: 3200,
    34: 1280,
    35: 1152,
    40: 3200,
    41: 3200,
    42: 3200,
    43: 3200,
    50: 384,
    51: 256,
    52: 3200,
    60: 3200,
    61: 3200,
    62: 3200,
    63: 3200,
    64: 3200,
    65: 3200,
    66: 3200,
    67: 3200,
    68: 3200,
    70: 448,
    71: 448,
}


@pytest.mark.parametrize(
    ("equation", "order"),
    [
        pytest.param(eq, order, id=f"{eq.name}-{order}")
        for eq in REGISTRY
        for order in eq.orders
    ],
)
def test_zero_sigma_bit_exact(equation, order):
    n, h, key = 16, 0.01, jax.random.key(11)
    options = {"order": order} if order else {}
    model = equation.stepper(n, h, sigma=0, **options)
    drift = equation.drift(n, h, order)
    u = initial(n)
    u_hat = ex.fft(u)
    pairs = (
        (model(u, key=key), drift(u)),
        (model.step_fourier(u_hat, key=key), drift.step_fourier(u_hat)),
    )
    for actual, expected in pairs:
        assert np.asarray(actual).tobytes() == np.asarray(expected).tobytes()


def convolution_factor(linear, t):
    z = 2 * t * linear
    return t * np.divide(np.expm1(z), z, out=np.ones_like(z), where=z != 0)


def one_step_power(equation):
    n, extent, h, alpha, sigma = 12, 1.3, 0.01, 0.5, 0.35
    extent = equation.extent if equation.fourth_order_scale else extent
    stepper = equation.stepper(n, h, extent=extent, sigma=sigma, noise_alpha=alpha)
    zero = ex.fft(jnp.zeros((1, n)))
    k = 2 * np.pi * np.fft.rfftfreq(n, d=extent / n)
    q = (1 + k**2) ** -alpha
    if not stepper.mean_noise:
        q[0] = 0
    if equation.fourth_order_scale:
        assert np.any(equation.linear_symbol(n, extent) > 0)
    target = (
        n
        * sigma**2
        * q
        * convolution_factor(equation.linear_symbol(n, extent), h)
        / (extent / n)
    )

    @jax.jit
    def power(key):
        keys = jax.random.split(key, BATCH)
        result = jax.vmap(lambda k: stepper.step_fourier(zero, key=k))(keys)
        return jnp.abs(result[:, 0, :]) ** 2

    return power, target


def check_powers(id_, batch, target):
    samples = chunks(batch, PATHS[id_], 245000 + id_)
    mean = samples.mean(axis=0)
    se = samples.std(axis=0, ddof=1) / np.sqrt(len(samples))
    target = np.atleast_1d(target)
    samples = samples.reshape(len(samples), -1)
    mean, se = np.atleast_1d(mean), np.atleast_1d(se)
    active = target > 0
    np.testing.assert_array_equal(samples[..., ~active], 0)
    zmax = np.max(np.abs(mean[active] - target[active]) / se[active])
    rse = np.max(se[active] / target[active])
    print(
        f"id={id_} paths={len(samples)} target={target.tolist()} mean={mean.tolist()} "
        f"SE={se.tolist()} max discrepancy={zmax:.4f} SE max RSE={rse:.5f}"
    )
    assert zmax <= 5
    assert rse <= 0.04
    return mean, se


@pytest.mark.parametrize(
    "id_", range(len(POWER_CASES)), ids=[eq.name for eq in POWER_CASES]
)
def test_zero_state_exact_convolution_power(id_):
    """Raw rFFT white noise has N power per mode, including DC and Nyquist.

    Multiply by sigma² q F_h/dx on this 1-D grid. The frozen round-24 sizes
    come from pilots. The KS sizes use the exact maximal CV of √2.
    Measured SE gives the five-SE band and the 4% resolution gate.
    """
    check_powers(id_, *one_step_power(POWER_CASES[id_]))


@pytest.mark.parametrize(
    "equation", (*REGISTRY, *SPLIT_TRANSFORMS), ids=lambda eq: eq.name
)
def test_replay_coarsening_and_transforms(equation):
    n, h = 16, 0.01
    model = equation.stepper(n, h, noise_alpha=2)
    keys = jax.random.split(jax.random.key(19), 4)
    draws = jax.vmap(model.sample_increment)(keys)
    u_hat = ex.fft(initial(n))
    replay = model.step_with_increment(u_hat, model.sample_increment(keys[0]))
    keyed = model.step_fourier(u_hat, key=keys[0])
    assert np.asarray(replay).tobytes() == np.asarray(keyed).tobytes()
    prop = np.exp(h * equation.linear_symbol(n, equation.extent))[None, :]
    expected = sum(prop ** (3 - i) * draw for i, draw in enumerate(np.asarray(draws)))
    np.testing.assert_allclose(
        model.coarsen_increments(draws), expected, rtol=1e-12, atol=1e-12
    )
    mapped = jax.jit(jax.vmap(lambda k: model(initial(n), key=k)))(keys)
    eager = np.stack([model(initial(n), key=k) for k in keys])
    np.testing.assert_allclose(mapped, eager, rtol=1e-12, atol=1e-12)

    def loss(u, sigma):
        traced = equation.stepper(n, h, noise_alpha=2, sigma=sigma)
        return jnp.sum(traced(u, key=keys[0]) ** 2)

    grads = jax.jit(jax.grad(loss, argnums=(0, 1)))(initial(n), jnp.asarray(0.25))
    assert all(
        np.isfinite(np.asarray(g)).all() and np.any(np.asarray(g) != 0) for g in grads
    )


@pytest.mark.skipif(
    jax.config.jax_enable_x64, reason="Float32 requires JAX_ENABLE_X64 unset."
)
@pytest.mark.parametrize(
    "equation", (*REGISTRY, *SPLIT_TRANSFORMS), ids=lambda eq: eq.name
)
def test_float32_contract(equation):
    model = equation.stepper(12, 0.01, noise_alpha=2)
    u = initial(12).astype(jnp.float32)
    key = jax.random.key(20)
    increment = jax.jit(lambda k: model.sample_increment(k))(key)
    result = jax.jit(lambda u, key: model(u, key=key))(u, key)
    assert increment.dtype == jnp.complex64 and result.dtype == jnp.float32
    assert (
        np.isfinite(np.asarray(increment)).all()
        and np.isfinite(np.asarray(result)).all()
    )


ORDER_CASES = (
    (ALLEN_CAHN, "additive", (0.80, 1.20)),
    (ALLEN_CAHN, "EM", (0.35, 0.65)),
    (ALLEN_CAHN, "Milstein", (0.75, 1.25)),
    (BURGERS, "additive", (0.80, 1.20)),
    (KS_HEIGHT, "additive", (0.80, 1.20)),
    (KS_CONSERVATIVE, "additive", (0.80, 1.20)),
)
FACTORS = (16, 8, 4, 2, 1)


def strong_errors(equation, scheme, *, n=16, finest=256, end=0.25, sigma=0.45, alpha=2):
    dt = end / finest
    options = dict(sigma=sigma, noise_alpha=alpha)
    additive = scheme == "additive"
    if not additive:
        options.update(noise_type="multiplicative", use_milstein=scheme == "Milstein")
    models = tuple(equation.stepper(n, dt * factor, **options) for factor in FACTORS)
    fine = models[-1]
    draws = jax.vmap(fine.sample_increment)
    steps = tuple(jax.vmap(model.step_with_increment) for model in models)
    u0 = jnp.broadcast_to(ex.fft(initial(n)), (BATCH, 1, n // 2 + 1))
    zero = jnp.zeros_like(u0)
    prop = jnp.asarray(np.exp(dt * equation.linear_symbol(n, equation.extent))[None, :])

    @jax.jit
    def batch(key):
        def advance(carry, _):
            i, key, states, partial = carry
            i += 1
            key, subkey = jax.random.split(key)
            increment = draws(jax.random.split(subkey, BATCH))
            next_states, next_partial = [], []
            for factor, step, state, acc in zip(
                FACTORS, steps, states, partial, strict=True
            ):
                # Coarsen by the exact linear propagation or the plain Wiener sum.
                acc = prop * acc + increment if additive else acc + increment
                new_state, remainder = jax.lax.cond(
                    i % factor == 0,
                    lambda pair, step=step: (step(*pair), zero),
                    lambda pair: pair,
                    (state, acc),
                )
                next_states.append(new_state)
                next_partial.append(remainder)
            return (i, key, tuple(next_states), tuple(next_partial)), None

        start = 0, key, (u0,) * len(FACTORS), (zero,) * len(FACTORS)
        (_, _, states, _), _ = jax.lax.scan(advance, start, None, length=finest)
        return jnp.stack(
            [
                jnp.mean(jnp.fft.irfft(a - b, n=n) ** 2, axis=(1, 2))
                for a, b in zip(states[:-1], states[1:], strict=True)
            ],
            axis=1,
        )

    return batch


@pytest.mark.slow
@pytest.mark.parametrize(
    "index",
    range(len(ORDER_CASES)),
    ids=[f"{eq.name}-{scheme}" for eq, scheme, _ in ORDER_CASES],
)
def test_coupled_strong_orders(index):
    """Coupled adjacent differences are O(h), O(sqrt(h)), O(h) at fixed N.

    The delta method gives RSE(RMS) ≃ CV(square)/(2√M). Paired bootstrap
    resamples whole paths at once to preserve correlations across levels.
    """
    check_coupled_order(*ORDER_CASES[index], 10 + index)


def check_coupled_order(equation, scheme, band, id_, **options):
    paths = PATHS[id_]
    squares = chunks(strong_errors(equation, scheme, **options), paths, 245000 + id_)
    mean = squares.mean(axis=0)
    rms_se = squares.std(axis=0, ddof=1) / (2 * np.sqrt(mean * paths))
    rse = np.max(rms_se / np.sqrt(mean))
    log_h = np.log(np.asarray(FACTORS[:-1]))
    weights = (log_h - log_h.mean()) / np.sum((log_h - log_h.mean()) ** 2)
    slope = float(0.5 * np.log(mean) @ weights)

    rng = np.random.default_rng(246000 + id_)
    slopes = []
    for _ in range(10):
        resampled = squares[rng.integers(0, paths, size=(100, paths))]
        slopes.extend(0.5 * np.log(resampled.mean(axis=1)) @ weights)
    lower, upper = np.quantile(slopes, (0.025, 0.975))
    print(
        f"{equation.name} {scheme}: RMS={np.sqrt(mean).tolist()} SE={rms_se.tolist()} "
        f"order={slope:.4f} paired 95%=[{lower:.4f}, {upper:.4f}] "
        f"max RSE={rse:.5f} band={band}"
    )
    assert rse <= 0.04
    assert band[0] <= lower <= upper <= band[1]


@pytest.mark.slow
def test_diffusion_coupled_exact_in_time():
    """For linear drift, grouped stochastic convolutions differ only at round-off."""
    errors = np.asarray(strong_errors(DIFFUSION, "additive")(jax.random.key(246014)))
    maximum_rms = np.sqrt(np.max(errors))
    print(f"Diffusion coupled: max pathwise RMS={maximum_rms:.4g}")
    assert maximum_rms <= 1e-12 * np.max(np.abs(np.asarray(initial(16))))
