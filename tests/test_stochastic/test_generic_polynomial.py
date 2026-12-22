"""Verification of generic polynomial wrapping and its exact linear limit."""

from functools import partial
from math import ceil

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from exponax.stepper.generic import GeneralLinearStepper, GeneralPolynomialStepper
from test_generic_linear import (
    SIGMA,
    H,
    L,
    check_modal_laws,
    check_symbol,
    compare,
    independent_symbol,
)

from exponax_spde import StochasticDiffusion
from exponax_spde.experimental import wrap_additive
from exponax_spde.noise import Matern, Modes

NU = 0.15
ZERO_POLYNOMIAL = (0.0, 0.0, 0.0)
linear_limit = partial(
    GeneralPolynomialStepper, polynomial_coefficients=ZERO_POLYNOMIAL, order=2
)


def model(d, n, h):
    return GeneralPolynomialStepper(
        d,
        L,
        n,
        h,
        linear_coefficients=(1 / d, 0, NU),
        polynomial_coefficients=(0.0, 0.0, -1.0),
        dealiasing_fraction=2 / 3,
        order=2,
    )


def initial(d, n):
    line = 0.3 + 0.1 * np.cos(2 * np.pi * np.arange(n) / n)
    line = line.reshape((1, n) + (1,) * (d - 1))
    return jnp.asarray(np.broadcast_to(line, (1,) + (n,) * d))


@pytest.mark.parametrize("d", [1, 2, 3])
@pytest.mark.parametrize("n", [6, 7])
def test_polynomial_linear_symbol(d, n):
    coefficients = (-0.2, 0.3 if n % 2 else 0.0, 0.1)
    check_symbol(
        linear_limit(d, L, n, H, linear_coefficients=coefficients),
        coefficients,
        wrap_additive,
    )


@pytest.mark.parametrize("case", range(3), ids=["damped", "zero", "rotating"])
def test_polynomial_linear_law(case):
    """Zero polynomial leaves the scalar OU law in real orthonormal coordinates.

    The per-component variance is sigma² q times the OU time integral.
    Raw rFFT power is M/dx^d times that expression, where M=N^d.
    """
    check_modal_laws(case, linear_limit, 651100, wrap_additive)


@pytest.mark.parametrize("d", [1, 2])
def test_polynomial_zero_intensity_uses_stock_path(d):
    n = 16
    upstream = model(d, n, 1 / 16)
    wrapped = wrap_additive(upstream, sigma=0.0, mean_noise=False)
    key = jax.random.fold_in(jax.random.key(651101), d)
    u = initial(d, n)
    axes = tuple(range(-d, 0))
    state = (
        jnp.fft.rfftn(u, axes=axes)
        .at[(0,) + (0,) * (d - 1) + (2,)]
        .set(complex(-0.0, -0.0))
    )

    @jax.jit
    def both(field, spectral):
        return (
            wrapped.step(field, key=key),
            upstream.step(field),
            wrapped.step_fourier(spectral, key=key),
            upstream.step_fourier(spectral),
        )

    a, b, c, e = map(np.asarray, both(u, state))
    assert a.tobytes() == b.tobytes()
    assert c.tobytes() == e.tobytes()


@pytest.mark.parametrize("n", [15, 16])
def test_generic_1d_directional_amplitude_against_diffusion(n):
    """In 1-D, (-k) and k index one rFFT bin with the same power q.

    Real grid white noise has raw Fourier variance N. The OU kick
    amplitude multiplying the raw draw is sigma sqrt(q h phi1(2hA)/dx).
    """
    spectrum = Modes([(-2,), (5,)], (0.8, 1.3), reflect=False)
    diffusion = StochasticDiffusion(
        1,
        L,
        n,
        H,
        diffusivity=NU,
        sigma=SIGMA,
        mean_noise=False,
        noise_spectrum=spectrum,
    )
    a = (0, 0, NU)
    stocks = (
        GeneralLinearStepper(1, L, n, H, linear_coefficients=a),
        GeneralPolynomialStepper(1, L, n, H, linear_coefficients=a),
    )
    key = jax.random.fold_in(jax.random.key(651102), n)
    white = np.fft.rfft(np.asarray(jax.random.normal(key, (1, n))))[0]
    k = np.array([2, 5])
    decay = -2 * NU * k**2
    exact = SIGMA * np.sqrt(
        np.array([0.8, 1.3]) * np.expm1(H * decay) / decay / (L / n)
    )
    kick = np.asarray(jax.jit(lambda k: diffusion.sample_increment(k))(key))[0]
    assert np.array_equal(np.flatnonzero(kick), k)
    target = kick[k] / white[k]
    error = compare(target, exact)
    for stock in stocks:
        wrapped = wrap_additive(
            stock, sigma=SIGMA, mean_noise=False, noise_spectrum=spectrum
        )
        draw = jax.jit(lambda k, solver=wrapped: solver.sample_increment(k))
        actual = np.asarray(draw(key))[0]
        assert np.array_equal(np.flatnonzero(actual), k)
        error = max(error, compare(actual[k] / white[k], target))
    print(f"directional amplitude N={n}: max relative error={error:.9g}")


@pytest.mark.parametrize("d", [1, 2])
def test_polynomial_supplied_increment_numpy_oracle(d):
    """Independent projected ETDRK2 (Cox–Matthews Eq. 22), plus a raw kick."""
    n, h = 16, 1 / 16
    axes = tuple(range(-d, 0))
    coefficients = (1 / d, 0, NU)
    stock = model(d, n, h)
    wrapped = wrap_additive(stock, sigma=SIGMA, mean_noise=False)
    u = np.asarray(initial(d, n))
    state = np.fft.rfftn(u, axes=axes)
    key = jax.random.fold_in(jax.random.key(651103), d)
    kick = np.fft.rfftn(0.025 * np.asarray(jax.random.normal(key, u.shape)), axes=axes)
    z = h * independent_symbol(d, n, coefficients).real
    safe = np.where(z == 0, 1.0, z)
    b1 = h * np.where(z == 0, 1.0, np.expm1(z) / safe)
    b2 = h * np.where(z == 0, 0.5, (np.expm1(z) - z) / safe**2)
    wave = [np.fft.fftfreq(n, 1 / n)] * (d - 1) + [np.fft.rfftfreq(n, 1 / n)]
    cutoff = (2 / 3) * (n // 2) - 1
    mask = np.logical_and.reduce(
        [np.abs(k) <= cutoff for k in np.meshgrid(*wave, indexing="ij")]
    )

    def drift(spectral):
        physical = np.fft.irfftn(spectral * mask, s=(n,) * d, axes=axes)
        return np.fft.rfftn(-(physical**2), axes=axes) * mask

    f0 = drift(state)
    stage = np.exp(z) * state + b1 * f0
    expected = stage + b2 * (drift(stage) - f0) + kick
    actual, deterministic_plus_kick = jax.jit(
        lambda s, w: (wrapped.step_with_increment(s, w), stock.step_fourier(s) + w)
    )(jnp.asarray(state), jnp.asarray(kick))
    error = compare(actual, expected)
    upstream_error = compare(deterministic_plus_kick, expected)
    print(
        f"supplied oracle d={d}: relative={error:.9g}, "
        f"stock plus kick={upstream_error:.9g}"
    )


def test_polynomial_deterministic_logistic_order():
    """ETDRK2 integrates u'=u-u², with exact u(1)=u₀e/(1+u₀(e−1))."""
    key = jax.random.key(651101)
    counts = np.array([16, 32, 64, 128, 256])
    u0 = jnp.full((1, 16), 0.3)
    exact = 0.3 * np.e / (1 + 0.3 * np.expm1(1.0))

    def run(count):
        wrapped = wrap_additive(model(1, 16, 1 / count), sigma=0.0, mean_noise=False)
        end = jax.jit(
            lambda u: jax.lax.fori_loop(
                0, count, lambda i, v: wrapped.step(v, key=key), u
            )
        )(u0)
        return np.sqrt(np.mean((np.asarray(end) - exact) ** 2)) / abs(exact)

    errors = [run(int(count)) for count in counts]
    slope = np.polyfit(-np.log(counts), np.log(errors), 1)[0]
    print("logistic relative errors:", np.array2string(np.asarray(errors), precision=8))
    print(f"logistic order={slope:.9g}")
    assert 1.8 <= slope <= 2.2


@pytest.mark.slow
def test_polynomial_coupled_strong_diagnostic():
    """Observe strong error from the full step, not just its exact linear kick."""
    batch, n, counts = 64, 24, (8, 16, 32, 64)
    finest = 256
    spectrum = Matern(3.0)

    def method(steps):
        return wrap_additive(
            model(1, n, 1 / steps), sigma=0.2, mean_noise=False, noise_spectrum=spectrum
        )

    fine = method(finest)
    levels = tuple(method(count) for count in counts)
    u = jnp.fft.rfft(initial(1, n), axis=-1)

    def terminal(solver, kicks):
        def advance(field, kick):
            return solver.step_with_increment(field, kick), None

        return jax.lax.scan(advance, u, kicks)[0]

    def path(key):
        kicks = jax.vmap(fine.sample_increment)(jax.random.split(key, finest))
        target = terminal(fine, kicks)
        squares = []
        for count, solver in zip(counts, levels, strict=True):
            coarse = jax.vmap(fine.coarsen_increments)(
                kicks.reshape(count, -1, *u.shape)
            )
            error = jnp.fft.irfft(terminal(solver, coarse) - target, n, axis=-1)
            squares.append(jnp.mean(error**2))
        return jnp.stack(squares)

    simulate = jax.jit(jax.vmap(path))

    def draws(namespace, size):
        keys = jax.random.split(jax.random.key(namespace), size)
        return np.concatenate(
            [np.asarray(simulate(keys[i : i + batch])) for i in range(0, size, batch)]
        )

    pilot = draws(651110, 1024)
    boot = np.random.default_rng(651111)
    pilot_cvs = []
    for _ in range(20):
        sample = pilot[boot.integers(len(pilot), size=(100, len(pilot)))]
        pilot_cvs.append(sample.std(axis=1, ddof=1) / sample.mean(axis=1))
    upper = np.quantile(np.concatenate(pilot_cvs), 0.95, axis=0)
    paths = max(1024, batch * ceil((upper.max() / (2 * 0.025)) ** 2 / batch))
    production = draws(651112, paths)
    mean = production.mean(axis=0)
    rms = np.sqrt(mean)
    rse = production.std(axis=0, ddof=1) / (2 * np.sqrt(paths) * mean)
    x = -np.log(counts)
    weights = (x - x.mean()) / np.sum((x - x.mean()) ** 2)
    fit = float(weights @ np.log(rms))
    boot = np.random.default_rng(651113)
    estimates = []
    for _ in range(20):
        sample = production[boot.integers(paths, size=(100, paths))]
        estimates.extend(np.log(sample.mean(axis=1)) @ weights / 2)
    lo, hi = np.quantile(estimates, [0.025, 0.975])
    fmt = partial(np.array2string, precision=7)
    print(f"strong DIAGNOSTIC, pilot CV upper={fmt(upper)}, paths={paths}")
    print(
        f"RMS={fmt(rms)}, RSE={fmt(rse)}, slope={fit:.8g} 95% CI [{lo:.8g}, {hi:.8g}]"
    )
    assert np.isfinite(production).all() and (rms > 0).all()
