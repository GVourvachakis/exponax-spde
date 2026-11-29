"""Potential vector Burgers, tested with independent Fourier and heat oracles."""

from itertools import combinations

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _registry import BATCH, chunks
from test_bounded_convergence import order_fit

import exponax_spde as spde

EXTENT = 2 * np.pi


def wave_vectors(d, n):
    axes = [np.fft.fftfreq(n, 1 / n)] * (d - 1) + [np.fft.rfftfreq(n, 1 / n)]
    return np.stack(np.meshgrid(*axes, indexing="ij"))


def potential_initial(d, n):
    x = np.arange(n) * EXTENT / n
    theta = sum(np.meshgrid(*([x] * d), indexing="ij", sparse=True))
    return jnp.asarray(np.stack([0.24 * np.cos(theta + i) for i in range(d)]))


def curl_error(value, k):
    return max(
        np.max(np.abs(k[i] * value[j] - k[j] * value[i]))
        for i, j in combinations(range(len(k)), 2)
    )


@pytest.mark.parametrize(("d", "n"), [(2, 7), (2, 8), (3, 7), (3, 8)])
def test_vector_increment_is_one_scalar_gradient(d, n):
    """Compare the same scalar white draw with a NumPy rFFT and OU weights."""
    h, nu, sigma = 0.03, 0.17, 0.27
    model = spde.StochasticVectorBurgers(
        d,
        EXTENT,
        n,
        h,
        diffusivity=nu,
        sigma=sigma,
        noise_spectrum=spde.noise.Band(0, 20),
    )
    key = jax.random.key(330501)
    actual = np.asarray(jax.jit(lambda key: model.sample_increment(key))(key))
    k = wave_vectors(d, n)
    k_squared = np.sum(k**2, axis=0)
    z = -2 * h * nu * k_squared
    variance = h * np.divide(np.expm1(z), z, out=np.ones_like(z), where=z != 0)
    white = np.asarray(jax.random.normal(key, (n,) * d, dtype=jnp.float64))
    active = np.ones_like(k_squared, dtype=bool)
    if n % 2 == 0:
        active = np.all(abs(k) < n / 2, axis=0)
    expected = 1j * k * active * sigma * np.sqrt(variance / (EXTENT / n) ** d)
    expected *= np.fft.rfftn(white)
    np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=2e-13)
    assert not np.any(actual[:, ~active])
    assert not np.any(actual[(slice(None),) + (0,) * d])
    error = curl_error(actual, k)
    print(f"increment curl d={d} N={n}: {error:.7g}")
    assert error <= 5e-15 * np.max(abs(actual)) * max(1, np.max(abs(k)))


@pytest.mark.parametrize("d", [2, 3])
def test_vector_drift_preserves_curl_free_subspace(d):
    """For alias-free products the masked (u·∇)u equals the masked ∇|u|²/2."""
    n, h = 12, 0.002
    model = spde.StochasticVectorBurgers(
        d, EXTENT, n, h, sigma=0, order=2, dealiasing_fraction=2 / 3
    )
    k = wave_vectors(d, n)
    x = np.arange(n) * EXTENT / n
    grid = np.meshgrid(*([x] * d), indexing="ij", sparse=True)
    theta = sum(grid)
    fields = [0.21 * np.cos(theta) + 0.16 * (i + 1) * np.cos(grid[i]) for i in range(d)]
    initial = ex.fft(jnp.asarray(np.stack(fields)))
    zero = jnp.zeros_like(initial)

    @jax.jit
    def advance(value):
        return jax.lax.fori_loop(
            0, 200, lambda _, u: model.step_with_increment(u, zero), value
        )

    end = np.asarray(advance(initial))
    rel = curl_error(end, k) / np.max(abs(end))
    print(f"deterministic curl after 200 steps d={d}: {rel:.8g} relative")
    assert rel <= 1e-13


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_vector_burgers_upstream_parity(d, order):
    n, h = 8, 0.003
    model = spde.StochasticVectorBurgers(d, EXTENT, n, h, sigma=0, order=order)
    ref = ex.stepper.Burgers(d, EXTENT, n, h, order=order, conservative=False)
    field = potential_initial(d, n)
    mode = ex.fft(field)
    actual = jax.jit(lambda x: model.step_fourier(x, key=jax.random.key(330502)))(mode)
    expected = jax.jit(lambda x: ref.step_fourier(x))(mode)
    np.testing.assert_array_equal(actual, expected)
    print(f"upstream parity d={d} order={order}: exact")


def test_exponax_cole_hopf():
    """For u_t + b u u_x = ν u_xx, u = -(2ν/b) (log θ)_x with θ solving heat."""
    n, h, steps, nu, b = 64, 0.0025, 200, 0.17, 1.7
    x = np.arange(n) * EXTENT / n

    def exact(t):
        a, c = 0.25 * np.exp(-nu * t), 0.15 * np.exp(-4 * nu * t)
        theta = 1 + a * np.cos(x) + c * np.sin(2 * x)
        theta_x = -a * np.sin(x) + 2 * c * np.cos(2 * x)
        return (-2 * nu / b * theta_x / theta)[None]

    model = ex.stepper.Burgers(
        1, EXTENT, n, h, diffusivity=nu, convection_scale=b, order=4
    )
    run = jax.jit(lambda u: jax.lax.fori_loop(0, steps, lambda _, v: model(v), u))
    actual = np.asarray(run(jnp.asarray(exact(0))))
    target = exact(steps * h)
    error = np.max(abs(actual - target))
    print(f"Cole–Hopf b={b} nu={nu} T={steps * h}: max_abs={error:.8g}")
    np.testing.assert_allclose(actual, target, atol=1e-10, rtol=0)


@pytest.mark.parametrize("d", [2, 3])
def test_vector_burgers_channel_covariance(d):
    """Each selected interior mode is one circular normal times i k.

    E[Y Y*] = N^d σ² q h φ₁(−2ν|k|²h) k kᵀ / dx^d. For every
    nonzero matrix entry, normalising by its signed mean gives the
    same exponential sample with exact CV=1. Use 1,600 draws for
    2.5% planning RSE and a five-SE agreement band.
    """
    n, h, nu, sigma, paths = 8, 0.03, 0.17, 0.27, 1600
    k = np.array([1, 2] if d == 2 else [1, -1, 2])
    index = tuple(k % n)
    model = spde.StochasticVectorBurgers(
        d,
        EXTENT,
        n,
        h,
        diffusivity=nu,
        convection_scale=0,
        sigma=sigma,
        noise_spectrum=spde.noise.Modes([tuple(k)]),
    )
    zero = ex.fft(jnp.zeros((d,) + (n,) * d))

    @jax.jit
    def run(key):
        def coeff(subkey):
            return model.step_fourier(zero, key=subkey)[(slice(None),) + index]

        y = jax.vmap(coeff)(jax.random.split(key, BATCH))
        return (y[:, :, None] * y[:, None, :].conj()).real

    samples = chunks(run, paths, 330503 + d)
    mean, se = samples.mean(0), samples.std(0, ddof=1) / np.sqrt(paths)
    z = -2 * nu * h * (k @ k)
    target = n**d * sigma**2 * h * np.expm1(z) / z * np.outer(k, k) / (EXTENT / n) ** d
    rse = np.max(se / abs(mean))
    print(f"covariance d={d}: mean={mean.tolist()} SE={se.tolist()}")
    print(f"covariance d={d}: target={target.tolist()} max_RSE={rse:.6g}")
    assert np.max(abs(mean - target) / se) <= 5
    assert rse <= 0.04


def test_vector_burgers_screen_and_grad():
    for d in (2, 3):
        alpha = (d + 10) / 2
        with pytest.warns(spde.NoiseRegularityWarning, match="decay exponent"):
            spde.StochasticVectorBurgers(d, EXTENT, 7, 0.01, noise_alpha=alpha)
        with pytest.raises(ValueError, match="noise_symmetry"):
            spde.StochasticVectorBurgers(d, EXTENT, 7, 0.01, noise_symmetry="even")

    key = jax.random.key(330507)

    def amplitude(sigma):
        model = spde.StochasticVectorBurgers(
            2, EXTENT, 7, 0.01, sigma=sigma, noise_spectrum=spde.noise.Modes([(1, 2)])
        )
        return model.sample_increment(key)[0, 1, 2].real

    np.testing.assert_allclose(jax.jit(jax.grad(amplitude))(0.2), amplitude(0.2) / 0.2)


FACTORS = (8, 4, 2, 1)
STRONG_PATHS = {2: 192, 3: 64}


def vector_trial(d):
    n, dt, steps = 12, 0.25 / 64, 64
    spectrum = spde.noise.Modes([(1,) * d, (2,) + (1,) * (d - 1)], weights=[1, 0.5])
    models = tuple(
        spde.StochasticVectorBurgers(
            d, EXTENT, n, dt * f, diffusivity=0.17, sigma=0.18, noise_spectrum=spectrum
        )
        for f in FACTORS
    )
    fine = models[-1]
    x = np.arange(n) * EXTENT / n
    theta = sum(np.meshgrid(*([x] * d), indexing="ij", sparse=True))
    start = ex.fft(jnp.asarray(np.stack([0.24 * np.cos(theta)] * d)))
    zero = jnp.zeros_like(start)
    weights = jnp.exp(-0.17 * dt * np.sum(wave_vectors(d, n) ** 2, axis=0))
    rfft_weights = jnp.r_[1.0, jnp.full(n // 2 - 1, 2.0), 1.0]

    def path(key):
        def advance(carry, i):
            rng, states, partial = carry
            rng, subkey = jax.random.split(rng)
            draw = fine.sample_increment(subkey)
            pairs = []
            for factor, model, state, acc in zip(
                FACTORS, models, states, partial, strict=True
            ):
                kick = weights * acc + draw

                def step(values, model=model):
                    u, kick = values
                    return model.step_with_increment(u, kick), zero

                pairs.append(
                    jax.lax.cond(
                        (i + 1) % factor == 0,
                        step,
                        lambda values: values,
                        (state, kick),
                    )
                )
            return (rng, *map(tuple, zip(*pairs, strict=True))), None

        (_, terminal, _), _ = jax.lax.scan(
            advance, (key, (start,) * 4, (zero,) * 4), jnp.arange(steps)
        )
        diff = jnp.diff(jnp.stack(terminal), axis=0)
        return jnp.sum(rfft_weights * abs(diff) ** 2, axis=tuple(range(1, d + 2))) / (
            d * n ** (2 * d)
        )

    return jax.jit(lambda key: jax.vmap(path)(jax.random.split(key, BATCH)))


@pytest.mark.slow
@pytest.mark.parametrize("d", [2, 3])
def test_vector_burgers_coupled_strong_order(d):
    """Shared OU kicks and Fourier Parseval RMS; pair paths in the slope bootstrap."""
    samples = chunks(vector_trial(d), STRONG_PATHS[d], 330640 + d)
    order, lo, hi, mean, se, rse = order_fit(samples, rms=True, seed=330650 + d)
    print(f"vector d={d}: M={len(samples)} slope={order:.6g} CI=({lo:.6g},{hi:.6g})")
    print(f"vector d={d}: rms={np.sqrt(mean)} se={se / (2 * np.sqrt(mean))} rse={rse}")
    assert 0.8 <= lo <= hi <= 1.2
    assert np.max(rse) <= 0.04
