"""Run with JAX_ENABLE_X64 unset."""

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import exponax_spde as spde
from exponax_spde.stepper import StochasticAllenCahn

pytestmark = pytest.mark.skipif(
    jax.config.jax_enable_x64, reason="Float32 smoke requires JAX_ENABLE_X64 unset."
)


@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("scheme", ["additive", "eem", "milstein"])
def test_float32_step_and_rollouts(d, scheme):
    n, steps, samples = 8, 6, 7
    shape = (1,) + (n,) * d
    initial = jnp.linspace(0.1, 0.5, n**d, dtype=jnp.float32).reshape(shape)
    key = jax.random.key(4)
    stepper = StochasticAllenCahn(
        d,
        1.0,
        n,
        0.002,
        noise_alpha=1.5,
        noise_type="additive" if scheme == "additive" else "multiplicative",
        use_milstein=scheme == "milstein",
    )
    rollout = spde.stochastic_rollout(stepper, steps, stride=2)
    ensemble = spde.stochastic_ensemble_rollout(stepper, steps, samples, batch_size=3)
    spectrum = spde.stochastic_structure_factor(stepper, steps, samples, batch_size=3)
    physical = (
        jax.jit(lambda u, k: stepper(u, key=k))(initial, key),
        jax.jit(rollout)(initial, key),
        jax.jit(ensemble)(initial, key),
        jax.jit(spectrum)(initial, key),
    )
    for result in physical:
        assert result.dtype == jnp.float32
        assert np.isfinite(np.asarray(result)).all()
    spectral = jax.jit(lambda u, k: stepper.step_fourier(ex.fft(u), key=k))(
        initial, key
    )
    assert spectral.dtype == jnp.complex64
    assert np.isfinite(np.asarray(spectral)).all()
    print(
        f"{d}D {scheme}: float32 step, rollout, ensemble, spectrum; "
        "complex64 Fourier step"
    )


def test_float32_white_noise_variance():
    """At L=0, MN independent squared kicks estimate σ² h/dx to 5√(2/(MN)) SE."""
    n, samples, h, sigma = 32, 8192, 0.002, 0.3
    stepper = StochasticAllenCahn(
        1,
        1.0,
        n,
        h,
        diffusivity=0,
        lambda_=0,
        sigma=sigma,
        noise_alpha=0,
    )
    initial = jnp.zeros((1, n), dtype=jnp.float32)
    keys = jax.random.split(jax.random.key(604), samples)
    powers = jax.jit(
        lambda keys: jax.lax.map(
            lambda key: jnp.mean(stepper(initial, key=key) ** 2), keys, batch_size=128
        )
    )(keys)
    target = sigma**2 * h * n
    ratio = float(powers.mean()) / target
    z = abs(ratio - 1) / np.sqrt(2 / (samples * n))
    print(f"white noise variance/expected={ratio:.8f}, deviation={z:.4f} SE")
    assert powers.dtype == jnp.float32
    assert z <= 5


@pytest.mark.parametrize("scheme", ["lie", "strang"])
def test_float32_exact_split(scheme):
    stepper = StochasticAllenCahn(1, 1.0, 8, 0.01, scheme=scheme)
    u0 = jnp.linspace(-0.3, 0.5, 8, dtype=jnp.float32)[None, :]
    out = jax.jit(lambda u, k: stepper(u, key=k))(u0, jax.random.key(491))
    assert out.dtype == jnp.float32
    assert np.isfinite(np.asarray(out)).all()


def test_float32_band_noise():
    model = spde.StochasticDiffusion(
        1, 2 * np.pi, 8, 0.01, noise_spectrum=spde.noise.Band(1, 2)
    )
    key = jax.random.key(290206)
    initial = jnp.zeros((1, 8), dtype=jnp.float32)
    increment = jax.jit(lambda k: model.sample_increment(k))(key)
    out = jax.jit(lambda u, k: model(u, key=k))(initial, key)
    assert increment.dtype == jnp.complex64 and out.dtype == jnp.float32
    assert np.asarray(increment)[0, 0] == 0
    assert np.isfinite(np.asarray(out)).all()


@pytest.mark.parametrize(
    "cls",
    [spde.StochasticNavierStokesVorticity, spde.StochasticKolmogorovFlowVorticity],
)
def test_float32_vorticity_step(cls):
    model = cls(2, 2 * np.pi, 8, 0.001, noise_spectrum=spde.noise.Band(1, 3))
    key = jax.random.key(290329)
    state = jnp.zeros((1, 8, 8), dtype=jnp.float32)
    increment = jax.jit(lambda k: model.sample_increment(k))(key)
    out = jax.jit(lambda u, k: model(u, key=k))(state, key)
    assert out.dtype == jnp.float32 and increment.dtype == jnp.complex64
    assert np.asarray(increment)[0, 0, 0] == 0
    assert np.isfinite(np.asarray(out)).all()


def test_float32_reflected_modes():
    model = spde.StochasticDiffusion(
        1,
        2.0,
        8,
        0.01,
        noise_symmetry="odd",
        noise_spectrum=spde.noise.Modes([(1,)]),
    )
    u0 = jnp.zeros((1, 8), dtype=jnp.float32)
    step = jax.jit(lambda u, k: model(u, key=k))
    result = np.asarray(step(u0, jax.random.key(310018)))
    assert result.dtype == np.float32
    reverse = (-np.arange(8)) % 8
    np.testing.assert_allclose(result[:, reverse], -result, atol=1e-7, rtol=1e-6)
