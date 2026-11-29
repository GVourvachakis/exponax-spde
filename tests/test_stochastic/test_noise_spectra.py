"""Checks for explicitly selected Fourier spectra."""

import inspect
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _registry import BATCH, chunks

import exponax_spde as spde
from exponax_spde.noise import Band, Matern

MODELS = (
    (spde.StochasticAllenCahn, 1),
    (spde.StochasticAdvectionDiffusion, 1),
    (spde.StochasticDiffusion, 2),
    (spde.StochasticBurgers, 1),
    (spde.StochasticKuramotoSivashinsky, 2),
    (spde.StochasticKuramotoSivashinskyConservative, 1),
)


@pytest.mark.parametrize(("cls", "d"), MODELS)
def test_matern_replays_legacy_noise_bit_for_bit(cls, d):
    n, h, alpha, extent = 8, 0.002, 1.25, 2 * np.pi
    legacy = cls(d, extent, n, h, noise_alpha=alpha)
    selected = cls(d, extent, n, h, noise_spectrum=Matern(alpha))
    u = jnp.linspace(-0.4, 0.4, n**d).reshape((1,) + (n,) * d)
    key = jax.random.key(29010 + d)
    for a, b in (
        (legacy.sample_increment(key), selected.sample_increment(key)),
        (legacy(u, key=key), selected(u, key=key)),
    ):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    param = inspect.signature(cls).parameters["noise_spectrum"]
    assert param.default is None and param.kind is inspect.Parameter.KEYWORD_ONLY
    with pytest.raises(ValueError, match="noise_alpha.*default"):
        cls(d, extent, n, h, noise_alpha=alpha, noise_spectrum=Matern(alpha))


def test_spectrum_public_api_and_exact_weights():
    assert spde.noise.__all__ == ["Matern", "Band", "Conservative", "Modes", "Spectrum"]
    assert {name for name in dir(spde.noise) if not name.startswith("_")} == {
        "Matern",
        "Band",
        "Conservative",
        "Modes",
        "Spectrum",
        "Array",
    }
    assert spde.noise.Spectrum == (
        Matern | Band | spde.noise.Conservative | spde.noise.Modes
    )
    k_squared = jnp.asarray([0.0, 1.0, 4.0, 9.0])
    np.testing.assert_array_equal(Matern(1, 2)(k_squared), 1 / (1 + 4 * k_squared))
    np.testing.assert_array_equal(Band(1, 2)(k_squared), [0, 1, 1, 0])
    assert Matern(1.5).decay_exponent == 3
    assert Band(1, 2).decay_exponent == np.inf
    with pytest.raises(ValueError, match="length_scale"):
        Matern(1, 0)
    with pytest.raises(ValueError, match="alpha"):
        Matern(-1)
    with pytest.raises(ValueError, match="Band bounds"):
        Band(2, 1)
    with pytest.raises(TypeError, match="noise_spectrum"):
        spde.StochasticDiffusion(1, 1.0, 8, 0.01, noise_spectrum=object())


def test_band_one_step_power():
    """Raw 2-D rFFT Gaussian power is N².

    Diffusion propagates each mode with L=−ν|k|². Integrating its squared
    heat propagator gives (exp(2Lh)−1)/(2L). Multiply by the shell weight,
    σ²N²/dx². M=3200 uses the worst Gaussian-square CV √2 for 2.5% RSE.
    """
    n, extent, h, nu, sigma = 8, 2 * np.pi, 0.025, 0.1, 0.5
    model = spde.StochasticDiffusion(
        2, extent, n, h, diffusivity=nu, sigma=sigma, noise_spectrum=Band(1, 2)
    )
    kx = np.fft.fftfreq(n, d=1 / n)[:, None]
    ky = np.fft.rfftfreq(n, d=1 / n)
    k_squared = kx**2 + ky**2
    active = (k_squared >= 1) & (k_squared <= 4)
    linear = -nu * k_squared[active]
    target = (
        sigma**2 * n**2 / (extent / n) ** 2 * np.expm1(2 * h * linear) / (2 * linear)
    )

    @jax.jit
    def batch(key):
        keys = jax.random.split(key, BATCH)
        return jnp.abs(jax.vmap(model.sample_increment)(keys)[:, 0]) ** 2

    powers = chunks(batch, 3200, 290201)
    np.testing.assert_array_equal(powers[:, ~active], 0)
    mean = powers[:, active].mean(axis=0)
    se = powers[:, active].std(axis=0, ddof=1) / np.sqrt(len(powers))
    z = np.max(np.abs(mean - target) / se)
    rse = np.max(se / target)
    for edge in (1, 4):
        idx = np.flatnonzero(k_squared[active] == edge)[0]
        print(
            f"Band k²={edge}: {mean[idx]:.8g} ± {se[idx]:.4g}; target={target[idx]:.8g}"
        )
    print(f"Band paths={len(powers)}, max deviation={z:.4f} SE, max RSE={rse:.5f}")
    assert z <= 5 and rse <= 0.04


@pytest.mark.parametrize("mean_noise", [False, True])
def test_band_mean_policy(mean_noise):
    key = jax.random.key(290203)
    for edge in (0, 1):
        model = spde.StochasticDiffusion(
            1,
            2 * np.pi,
            8,
            0.01,
            mean_noise=mean_noise,
            noise_spectrum=Band(edge, 2),
        )
        assert bool(model.sample_increment(key)[0, 0] != 0) == (
            mean_noise and edge == 0
        )


@pytest.mark.parametrize(
    ("cls", "options"),
    [
        (spde.StochasticAllenCahn, {}),
        (spde.StochasticAllenCahn, {"noise_type": "multiplicative"}),
        (spde.StochasticAdvectionDiffusion, {}),
        (spde.StochasticDiffusion, {}),
        (spde.StochasticKuramotoSivashinsky, {}),
    ],
)
def test_roughness_uses_selected_decay(cls, options):
    args = (2, 2 * np.pi, 8, 0.01)
    with pytest.warns(spde.NoiseRegularityWarning):
        cls(*args, noise_spectrum=Matern(0), **options)
    with warnings.catch_warnings():
        warnings.simplefilter("error", spde.NoiseRegularityWarning)
        cls(*args, noise_spectrum=Band(0, 2), **options)


def test_milstein_uses_selected_decay():
    def build(spectrum):
        return spde.StochasticAllenCahn(
            1,
            2 * np.pi,
            8,
            0.01,
            noise_spectrum=spectrum,
            noise_type="multiplicative",
            use_milstein=True,
        )

    with pytest.raises(ValueError, match="trace-class"):
        build(Matern(0.5))
    build(Matern(0.75))
    build(Band(0, 2))


def test_spectrum_jit_vmap_and_sigma_gradient():
    key = jax.random.key(290204)
    spectrum = Band(1, 2)
    initial = jnp.linspace(-0.3, 0.7, 8)[None, :]

    def loss(sigma, key):
        model = spde.StochasticDiffusion(
            1, 2 * np.pi, 8, 0.01, sigma=sigma, noise_spectrum=spectrum
        )
        return jnp.sum(model(initial, key=key) ** 2)

    grad = jax.jit(jax.vmap(jax.grad(loss), in_axes=(None, 0)))
    values = np.asarray(grad(0.35, jax.random.split(key, 3)))
    assert np.isfinite(values).all() and np.any(values != 0)


def test_coupled_extrapolation_rejects_mismatched_spectra():
    coarse = spde.StochasticDiffusion(1, 2 * np.pi, 8, 0.02, noise_spectrum=Band(1, 2))
    fine = spde.StochasticDiffusion(1, 2 * np.pi, 8, 0.01, noise_spectrum=Band(2, 3))
    with pytest.raises(ValueError, match="matching noise_spectrum"):
        spde.richardson_weak_extrapolation(
            coarse, fine, jnp.zeros((1, 8)), 1, jax.random.key(290205), coupled=True
        )
