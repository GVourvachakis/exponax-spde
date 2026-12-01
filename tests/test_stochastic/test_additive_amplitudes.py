"""Recover the modewise noise factors from the public keyed samplers."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import exponax_spde as spde
from exponax_spde.noise import Band, Conservative, Matern, Modes

N = 8
LENGTH = 2 * np.pi
H = 1 / 16
SIGMA = 0.4


def waves(d):
    axes = [np.fft.fftfreq(N, 1 / N)] * (d - 1) + [np.fft.rfftfreq(N, 1 / N)]
    return np.stack(np.meshgrid(*axes, indexing="ij"))


@pytest.mark.parametrize(
    ("cls", "d", "spectrum", "options", "zero_modes"),
    [
        (spde.StochasticAllenCahn, 2, Matern(4), {"use_taming": False}, False),
        (spde.StochasticBurgers, 1, Band(1, 2), {}, True),
        (
            spde.StochasticKuramotoSivashinskyConservative,
            1,
            Modes([(0,), (2,)]),
            {},
            True,
        ),
        (
            spde.StochasticReactionDiffusion,
            2,
            Conservative(Matern(4)),
            {"reaction": jnp.sin},
            True,
        ),
        (
            spde.StochasticReactionDiffusion,
            2,
            Modes([(0, 0), (1, -2)], reflect=False),
            {"reaction": jnp.sin, "mean_noise": False},
            True,
        ),
    ],
    ids=(
        "allen-cahn",
        "burgers-band",
        "conservative-ks",
        "reaction-flux",
        "directional",
    ),
)
def test_legacy_and_taylor_additive_amplitudes(cls, d, spectrum, options, zero_modes):
    """The common white FFT factor cancels in the modewise OU variance identity."""
    k = waves(d)
    k2 = (k**2).sum(axis=0)
    if cls is spde.StochasticAllenCahn:
        linear = -0.01 * k2 + 1
    elif cls is spde.StochasticBurgers:
        linear = -0.1 * k2
    elif cls is spde.StochasticKuramotoSivashinskyConservative:
        linear = k2 - (k**4).sum(axis=0)
    else:
        linear = -0.1 * k2 - 1
    assert_amplitudes(cls, d, spectrum, options, linear, zero_modes)


def assert_amplitudes(cls, d, spectrum, options, linear, zero_modes):
    common = dict(sigma=SIGMA, noise_spectrum=spectrum, order=2, **options)
    legacy = cls(d, LENGTH, N, H, **common)
    taylor = cls(d, LENGTH, N, H, scheme="etdrk_taylor", **common)
    key = jax.random.key(4701)
    wiener_key = jax.random.split(jax.random.split(key)[1], 3)[0]
    axes = tuple(range(1, d + 1))

    def white(subkey):
        values = jax.random.normal(subkey, (1,) + (N,) * d, dtype=jnp.float64)
        return np.fft.rfftn(np.asarray(values), axes=axes)

    ou = np.abs(np.asarray(legacy.sample_increment(key)) / white(key)) ** 2
    wiener = (
        np.abs(np.asarray(taylor.sample_increment(key).delta_w) / white(wiener_key))
        ** 2
        / H
    )
    z = 2 * H * linear
    ou_variance = H * np.divide(np.expm1(z), z, out=np.ones_like(z), where=z != 0)
    expected = ou_variance * wiener
    k = waves(d)
    supported = np.asarray(spectrum(jnp.asarray((k**2).sum(axis=0))[None])) > 0
    if not legacy.mean_noise:
        supported[(0,) * supported.ndim] = False
    if cls is spde.StochasticVectorBurgers:
        supported = supported & (k != 0) & (abs(k) != N // 2).all(axis=0)
    active = expected != 0
    np.testing.assert_array_equal(active, supported)
    assert active.any()
    assert bool((~active).any()) == zero_modes
    np.testing.assert_array_equal(ou[~active], 0)
    discrepancy = np.max(np.abs(ou[active] / expected[active] - 1))
    print(f"{cls.__name__}: relative={discrepancy:.8g}; exact zeros={np.sum(~active)}")
    assert discrepancy <= 1e-13
