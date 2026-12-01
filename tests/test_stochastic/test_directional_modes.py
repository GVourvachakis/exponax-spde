"""Laws for directional real Fourier forcing and vorticity injection."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _registry import BATCH, chunks
from test_stochastic_vorticity import _grid, _injection_rate

from exponax_spde import StochasticDiffusion, StochasticNavierStokesVorticity, bounded
from exponax_spde.noise import Modes

MODES = ((6, 0), (7, 0), (5, 5), (8, 8))
L = 2 * np.pi


@pytest.mark.parametrize("n", [8, 9])
def test_directional_modes_signed_antipodes_and_nyquist(n):
    k2, _ = _grid(n)
    spectrum = Modes([(1, -2), (-2, 0), (3, 4)], [2, 3, 5], reflect=False)
    actual = np.asarray(spectrum(k2[None]))[0]
    target = np.zeros_like(k2)
    target[-1, 2] = 2
    target[(2, -2), 0] = 3
    target[3, 4] = 5
    if n == 8:
        target[-3, 4] = 5
    np.testing.assert_array_equal(actual, target)


def test_directional_modes_reject_aliases_bounds_and_other_domains():
    with pytest.raises(ValueError, match="antipode only once"):
        Modes([(1, -2), (-1, 2)], reflect=False)
    k2, _ = _grid(8)
    with pytest.raises(ValueError, match="alias to the same mode"):
        Modes([(1, -4), (1, 4)], reflect=False)(k2[None])
    with pytest.raises(ValueError, match="out of bounds"):
        Modes([(-5, 1)], reflect=False)(k2[None])
    spectrum = Modes([(1, -2)], reflect=False)
    with pytest.raises(ValueError, match="periodic"):
        bounded.StochasticDiffusion(2, L, 8, 0.1, noise_spectrum=spectrum)
    with pytest.raises(ValueError, match="reflection"):
        StochasticDiffusion(
            2, L, 8, 0.1, noise_spectrum=spectrum, noise_symmetry="even"
        )


def test_directional_vorticity_kick_covariance_and_injection():
    """Each real sine and cosine has squared L² norm L²/2.

    Spectrum weight q=L²/2 and sigma=eps normalise their independent
    coefficient powers to eps² int_0^h exp(2 L_k t) dt. Parseval gives
    cos amplitude 2 Re(omega_hat)/N² and sin amplitude -2 Im/N² on
    non-self-conjugate pairs. The energy and enstrophy rates have another
    factor 1/2 from the quadratic invariant and 1/2 from each spatial
    basis square, with two real basis functions for each directional mode.
    Real Gaussian squares have CV sqrt(2), so use 3,200 paths.
    """
    n, h, nu, drag, eps = 32, 1e-4, 1e-3, -0.1, 1.0
    spectrum = Modes(MODES, weights=(L**2 / 2,) * len(MODES), reflect=False)
    model = StochasticNavierStokesVorticity(
        2,
        L,
        n,
        h,
        diffusivity=nu,
        drag=drag,
        sigma=eps,
        dealiasing_fraction=2 / 3,
        noise_spectrum=spectrum,
    )
    x, y = zip(*MODES, strict=True)
    mask = np.zeros((n, n // 2 + 1), dtype=bool)
    mask[x, y] = True
    mask[(-6, -7), 0] = True

    @jax.jit
    def batch(key):
        raw = jax.vmap(model.sample_increment)(jax.random.split(key, BATCH))[:, 0]
        coeff = 2 * raw[:, x, y] / n**2
        amplitudes = jnp.concatenate((coeff.real, -coeff.imag), axis=1)
        return jnp.column_stack((amplitudes, abs(raw * ~mask).max(axis=(-2, -1))))

    observations = chunks(batch, 3200, 4504)
    values, outside = observations[:, :-1], observations[:, -1]
    np.testing.assert_array_equal(outside, 0)
    k_squared = np.sum(np.asarray(MODES) ** 2, axis=1)
    linear = drag - nu * k_squared
    expected = eps**2 * np.expm1(2 * h * linear) / (2 * linear)
    target = np.diag(np.tile(expected, 2))
    products = values[:, :, None] * values[:, None, :]
    measured = products.mean(axis=0)
    se = products.std(axis=0, ddof=1) / np.sqrt(len(values))
    z = abs(measured - target) / se
    rse = np.diag(se) / np.diag(measured)
    offdiag = ~np.eye(len(target), dtype=bool)
    print(
        f"directional variances {np.diag(measured).tolist()}; "
        f"targets {np.diag(target).tolist()}; "
        f"max RSE {rse.max():.6g}; max diagonal SE distance {np.diag(z).max():.6g}; "
        f"max off-diagonal SE distance {z[offdiag].max():.6g}; "
        f"outside support {outside.max():.6g}"
    )
    assert np.max(z) <= 5
    assert np.max(rse) <= 0.04

    k2, w = _grid(n)
    rate = eps**2 * n**4 / L**2 * np.asarray(spectrum(k2[None]))[0]
    k_inverse = np.divide(1, k2, out=np.zeros_like(k2), where=k2 > 0)
    norms = np.stack((np.broadcast_to(w, k2.shape), w * k_inverse)) / (2 * n**4)
    expected_rates = 0.5 * eps**2 * np.array([len(MODES), np.sum(1 / k_squared)])
    rates = _injection_rate(rate, norms)
    print(f"enstrophy injection {rates[0]:.10g}; energy injection {rates[1]:.10g}")
    np.testing.assert_allclose(rates, expected_rates, rtol=1e-15, atol=0)
