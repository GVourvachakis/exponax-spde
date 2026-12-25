"""Structure of a pointwise drift evaluated as P f(P u) on a periodic grid.

For a pointwise f with antiderivative V and the symmetric dealiasing mask P the
map u -> P f(P u) is the gradient of the mesh energy sum_j V((P u)_j), so its
Jacobian P diag(f'(P u)) P is symmetric and its largest eigenvalue is at most
max(sup f', 0). With |k| <= K retained, a power u^p reaches the wave numbers
|k| <= p K, whose aliases stay outside the band when N > (p + 1) K.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from exponax import fft, ifft

from exponax_spde.nonlin_fun import TamedPolynomialNonlinearFun
from exponax_spde.nonlin_fun._tamed_polynomial import _NormTamedPolynomialNonlinearFun

N, COEFFICIENTS = 32, (0.0, 3.0, 0.0, -1.0)


def _field(n, modes, seed=0):
    rng = np.random.default_rng(seed)
    x = 2 * np.pi * np.arange(n) / n
    waves = [
        rng.normal() * np.cos(k * x) + rng.normal() * np.sin(k * x)
        for k in range(modes + 1)
    ]
    return np.sum(waves, axis=0)


def _drift(fraction, cls=TamedPolynomialNonlinearFun, **options):
    function = cls(
        1, N, dealiasing_fraction=fraction, coefficients=COEFFICIENTS, dt=0.1, **options
    )

    def drift(u):
        spectrum = function(fft(u[None], num_spatial_dims=1))
        return ifft(spectrum, num_spatial_dims=1, num_points=N)[0]

    return drift


def _asymmetry(drift, u):
    jacobian = np.asarray(jax.jacfwd(drift)(jnp.asarray(u)))
    scale = np.max(np.abs(jacobian))
    return jacobian, np.max(np.abs(jacobian - jacobian.T)) / scale


@pytest.mark.parametrize("fraction", [1 / 2, 2 / 3, 1.0])
@pytest.mark.parametrize("taming", [False, True])
def test_masked_pointwise_drift_is_a_one_sided_lipschitz_gradient(fraction, taming):
    """Taming f/(1 + h|f|) has the slope f'/(1 + h|f|)^2, at most sup f' = 3."""
    drift = _drift(fraction, use_taming=taming)
    for seed in range(4):
        jacobian, asymmetry = _asymmetry(drift, _field(N, 12, seed))
        eps = np.finfo(jacobian.dtype).eps
        assert asymmetry <= 64 * eps
        largest = np.linalg.eigvalsh((jacobian + jacobian.T) / 2)[-1]
        assert largest <= 3 + 64 * eps * np.max(np.abs(jacobian)) * N


def test_masking_one_side_or_taming_the_norm_loses_the_gradient():
    u = _field(N, 12)
    drift = _drift(1 / 2, use_taming=False)
    mask = np.abs(np.fft.fftfreq(N, 1 / N)) <= 7
    projection = np.fft.ifft(mask[:, None] * np.fft.fft(np.eye(N), axis=0), axis=0).real
    slope = np.diag(3 - 3 * (projection @ u) ** 2)
    jacobian, _ = _asymmetry(drift, u)
    tolerance = 256 * np.finfo(jacobian.dtype).eps * np.max(np.abs(slope))
    np.testing.assert_allclose(
        jacobian, projection @ slope @ projection, rtol=0, atol=tolerance
    )
    one_sided = slope @ projection
    assert np.max(np.abs(one_sided - one_sided.T)) > 0.1 * np.max(np.abs(one_sided))
    norm_tamed = _drift(
        1 / 2, cls=_NormTamedPolynomialNonlinearFun, cell_volume=2 * np.pi / N
    )
    assert _asymmetry(norm_tamed, u)[1] > 0.01


@pytest.mark.parametrize(("fraction", "exact"), [(1 / 2, True), (2 / 3, False)])
def test_half_rule_makes_the_cubic_equal_to_its_galerkin_projection(fraction, exact):
    """N = 32 keeps K = 7 (4K < N) for one half and K = 9 (4K > N) for two thirds."""
    cutoff = {1 / 2: 7, 2 / 3: 9}[fraction]
    fine = 256
    u = _field(fine, cutoff)
    projected = np.fft.rfft(3 * u - u**3)[: cutoff + 1] / fine
    coarse = np.fft.rfft(
        np.asarray(_drift(fraction, use_taming=False)(u[:: fine // N]))
    )
    difference = np.max(np.abs(coarse[: cutoff + 1] / N - projected))
    scale = np.max(np.abs(projected))
    eps = np.finfo(jnp.asarray(1.0).dtype).eps
    assert np.max(np.abs(coarse[cutoff + 1 :])) / N <= 64 * eps * scale
    if exact:
        assert difference <= 64 * eps * scale
    else:
        assert difference > 1e-3 * scale
