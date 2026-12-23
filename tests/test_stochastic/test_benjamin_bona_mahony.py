"""Registered B1–B3 BBM gates without any keyed draws."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _dispersive_gates import (
    covariance_discrepancy,
    energy_balance,
    physical_path,
    relative_error,
)
from scipy.special import ellipj, ellipk

from exponax_spde import StochasticBenjaminBonaMahony
from exponax_spde.noise import Modes

LENGTH = 2 * np.pi


def _build(h, length=LENGTH, points=33, **kwargs):
    return StochasticBenjaminBonaMahony(
        1,
        length,
        points,
        h,
        **(
            {
                "sigma": 0.0,
                "velocity": 1.0,
                "convection_scale": 1.0,
                "regularization": 1.0,
            }
            | kwargs
        ),
    )


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_b1_cnoidal_wave_and_temporal_order(order):
    """The integrated moving-wave residual has zero nonconstant coefficients."""
    m, kappa, c = 0.9, 0.35, 1.6
    length = 2 * ellipk(m) / kappa
    points = 129
    time = length / c
    x = length * np.arange(points) / points
    amplitude = 12 * m * kappa**2 * c
    offset = c - 1 - 4 * c * kappa**2 * (2 * m - 1)

    def profile(x):
        return offset + amplitude * ellipj(kappa * x, m)[1] ** 2

    initial, target = profile(x), profile(x - c * time)
    sn, cn, dn, _ = ellipj(kappa * x, m)
    cn_first = -sn * dn
    cn_second = (2 * m - 1) * cn - 2 * m * cn**3
    second_derivative = 2 * kappa**2 * amplitude * (cn_first**2 + cn * cn_second)
    terms = np.stack((c * second_derivative, (1 - c) * initial, initial**2 / 2))
    residual = terms.sum(axis=0)
    residual -= residual.mean()
    residual_error = np.max(np.abs(residual)) / np.max(
        np.abs(terms - terms.mean(axis=1, keepdims=True))
    )
    assert residual_error <= 1e-12
    ladder = (32, 64, 128, 256) if order == 4 else (512, 1024, 2048, 4096)
    errors = []

    def step_error(steps):
        model = _build(time / steps, length, points, order=order)
        final = physical_path(model, initial, np.zeros((steps, points)))[0][0]
        return relative_error(final, target)

    for steps in ladder:
        errors.append(step_error(steps))
    slopes = np.log2(np.asarray(errors[:-1]) / errors[1:])
    cutoff = int((2 / 3) * (points // 2) - 1)
    coefficients = np.fft.rfft(target)
    tail = (
        np.sqrt(2)
        * np.linalg.norm(coefficients[cutoff + 1 :])
        / (np.sqrt(points) * np.linalg.norm(target))
    )
    assert tail < 0.01 * errors[-1]
    print(
        f"B1 order={order} residual={residual_error:.16g} tail={tail:.16g} "
        f"errors={errors} slopes={slopes.tolist()}"
    )
    assert np.all(np.abs(slopes - order) <= 0.1)
    if order == 4:
        assert errors[-1] <= 1e-8
        print(f"B1 control 4096 steps error={step_error(4096):.16g}")


@pytest.mark.parametrize("h", [0.02, 0.01])
def test_b2_supplied_energy_balance(h):
    """Multiplying by the Helmholtz operator gives the conserved H¹ metric."""
    points = 33
    x = LENGTH * np.arange(points) / points
    initial = 0.2 * np.cos(x) + 0.08 * np.sin(2 * x) + 0.06 * np.cos(3 * x)
    model = _build(h, sigma=0.3, noise_spectrum=Modes([(1,), (2,)], (1, 0.25)))
    closure, defect = energy_balance(model, initial, h, 1)
    print(f"B2 h={h:g} closure={closure:.16g} defect={defect:.16g}")
    assert closure <= 1e-12
    assert abs(defect) <= 1e-5


@pytest.mark.parametrize("pre_inversion", [False, True])
@pytest.mark.parametrize("steps", [1, 8])
def test_b3_exact_covariance_and_phase(pre_inversion, steps, monkeypatch):
    """Orthogonal rotations have exact real-coordinate kick rate sigma²*q."""
    h, g = 1 / 64, 1.0
    weights = {0: 0.5, 1: 1.0, 2: 0.25}
    if pre_inversion:
        weights = {k: q / (1 + g * k**2) ** 2 for k, q in weights.items()}
    model = _build(
        h,
        convection_scale=0,
        sigma=0.3,
        mean_noise=True,
        noise_spectrum=Modes([(k,) for k in weights], tuple(weights.values())),
    )
    error, unforced = covariance_discrepancy(model, steps, weights, monkeypatch)
    k = np.arange(model.num_points // 2 + 1)
    target = np.exp(-1j * h * k / (1 + g * k**2))
    raw = jnp.ones((1, k.size), dtype=jnp.complex128)
    actual = jax.jit(lambda u: model.step_with_increment(u, jnp.zeros_like(u)))(raw)
    phase = np.max(np.abs(np.asarray(actual)[0] - target))
    print(
        f"B3 pre_inversion={pre_inversion} steps={steps} covariance={error:.16g} "
        f"unforced={unforced:.16g} phase={phase:.16g}"
    )
    assert max(error, unforced, phase) <= 1e-12
