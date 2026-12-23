"""Registered O1–O5 Ostrovsky gates, all on deterministic inputs."""

from itertools import combinations

import jax
import jax.numpy as jnp
import mpmath
import numpy as np
import pytest
from _dispersive_gates import (
    covariance_discrepancy,
    energy_balance,
    physical_path,
    relative_error,
)
from scipy.integrate import solve_ivp
from scipy.optimize import root

from exponax_spde import StochasticKortewegDeVries, StochasticOstrovsky
from exponax_spde.noise import Modes

LENGTH = 2 * np.pi
POINTS = 33
X = LENGTH * np.arange(POINTS) / POINTS
INITIAL = 0.2 * np.cos(X) + 0.08 * np.sin(2 * X) + 0.06 * np.cos(3 * X)
ROTATION = 0.4
K = 9
LADDERS = (
    (256, 512, 1024, 2048),
    (128, 256, 512, 1024),
    (64, 128, 256, 512),
    (32, 64, 128, 256),
)


def _build(h, beta, **kwargs):
    return StochasticOstrovsky(
        1,
        LENGTH,
        POINTS,
        h,
        dispersivity=beta,
        **({"sigma": 0.0} | kwargs),
    )


@pytest.mark.parametrize("beta", [1.0, -1.0])
def test_o1_phase_and_kdv(beta):
    """With zero flux, d/dx=ik gives exp(ih(beta*k**3-gamma/k))."""
    h = 1 / 64
    model = _build(h, beta, convection_scale=0)
    k = np.arange(1, POINTS // 2 + 1)
    phase = np.r_[0, np.exp(1j * h * (beta * k**3 - ROTATION / k))]
    modes = jnp.stack((jnp.ones(phase.size), 1j * jnp.ones(phase.size)))[:, None, :]
    advanced = jax.jit(
        jax.vmap(lambda u: model.step_with_increment(u, jnp.zeros_like(u)))
    )(modes)
    phase_error = np.max(np.abs(np.asarray(advanced) - np.asarray(modes) * phase))
    assert phase_error <= 1e-12
    assert np.all(np.asarray(advanced)[..., 0] == 0)
    dc = jnp.zeros_like(modes[0]).at[:, 0].set(1)
    assert np.all(np.asarray(model.step_with_increment(dc, dc)) == 0)

    no_rotation = _build(h, beta, rotation=0)
    kdv = StochasticKortewegDeVries(
        1,
        LENGTH,
        POINTS,
        h,
        convection_scale=1,
        dispersivity=beta,
        diffusivity=0,
        hyper_diffusivity=0,
        order=4,
        sigma=0,
        mean_noise=False,
    )
    state = jnp.fft.rfft(jnp.asarray(INITIAL)[None]).at[:, 0].set(0)
    kick = jnp.zeros_like(state)
    actual = np.asarray(
        jax.jit(lambda u: no_rotation.step_with_increment(u, kick))(state)
    )
    reference = np.asarray(jax.jit(lambda u: kdv.step_with_increment(u, kick))(state))
    parity = np.max(np.abs(actual - reference)) / np.max(np.abs(reference))
    print(f"O1 beta={beta:g} phase={phase_error:.16g} KdV={parity:.16g}")
    assert parity <= 1e-12


def _two_sided(amplitudes):
    return np.r_[amplitudes[::-1].conj(), 0, amplitudes]


def _square_coefficients(amplitudes):
    signed = _two_sided(amplitudes)
    return np.convolve(signed, signed)[2 * K + 1 : 3 * K + 1]


@pytest.mark.parametrize("beta", [1.0, -1.0])
def test_o2_travelling_wave(beta):
    """Integrate the moving-frame equation once and project out its constant."""
    k = np.arange(1, K + 1)
    dispersion = -beta * k**2 + ROTATION / k**2

    def residual(values):
        a, c = values[:-1], values[-1]
        return np.r_[(dispersion - c) * a + _square_coefficients(a / 2), a.sum() - 1]

    guess = np.r_[1, np.zeros(K - 1), ROTATION - beta]
    solution = root(residual, guess, tol=1e-12)
    assert solution.success, solution.message
    a, c = solution.x[:-1], solution.x[-1]
    direct = np.max(np.abs(residual(solution.x)))
    fine = LENGTH * np.arange(4 * POINTS) / (4 * POINTS)
    basis = np.cos(fine[:, None] * k)
    projected = (basis @ a) ** 2 @ basis / fine.size
    quadrature = np.max(np.abs((dispersion - c) * a + projected))
    assert max(direct, quadrature) <= 1e-12
    time = LENGTH / abs(c)
    model = _build(time / 1024, beta)
    initial = np.cos(X[:, None] * k) @ a
    target = np.cos((X[:, None] - c * time) * k) @ a
    final = physical_path(model, initial, np.zeros((1024, POINTS)))[0][0]
    error = relative_error(final, target)
    print(
        f"O2 beta={beta:g} c={c:.12g} "
        f"residual={max(direct, quadrature):.16g} error={error:.16g}"
    )
    assert error <= 1e-8


def _taylor_reference(beta):
    """Integrate via the registered coefficient recurrence in scaled time."""
    ctx = mpmath.mp.clone()
    ctx.dps = 40
    zero = ctx.mpc(0)
    width = 2 * K + 1
    state = [zero] * width
    state[K + 1 : K + 4] = [
        ctx.mpc("0.1"),
        ctx.mpc(0, "-0.04"),
        ctx.mpc("0.03"),
    ]
    state[:K] = [value.conjugate() for value in state[:K:-1]]
    step = ctx.mpf(1) / 256
    rotation = ctx.mpf("0.4")
    linear = [ctx.j * (int(beta) * j**3 - rotation / j) for j in range(1, K + 1)]
    pairs = [
        [(K + k, K + j - k) for k in range(j - K, K + 1) if k not in (0, j)]
        for j in range(1, K + 1)
    ]
    for _ in range(64):
        series = [state]
        for n in range(18):
            row = [zero] * width
            for j, (frequency, modes) in enumerate(zip(linear, pairs, strict=True), 1):
                quadratic = zero
                for r in range(n // 2 + 1):
                    a, b = series[r], series[n - r]
                    term = sum((a[left] * b[right] for left, right in modes), zero)
                    quadratic += term if 2 * r == n else 2 * term
                value = step * (
                    frequency * series[n][K + j] - ctx.j * j * quadratic / 2
                )
                row[K + j] = value / (n + 1)
                row[K - j] = row[K + j].conjugate()
            series.append(row)
        state = [sum(column, zero) for column in zip(*series, strict=True)]
    return np.asarray(state[K + 1 :], dtype=np.complex128)


@pytest.mark.slow
@pytest.mark.parametrize("beta", [1.0, -1.0])
def test_o3_etdrk_orders(beta):
    """Independent DOP853 integrates the real coordinates of a finite Galerkin ODE."""
    k = np.arange(1, K + 1)
    linear = 1j * (beta * k**3 - ROTATION / k)
    wave = np.exp(1j * X[:, None] * k)
    initial = np.zeros(K, dtype=complex)
    initial[:3] = 0.1, -0.04j, 0.03

    def rhs(_time, values):
        a = values[:K] + 1j * values[K:]
        derivative = linear * a - 0.5j * k * _square_coefficients(a)
        return np.r_[derivative.real, derivative.imag]

    def oracle(rtol, atol):
        result = solve_ivp(
            rhs,
            (0, 0.25),
            np.r_[initial.real, initial.imag],
            method="DOP853",
            rtol=rtol,
            atol=atol,
        )
        assert result.success, result.message
        return 2 * np.real(wave @ (result.y[:K, -1] + 1j * result.y[K:, -1]))

    target = 2 * np.real(wave @ _taylor_reference(beta))
    references = (oracle(1e-13, 1e-18), oracle(3e-14, 1e-18), target)
    differences = [
        max(relative_error(a, b), relative_error(b, a))
        for a, b in combinations(references, 2)
    ]
    for order, ladder in enumerate(LADDERS, start=1):
        errors = []
        for steps in ladder:
            model = _build(0.25 / steps, beta, order=order)
            final = physical_path(model, INITIAL, np.zeros((steps, POINTS)))[0][0]
            errors.append(relative_error(final, target))
        slopes = np.log2(np.asarray(errors[:-1]) / errors[1:])
        print(
            f"O3 beta={beta:g} order={order} errors={errors} "
            f"slopes={slopes.tolist()} pairwise={differences}"
        )
        assert max(differences) < 0.01 * errors[-1]
        assert np.all(np.abs(slopes - order) <= 0.1)


@pytest.mark.parametrize(
    "beta,h", [(1.0, 0.02), (1.0, 0.01), (-1.0, 0.02), (-1.0, 0.01)]
)
def test_o4_supplied_energy_balance(beta, h):
    """The skew linear terms and the projected conservative flux conserve L²."""
    model = _build(h, beta, sigma=0.3, noise_spectrum=Modes([(1,), (2,)], (1, 0.25)))
    closure, defect = energy_balance(model, INITIAL, h, 0)
    print(f"O4 beta={beta:g} h={h:g} closure={closure:.16g} defect={defect:.16g}")
    assert closure <= 1e-12
    assert abs(defect) <= 1e-5


@pytest.mark.parametrize("beta,steps", [(1.0, 1), (1.0, 8), (-1.0, 1), (-1.0, 8)])
def test_o5_exact_covariance(beta, steps, monkeypatch):
    """Each modal rotation preserves isotropic power sigma²*q*h in its pair."""
    weights = {1: 1.0, 2: 0.25}
    model = _build(
        1 / 64,
        beta,
        convection_scale=0,
        sigma=0.3,
        noise_spectrum=Modes([(k,) for k in weights], tuple(weights.values())),
    )
    error, unforced = covariance_discrepancy(model, steps, weights, monkeypatch)
    print(
        f"O5 beta={beta:g} steps={steps} covariance={error:.16g} "
        f"unforced={unforced:.16g}"
    )
    assert error <= 1e-12
    assert unforced <= 1e-12
