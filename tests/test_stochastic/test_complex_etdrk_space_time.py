"""Cnoidal-wave verification on the registered Korteweg–de Vries ladders."""

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import ellipj, ellipk

from exponax_spde import StochasticKortewegDeVries

pytestmark = pytest.mark.skipif(
    not jax.config.jax_enable_x64, reason="Registered float64 comparisons."
)
LENGTH = 2 * np.pi
M = 0.9
OFFSET = -0.3
B1 = 1.5
A3 = 0.25
END = 0.5
KAPPA = 2 * ellipk(M) / LENGTH
SPEED = A3 * (6 * OFFSET + 4 * KAPPA**2 * (2 * M - 1))
AMPLITUDE = 6 * A3 / B1
NOME = np.exp(-np.pi * ellipk(1 - M) / ellipk(M))
TIME_STEPS = {
    1: (256, 512, 1024, 2048),
    2: (128, 256, 512, 1024),
    3: (64, 128, 256, 512),
    4: (32, 64, 128, 256),
}
SPACE_GRID = (15, 17, 19, 23, 25, 29, 31, 35, 37, 41, 43)


def _wave(x, time):
    _, cn, _, _ = ellipj(KAPPA * (x - SPEED * time), M)
    return AMPLITUDE * (OFFSET + 2 * M * KAPPA**2 * cn**2)


@pytest.fixture(scope="module")
def wave_reference():
    """Check the travelling-wave equation via Jacobi's derivative identities."""
    x = np.arange(257) * LENGTH / 257
    sn, cn, dn, _ = ellipj(KAPPA * (x - SPEED * END), M)
    y = cn**2
    y_prime = -2 * cn * sn * dn
    # From y'^2 = 4 y (1-y)(1-M+My), differentiate twice.
    y_third = (4 * (2 * M - 1) - 12 * M * y) * y_prime
    prefactor = AMPLITUDE * 2 * M * KAPPA**2
    ux = prefactor * KAPPA * y_prime
    uxxx = prefactor * KAPPA**3 * y_third
    terms = (-SPEED * ux, B1 * _wave(x, END) * ux, A3 * uxxx)
    residual = np.max(np.abs(sum(terms))) / max(np.max(np.abs(t)) for t in terms)
    periodic = np.max(np.abs(_wave(x + LENGTH, END) - _wave(x, END)))
    print(
        f"Cnoidal residual={residual:.12g}, period error={periodic:.12g}, q={NOME:.12g}"
    )
    assert residual <= 1e-12
    assert periodic <= 1e-12
    return _wave


def _terminal_error(n, steps, order, stock, wave):
    x = np.arange(n) * LENGTH / n
    initial = jnp.fft.rfft(jnp.asarray(wave(x, 0)[None]))
    zero = jnp.zeros_like(initial)
    options = dict(
        convection_scale=B1,
        dispersivity=A3,
        diffusivity=0.0,
        hyper_diffusivity=0.0,
        order=order,
    )
    if stock:
        solver = ex.stepper.KortewegDeVries(
            1,
            LENGTH,
            n,
            END / steps,
            single_channel=True,
            conservative=True,
            **options,
        )
        step = solver.step_fourier
    else:
        solver = StochasticKortewegDeVries(
            1, LENGTH, n, END / steps, sigma=0, **options
        )
        assert solver.dealiasing_fraction == 2 / 3

        def step(u):
            return solver.step_with_increment(u, zero)

    @jax.jit
    def advance(u):
        return jax.lax.fori_loop(0, steps, lambda _, state: step(state), u)

    actual = np.fft.irfft(np.asarray(advance(initial))[0], n=n)
    exact = wave(x, END)
    return float(np.linalg.norm(actual - exact) / np.linalg.norm(exact))


def _time_errors(order, *, stock, wave):
    levels = TIME_STEPS[order]
    errors = np.array([_terminal_error(64, n, order, stock, wave) for n in levels])
    rates = np.log2(errors[:-1] / errors[1:])
    print(
        f"order={order}, steps={levels}, errors={errors.tolist()}, "
        f"rates={rates.tolist()}"
    )
    return rates


@pytest.mark.parametrize("order", TIME_STEPS)
def test_cnoidal_time_order(order, wave_reference):
    """S1 gates the corrected temporal order against the exact analytic wave."""
    rates = _time_errors(order, stock=False, wave=wave_reference)
    assert np.all(np.abs(rates - order) <= 0.1)


def _space_errors(*, stock, wave):
    retained = np.array([(2 * (n // 2)) // 3 - 1 for n in SPACE_GRID])
    errors = np.array([_terminal_error(n, 4096, 4, stock, wave) for n in SPACE_GRID])
    scaled = errors / (retained + 1)
    ratios = scaled / NOME ** (retained + 1)
    decay = np.exp(np.polyfit(retained, np.log(scaled), 1)[0])
    print(f"grids={SPACE_GRID}, K={retained.tolist()}, errors={errors.tolist()}")
    print(f"ratios={ratios.tolist()}, per-mode decay={decay:.12g}")
    return ratios, decay


@pytest.mark.slow
def test_cnoidal_spectral_accuracy(wave_reference):
    """S2 uses the elliptic nome envelope from DLMF 22.11.13."""
    ratios, decay = _space_errors(stock=False, wave=wave_reference)
    assert np.all(ratios <= 20)
    assert 0.12 <= decay <= 0.16


@pytest.mark.parametrize("order", TIME_STEPS)
def test_stock_cnoidal_time_diagnostic(order, wave_reference):
    """S3 records the stock temporal ladder."""
    _time_errors(order, stock=True, wave=wave_reference)


def test_stock_cnoidal_space_diagnostic(wave_reference):
    """S3 records the stock spatial ladder."""
    _space_errors(stock=True, wave=wave_reference)
