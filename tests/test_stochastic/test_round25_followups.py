"""Unmixed KS symbols, chaotic-regime diagnostics and the reaction pole."""

from functools import partial

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _registry import BATCH, Equation
from test_contracts import check_coupled_order, check_powers, convolution_factor

import exponax_spde as spde

CHAOTIC_GRID = dict(n=64, finest=512, end=2, sigma=0.1, alpha=1)


def _chaotic(solver, n, dt, **noise):
    return solver(1, 22.0, n, dt, **noise)


CHAOTIC = tuple(
    Equation(
        f"DIAGNOSTIC {name}",
        partial(_chaotic, solver),
        None,
        (1,),
        extent=22.0,
        second_order_scale=1.0,
        fourth_order_scale=1.0,
    )
    for name, solver in (
        ("height KS", spde.StochasticKuramotoSivashinsky),
        ("conservative KS", spde.StochasticKuramotoSivashinskyConservative),
    )
)


@pytest.mark.slow
@pytest.mark.parametrize("index", [0, 1], ids=["height", "conservative"])
def test_chaotic_ks_coupled_order(index):
    """The squared-error pilot sizes RMS, whose RSE is half that of mean power."""
    check_coupled_order(
        CHAOTIC[index], "additive", (0.8, np.inf), 50 + index, **CHAOTIC_GRID
    )


@pytest.mark.parametrize(
    ("d", "n", "order"),
    [(2, 8, order) for order in (1, 2, 3, 4)] + [(3, 6, 1), (3, 6, 4)],
)
def test_multidimensional_ks_parity_and_unmixed_symbol(d, n, order):
    extent = 2 * np.pi
    args = (d, extent, n, 0.01)
    upstream = ex.stepper.KuramotoSivashinsky(*args, order=order)
    model = spde.StochasticKuramotoSivashinsky(*args, order=order, sigma=0)
    field = jnp.linspace(-0.4, 0.5, n**d).reshape((1,) + (n,) * d)
    hat = ex.fft(field)
    key = jax.random.key(263026)
    for actual, expected in (
        (model(field, key=key), upstream(field)),
        (model.step_fourier(hat, key=key), upstream.step_fourier(hat)),
    ):
        assert np.asarray(actual).tobytes() == np.asarray(expected).tobytes()
    derivative = ex.spectral.build_derivative_operator(d, extent, n)
    linear = upstream._build_linear_operator(derivative)
    np.testing.assert_array_equal(model._linear_symbol, linear.real)
    laplace = np.asarray(derivative**2).real.sum(axis=0, keepdims=True)
    assert not np.array_equal(linear.real, -laplace - laplace**2)


def test_multidimensional_ks_unstable_and_mixed_power():
    """Raw rFFT power is N² times the per-cell variance σ²q F_h/dx²."""
    n, h, extent, sigma, alpha = 8, 0.025, 2 * np.pi, 0.35, 0.5
    opts = dict(second_order_scale=1.0, fourth_order_scale=0.2)
    upstream = ex.stepper.KuramotoSivashinsky(2, extent, n, h, **opts)
    stepper = spde.StochasticKuramotoSivashinsky(
        2, extent, n, h, sigma=sigma, noise_alpha=alpha, **opts
    )
    derivative = ex.spectral.build_derivative_operator(2, extent, n)
    L = np.asarray(upstream._build_linear_operator(derivative).real)[0]
    assert L[1, 0] > 0 and L[1, 1] > 0
    kx = 2 * np.pi * np.fft.fftfreq(n, d=extent / n)[:, None]
    ky = 2 * np.pi * np.fft.rfftfreq(n, d=extent / n)[None, :]
    q = (1 + kx**2 + ky**2) ** (-alpha)
    q[0, 0] = 0
    expected = n**2 * sigma**2 * q * convolution_factor(L, h) / (extent / n) ** 2
    zero = ex.fft(jnp.zeros((1, n, n)))

    @jax.jit
    def power(key):
        out = jax.vmap(lambda key: stepper.step_fourier(zero, key=key))(
            jax.random.split(key, BATCH)
        )
        return (jnp.abs(out[:, 0]) ** 2).reshape(BATCH, -1)

    mean, se = check_powers(52, power, expected.ravel())
    i = expected.shape[1] + 1
    print(
        f"mixed unstable (1,1): {mean[i]:.8g} ±{se[i]:.5g}, target={expected[1, 1]:.8g}"
    )


def test_multidimensional_ks_unforced_mean():
    n = 8
    model = spde.StochasticKuramotoSivashinsky(2, 2 * np.pi, n, 0.01)
    initial = jnp.linspace(0.0, 0.5, n * n).reshape(1, n, n)
    run = jax.jit(spde.stochastic_rollout(model, num_steps=20))
    states = np.asarray(run(initial, jax.random.key(263027)))
    error = np.max(np.abs(states.mean(axis=(-2, -1)) - np.asarray(initial).mean()))
    print(f"2-D KS max unforced mean error={error:.8g}")
    assert error <= 1e-13


@pytest.mark.parametrize("scheme", ["lie", "strang"])
def test_negative_reaction_crosses_finite_time_pole(scheme):
    # At λ=-1 and u=2, the pole is log(4/3)/2, before even the half step.
    stepper = spde.StochasticAllenCahn(
        1,
        1.0,
        8,
        0.6,
        diffusivity=0,
        lambda_=-1,
        sigma=0,
        scheme=scheme,
    )
    out = stepper(jnp.full((1, 8), 2.0), key=jax.random.key(263028))
    assert not np.isfinite(np.asarray(out)).any()
