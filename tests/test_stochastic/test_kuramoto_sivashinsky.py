"""Exact KS mode laws, DC policy and continuum warnings."""

import warnings

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _registry import BATCH, BURGERS, DIFFUSION, KS_CONSERVATIVE, KS_HEIGHT, initial
from test_contracts import check_powers, convolution_factor

import exponax_spde as spde


def test_height_linear_ou_two_timesteps():
    """For additive linear modes multiply sigma² q by F_T/dx and raw FFT N.

    Include the unstable real symbol and measure terminal powers at
    common T using independent keys. The Gaussian-square CV is at most √2.
    """
    n, extent, T, sigma, alpha = 12, 2 * np.pi, 0.4, 0.35, 0.75
    k = 2 * np.pi * np.fft.rfftfreq(n, d=extent / n)
    L = 2 * k**2 - 0.5 * k**4
    assert L[1] > 0
    q = (1 + k**2) ** -alpha
    target = n * sigma**2 * q * convolution_factor(L, T) / (extent / n)
    assert target[1] > 1.5 * n * sigma**2 * q[1] * T / (extent / n)

    estimates = []
    for id_, steps in ((40, 10), (41, 20)):
        model = spde.StochasticKuramotoSivashinsky(
            1,
            extent,
            n,
            T / steps,
            gradient_norm_scale=0.0,
            second_order_scale=2.0,
            fourth_order_scale=0.5,
            mean_noise=True,
            sigma=sigma,
            noise_alpha=alpha,
        )

        def batch(key, model=model, steps=steps):
            def one(key):
                zero = jnp.zeros((1, n // 2 + 1), dtype=jnp.complex128)

                def step(u, key):
                    return model.step_fourier(u, key=key), None

                u, _ = jax.lax.scan(step, zero, jax.random.split(key, steps))
                return jnp.abs(u[0]) ** 2

            return jax.vmap(one)(jax.random.split(key, BATCH))

        mean, se = check_powers(id_, jax.jit(batch), target)
        estimates.append((mean, se))
        print(
            f"Height OU h={T / steps:.3g} L1={L[1]:.3g}: "
            f"power={mean[1]:.8g} ±{se[1]:.5g}, target={target[1]:.8g}"
        )
    (a, sa), (b, sb) = estimates
    discrepancy = np.max(np.abs(a - b) / np.hypot(sa, sb))
    print(f"Height OU dt comparison: max discrepancy={discrepancy:.4f} SE")
    assert discrepancy <= 5


@pytest.mark.parametrize(
    "equation",
    [KS_HEIGHT, KS_CONSERVATIVE, DIFFUSION, BURGERS],
    ids=lambda eq: eq.name,
)
def test_no_mean_noise_preserves_spatial_mean(equation):
    """Linear DC is zero and periodic drift has zero mean in these solvers."""
    n, steps, h = 16, 12, 0.02
    u = initial(n)
    model = equation.stepper(n, h, sigma=0.35, noise_alpha=0.5, mean_noise=False)
    key = jax.random.key(253041)
    inc = np.asarray(model.sample_increment(key))
    np.testing.assert_array_equal(inc[..., 0], 0)
    run = jax.jit(spde.stochastic_rollout(model, num_steps=steps))
    result = np.asarray(run(u, key))
    error = np.max(np.abs(result.mean(axis=-1) - np.asarray(u).mean()))
    print(f"{equation.name}: unforced DC pathwise mean error={error:.8g}")
    assert error <= 1e-13


@pytest.mark.parametrize(
    "equation", [KS_HEIGHT, KS_CONSERVATIVE], ids=lambda eq: eq.name
)
def test_ks_mean_noise_is_brownian(equation):
    """The nonlinearity's DC is zero, giving variance sigma² q₀ T/extent."""
    n, steps, h, sigma = 16, 12, 0.02, 0.35
    model = equation.stepper(n, h, sigma=sigma, noise_alpha=0.5, mean_noise=True)
    state = ex.fft(initial(n))

    def one(key):
        def step(u_hat, k):
            return model.step_fourier(u_hat, key=k), None

        last, _ = jax.lax.scan(step, state, jax.random.split(key, steps))
        return ((last[0, 0] - state[0, 0]).real / n) ** 2

    @jax.jit
    def batch(key):
        return jax.vmap(one)(jax.random.split(key, BATCH))

    id_ = 42 if equation == KS_HEIGHT else 43
    check_powers(id_, batch, np.asarray(sigma**2 * steps * h / equation.extent))


@pytest.mark.parametrize(
    ("d", "alpha", "warn"),
    [(1, 0, False), (2, 0, True), (3, 0.5, True), (3, 0.75, False)],
)
def test_ks_height_warnings(d, alpha, warn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", spde.NoiseRegularityWarning)
        model = spde.StochasticKuramotoSivashinsky(
            d, 2 * np.pi, 4, 0.01, noise_alpha=alpha
        )
    warnings_ = [
        w for w in caught if issubclass(w.category, spde.NoiseRegularityWarning)
    ]
    assert bool(warnings_) is warn
    assert model.mean_noise is False
    if warn:
        assert warnings_[0].filename == __file__
        assert "continuum squared gradient" in str(warnings_[0].message)


def test_ks_conservative_scope():
    with pytest.raises(
        ValueError, match="1-D only[.].*StochasticKuramotoSivashinsky height form"
    ):
        spde.StochasticKuramotoSivashinskyConservative(2, 2 * np.pi, 4, 0.01)
    with warnings.catch_warnings():
        warnings.simplefilter("error", spde.NoiseRegularityWarning)
        model = spde.StochasticKuramotoSivashinskyConservative(
            1,
            2 * np.pi,
            4,
            0.01,
            noise_alpha=0,
        )
    assert model.mean_noise is False
