"""Exact reaction splitting and its diffusion-only stochastic convolution."""

from functools import partial

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _registry import ALLEN_CAHN, BATCH, Equation
from test_contracts import check_coupled_order, check_powers, convolution_factor

import exponax_spde as spde

SCHEMES = ("lie", "strang")


def reaction(u, t, rate):
    return u / np.sqrt(u**2 + (1 - u**2) * np.exp(-2 * rate * t))


def terminal(model, u, steps):
    u_hat = ex.fft(jnp.asarray(u))
    increment = jnp.zeros_like(u_hat)
    result = jax.lax.fori_loop(
        0,
        steps,
        lambda _, v: model.step_with_increment(v, increment),
        u_hat,
    )
    return ex.ifft(result, num_points=u.shape[-1])


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("steps", [1, 4, 16])
def test_exact_reaction_limits(scheme, steps):
    n, end = 16, 0.24
    field = np.linspace(-1.5, 1.25, n)[None, :]
    for rate, nu, u in (
        (1.8, 0.1, np.full((1, n), 1.5)),
        (1.8, 0.0, field),
        (-0.1, 0.0, field),
    ):
        model = spde.StochasticAllenCahn(
            1,
            1.0,
            n,
            end / steps,
            lambda_=rate,
            diffusivity=nu,
            sigma=0,
            scheme=scheme,
        )
        expected = reaction(u, end, rate)
        error = np.max(np.abs(np.asarray(terminal(model, u, steps)) - expected))
        relative = error / np.max(np.abs(expected))
        print(
            f"{scheme} steps={steps} rate={rate} nu={nu} "
            f"exact-flow error={relative:.8g}"
        )
        assert relative <= 1e-13


@pytest.mark.parametrize(("scheme", "p"), [("lie", 1), ("strang", 2)])
def test_deterministic_order_and_collocation_reference(scheme, p):
    n, end, nu, rate = 32, 0.25, 0.05, 2.0
    x = 2 * np.pi * np.arange(n) / n
    u0 = (0.3 + 0.4 * np.cos(x) + 0.15 * np.sin(2 * x))[None, :]
    counts = np.array([8, 16, 32, 64, 128])
    states = []
    for count in counts:
        model = spde.StochasticAllenCahn(
            1,
            1.0,
            n,
            end / count,
            diffusivity=nu,
            lambda_=rate,
            sigma=0,
            scheme=scheme,
        )
        states.append(np.asarray(terminal(model, u0, count)))
    errors = [
        np.linalg.norm(a - b) for a, b in zip(states[:-1], states[1:], strict=True)
    ]
    order = np.polyfit(np.log(end / counts[:-1]), np.log(errors), 1)[0]
    assert p - 0.1 <= order <= p + 0.1

    def upstream(dealiasing_fraction):
        model = ex.stepper.reaction.AllenCahn(
            1,
            1.0,
            n,
            end / 1024,
            diffusivity=nu,
            first_order_coefficient=rate,
            third_order_coefficient=-rate,
            dealiasing_fraction=dealiasing_fraction,
            order=4,
        )
        u_hat = jax.lax.fori_loop(
            0,
            1024,
            lambda _, v: model.step_fourier(v),
            ex.fft(jnp.asarray(u0)),
        )
        return np.asarray(ex.ifft(u_hat, num_points=n))

    reference, unmasked = upstream(1.0), upstream(None)
    estimate = np.max(np.abs(states[-2] - states[-1])) / (2**p - 1)
    tolerance = 1.25 * estimate
    masking_gap = np.max(np.abs(reference - unmasked))
    error = np.max(np.abs(states[-1] - reference))
    print(f"{scheme}: deterministic order={order:.8g}, errors={errors}")
    print(
        f"{scheme}: ETDRK4 gap={error:.8g}, tolerance={tolerance:.8g}, "
        f"mask gap={masking_gap:.8g}"
    )
    assert masking_gap <= tolerance / 100
    assert error <= tolerance


@pytest.mark.parametrize("scheme", SCHEMES)
def test_split_replays_diffusion_path(scheme):
    n, h = 16, 0.01
    kwargs = dict(sigma=0.2, diffusivity=0.05, noise_alpha=1.5)
    model = spde.StochasticAllenCahn(1, 1.0, n, h, lambda_=0, scheme=scheme, **kwargs)
    diffusion = spde.StochasticDiffusion(1, 1.0, n, h, **kwargs)
    keys = jax.random.split(jax.random.key(253014), 12)
    draws = jax.vmap(diffusion.sample_increment)(keys)
    np.testing.assert_array_equal(jax.vmap(model.sample_increment)(keys), draws)
    u0 = ex.fft(jnp.linspace(-0.2, 0.6, n)[None, :])

    def solve(stepper):
        def step(u, inc):
            state = stepper.step_with_increment(u, inc)
            return state, state

        return jax.lax.scan(step, u0, draws)[1]

    a, b = (np.asarray(solve(stepper)) for stepper in (model, diffusion))
    relative = np.max(np.abs(a - b)) / np.max(np.abs(b))
    print(f"{scheme}: lambda-zero paired diffusion error={relative:.8g}")
    assert relative <= 1e-13


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("rate", [0.0, 2.0])
def test_split_ou_law(scheme, rate):
    """Gaussian powers use the diffusion-only convolution and exact CV.

    A raw rFFT of unit grid noise has expected power N. Scaling to physical
    covariance gives sigma² q F_h/dx, where F_h = ∫exp(2νΔ_k s)ds.
    With positive reaction test the linear substep before any post-flow.
    """
    n, extent, h, nu, alpha, sigma = 12, 1.3, 0.01, 0.05, 0.5, 0.35
    stepper = spde.StochasticAllenCahn(
        1,
        extent,
        n,
        h,
        diffusivity=nu,
        lambda_=rate,
        sigma=sigma,
        noise_alpha=alpha,
        scheme=scheme,
    )
    k = 2 * np.pi * np.fft.rfftfreq(n, d=extent / n)
    q = (1 + k * k) ** (-alpha)
    expected = n * sigma**2 * q * convolution_factor(-nu * k * k, h) / (extent / n)
    zero = jnp.zeros((1, n // 2 + 1), dtype=jnp.complex128)

    @jax.jit
    def sample(key):
        keys = jax.random.split(key, BATCH)
        if rate == 0.0:
            inc = jax.vmap(lambda k: stepper.step_fourier(zero, key=k))(keys)
        else:
            inc = jax.vmap(stepper.sample_increment)(keys)
        return jnp.abs(inc[:, 0]) ** 2

    case_id = 30 + 2 * SCHEMES.index(scheme) + int(rate != 0)
    check_powers(case_id, sample, expected)


def test_large_reaction_steps_remain_bounded():
    n, steps, h, rate = 8, 2, 0.5, 8.0
    u0 = jnp.full((1, n), 1.5)
    for scheme in SCHEMES:
        stepper = spde.StochasticAllenCahn(
            1, 1.0, n, h, sigma=0, lambda_=rate, scheme=scheme
        )
        result = np.asarray(terminal(stepper, u0, steps))
        bound = np.max(np.abs(result))
        print(f"{scheme}: max |u| after 2 steps={bound:.10g}")
        assert np.isfinite(result).all() and bound <= 1.5
        stiff = spde.StochasticAllenCahn(
            1, 1.0, n, 1.0, sigma=0, lambda_=1000, scheme=scheme, diffusivity=0
        )
        np.testing.assert_allclose(terminal(stiff, jnp.full_like(u0, 1e200), 1), 1.0)
        np.testing.assert_array_equal(terminal(stiff, jnp.zeros_like(u0), 1), 0.0)
    etdrk = spde.StochasticAllenCahn(
        1, 1.0, n, h, sigma=0, lambda_=rate, use_taming=False
    )
    result = np.asarray(terminal(etdrk, u0, steps))
    print(f"untamed ETDRK1: max |u| after 2 steps={np.max(np.abs(result)):.10g}")
    assert not np.isfinite(result).all() or np.max(np.abs(result)) > 1e3


def split_equation(scheme):
    return Equation(
        f"{scheme} DIAGNOSTIC",
        partial(ALLEN_CAHN.stepper, scheme=scheme),
        ALLEN_CAHN.drift,
        (1,),
    )


@pytest.mark.slow
@pytest.mark.parametrize("scheme", SCHEMES)
def test_split_coupled_order_diagnostic(scheme):
    """Pair all paths and levels; report the interval and gate only its lower end."""
    check_coupled_order(
        split_equation(scheme), "additive", (0.4, np.inf), 34 + SCHEMES.index(scheme)
    )


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"noise_type": "multiplicative"}, "additive noise"),
        ({"use_milstein": True}, "without Milstein"),
        ({"order": 2}, "order=1"),
        ({"use_taming": True}, "use_taming=False"),
    ],
)
def test_incompatible_splitting_options(scheme, options, message):
    with pytest.raises(ValueError, match=message):
        spde.StochasticAllenCahn(1, 1.0, 8, 0.01, scheme=scheme, **options)


def test_split_defaults_and_unknown_scheme():
    for scheme, expected in (("etdrk", True), ("lie", False), ("strang", False)):
        assert (
            spde.StochasticAllenCahn(1, 1.0, 8, 0.01, scheme=scheme).use_taming
            is expected
        )
    with pytest.raises(ValueError, match="scheme must be"):
        spde.StochasticAllenCahn(1, 1.0, 8, 0.01, scheme="invalid")


@pytest.mark.parametrize("milstein", [False, True])
def test_mean_noise_switch_and_milstein_centring(milstein):
    """Dropping DC subtracts q₀ from the full-spectrum Wiener variance."""
    n, extent, h, sigma, alpha = 12, 1.3, 0.02, 0.4, 1.0
    options = dict(
        diffusivity=0,
        lambda_=0,
        noise_type="multiplicative",
        sigma=sigma,
        noise_alpha=alpha,
        use_milstein=milstein,
    )
    model = spde.StochasticAllenCahn(1, extent, n, h, mean_noise=False, **options)
    default = spde.StochasticAllenCahn(1, extent, n, h, **options)
    key = jax.random.key(253321)
    draw = np.asarray(model.sample_increment(key))
    truth = np.asarray(default.sample_increment(key))
    np.testing.assert_array_equal(draw[..., 1:], truth[..., 1:])
    np.testing.assert_array_equal(draw[..., 0], 0)
    noise = np.fft.irfft(draw, n=n)
    u = np.linspace(-0.1, 0.5, n)[None, :]
    kick = sigma * u * noise
    if milstein:
        k = 2 * np.pi * np.fft.fftfreq(n, d=extent / n)
        variance = h / extent * np.sum((1 + k[1:] ** 2) ** -alpha)
        kick += 0.5 * sigma**2 * u * (noise**2 - variance)
    result = model.step_with_increment(ex.fft(jnp.asarray(u)), jnp.asarray(draw))
    np.testing.assert_allclose(result, np.fft.rfft(u + kick), rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("scheme", ["etdrk", *SCHEMES])
def test_additive_increment_excludes_only_dc(scheme):
    kwargs = dict(scheme=scheme)
    model = spde.StochasticAllenCahn(1, 1.0, 8, 0.02, mean_noise=False, **kwargs)
    default = spde.StochasticAllenCahn(1, 1.0, 8, 0.02, **kwargs)
    key = jax.random.key(253321)
    draw = np.asarray(model.sample_increment(key))
    np.testing.assert_array_equal(draw[..., 0], 0)
    np.testing.assert_array_equal(
        draw[..., 1:], np.asarray(default.sample_increment(key))[..., 1:]
    )


@pytest.mark.parametrize("scheme", SCHEMES)
def test_supplied_increment_matches_split_oracle(scheme):
    """Compare the ordering of the heat, reaction and noise compositions."""
    n, h, nu, rate = 16, 0.02, 0.05, 1.8
    u = np.linspace(-0.3, 0.7, n)[None, :]
    increment = np.fft.rfft(np.linspace(-0.02, 0.01, n)[None, :])
    model = spde.StochasticAllenCahn(
        1,
        1.0,
        n,
        h,
        diffusivity=nu,
        lambda_=rate,
        scheme=scheme,
    )
    dt = h / 2 if scheme == "strang" else h
    k = 2 * np.pi * np.fft.rfftfreq(n, d=1 / n)
    expected = np.exp(-nu * h * k * k) * np.fft.rfft(reaction(u, dt, rate)) + increment
    if scheme == "strang":
        expected = np.fft.rfft(reaction(np.fft.irfft(expected, n=n), dt, rate))
    result = model.step_with_increment(
        jnp.asarray(np.fft.rfft(u)), jnp.asarray(increment)
    )
    np.testing.assert_allclose(result, expected, rtol=1e-13, atol=1e-13)


def test_coupled_richardson_rejects_different_noise_or_split():
    fine = spde.StochasticAllenCahn(1, 1.0, 8, 0.01, scheme="lie")
    for name, settings in (
        ("mean_noise", dict(scheme="lie", mean_noise=False)),
        ("scheme", dict(scheme="etdrk")),
    ):
        coarse = spde.StochasticAllenCahn(1, 1.0, 8, 0.02, **settings)
        with pytest.raises(ValueError, match=name):
            spde.richardson_weak_extrapolation(
                coarse,
                fine,
                jnp.zeros((1, 8)),
                1,
                jax.random.key(77),
                coupled=True,
            )
