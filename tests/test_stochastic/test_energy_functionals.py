"""Derived fixed-grid energy and conditional Itô balance benchmarks."""

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _registry import BATCH, chunks

import exponax_spde as spde
from exponax_spde import functionals
from exponax_spde.noise import Modes

VOLUME = 2 * np.pi
GRADIENT_CASES = (
    (
        spde.StochasticAllenCahn,
        functionals.ginzburg_landau,
        dict(diffusivity=0.06, lambda_=0.8, use_taming=False),
    ),
    (
        spde.StochasticCahnHilliard,
        functionals.van_der_waals,
        dict(diffusivity=0.2, gamma=0.025),
    ),
    (spde.StochasticSwiftHohenberg, functionals.swift_hohenberg, {}),
)
QUADRATIC_CASES = (
    (spde.StochasticBurgers, dict(diffusivity=0.06, mean_noise=False)),
    (
        spde.StochasticKuramotoSivashinskyConservative,
        dict(second_order_scale=0.08, fourth_order_scale=0.03, mean_noise=False),
    ),
    (spde.StochasticDiffusion, dict(diffusivity=0.06)),
    (spde.StochasticAdvectionDiffusion, dict(diffusivity=0.06, velocity=0.7)),
)
LABELS = (
    "Allen–Cahn",
    "Cahn–Hilliard",
    "Swift–Hohenberg",
    "Burgers",
    "KS",
    "Diffusion",
    "Advection–diffusion",
)
FACTORS = (8, 4, 2, 1)
PATHS = (64, 64, 256, 320, 128, 64, 64)


def _initial(n):
    x = 2 * jnp.pi * jnp.arange(n) / n
    return (0.35 + 0.2 * jnp.sin(x) + 0.1 * jnp.cos(2 * x))[None]


def test_spectral_energies_against_trigonometric_integrals():
    n, m, a = 16, 0.35, 0.2
    x = 2 * np.pi * np.arange(n) / n
    u = jnp.asarray(m + a * np.sin(x))[None]
    u2 = m**2 + a**2 / 2
    u3 = m**3 + 1.5 * m * a**2
    u4 = m**4 + 3 * m**2 * a**2 + 3 * a**4 / 8
    du2 = a**2 / 2
    ac = VOLUME * (0.06 * du2 / 2 + 0.8 * (u4 - 2 * u2 + 1) / 4)
    ch = VOLUME * 0.2 * (0.025 * du2 / 2 - u2 / 2 + u4 / 4)
    sh = VOLUME * ((m * m - 0.7 * u2) / 2 - u3 / 3 + u4 / 4)
    for (cls, energy, options), target in zip(
        GRADIENT_CASES, (ac, ch, sh), strict=True
    ):
        model = cls(1, VOLUME, n, 0.001, sigma=0, **options)
        actual = jax.jit(lambda f, energy=energy, model=model: energy(model, f))(u)
        np.testing.assert_allclose(actual, target, rtol=1e-14, atol=1e-14)
    nyquist = jnp.asarray((-1.0) ** np.arange(n))[None]
    np.testing.assert_allclose(functionals.quadratic_energy(nyquist), 0.5, rtol=1e-14)
    np.testing.assert_allclose(functionals.quadratic_energy(u, VOLUME), VOLUME * u2 / 2)


@pytest.mark.parametrize("index", range(3), ids=LABELS[:3])
@pytest.mark.parametrize("filtered", [False, True], ids=["full", "galerkin-half"])
def test_stable_deterministic_energy_decay(index, filtered):
    """At the frozen stable step the discrete gradient flow dissipates energy."""
    cls, energy, params = GRADIENT_CASES[index]
    n, h = 16, 0.002
    stepper = cls(
        1,
        VOLUME,
        n,
        h,
        sigma=0,
        dealiasing_fraction=0.5 if filtered else (2.0 if index == 1 else None),
        **params,
    )
    path = jax.jit(spde.stochastic_rollout(stepper, 80, include_init=True))(
        _initial(n), jax.random.key(311001 + index)
    )
    values = np.asarray(jax.jit(jax.vmap(lambda u: energy(stepper, u)))(path))
    maximum_increase = max(0, float(np.max(np.diff(values))))
    relative = maximum_increase / np.max(np.abs(values))
    print(
        f"monotone {LABELS[index]} filtered={filtered}: h={h:g} "
        f"E_initial={values[0]:.8g} "
        f"E_final={values[-1]:.8g} max_relative_increase={relative:.4g}"
    )
    assert relative <= 1e-12 and values[-1] < values[0]


@pytest.mark.parametrize(
    ("cls", "params"),
    [(GRADIENT_CASES[1][0], GRADIENT_CASES[1][2]), *QUADRATIC_CASES[:2]],
)
def test_deterministic_mass_preservation(cls, params):
    n = 16
    stepper = cls(1, VOLUME, n, 0.002, sigma=0, **params)
    u0 = _initial(n)
    trajectory = jax.jit(spde.stochastic_rollout(stepper, 80))(
        u0, jax.random.key(311008)
    )
    error = np.max(
        np.abs(np.asarray(trajectory).mean(axis=(-2, -1)) - float(u0.mean()))
    )
    print(f"mass {cls.__name__}: max_error={error:.4g}")
    assert error <= 1e-13


def _budget_trial(index):
    n, dt, sigma = 15, 0.125 / 64, 0.15
    k = np.fft.rfftfreq(n, d=1 / n)
    k2 = k**2
    mult = np.r_[1.0, np.full(n // 2, 2.0)]
    zero_poly = (0.0,) * 5
    gradient = index < 3
    if gradient:
        cls, _, options = GRADIENT_CASES[index]
        # Upstream Cahn–Hilliard requires an explicit mask. A cutoff
        # beyond the Nyquist index retains the whole grid.
        options = dict(options, dealiasing_fraction=2.0 if index == 1 else None)
        kinetic, potential, mobility, linear = (
            (0.06 * k2, (0.0, 0.0, -0.4, 0.0, 0.2), np.ones_like(k), 0.8 - 0.06 * k2),
            (
                0.2 * 0.025 * k2,
                (0.0, 0.0, -0.1, 0.0, 0.05),
                k2,
                0.2 * k2 * (1 - 0.025 * k2),
            ),
            (
                (1 - k2) ** 2 - 0.7,
                (0.0, 0.0, 0.0, -1 / 3, 0.25),
                np.ones_like(k),
                0.7 - (1 - k2) ** 2,
            ),
        )[index]
    else:
        cls, options = QUADRATIC_CASES[index - 3]
        kinetic, potential, mobility = np.ones_like(k), zero_poly, None
        linear = (
            -0.06 * k2,
            0.08 * k2 - 0.03 * k2**2,
            -0.06 * k2,
            -0.06 * k2 - 0.7j * k,
        )[index - 3]
    weights = (1.0, 4.0) if index == 1 else (1.0, 1.0)
    q = np.zeros_like(k)
    q[1:3] = weights
    noise = Modes([(1,), (2,)], weights=weights)
    models = tuple(
        cls(1, VOLUME, n, factor * dt, sigma=sigma, noise_spectrum=noise, **options)
        for factor in FACTORS
    )
    fine = models[-1]
    draw = jax.vmap(fine.sample_increment)
    drift = tuple(
        jax.vmap(lambda u, model=model: model.step_with_increment(u, jnp.zeros_like(u)))
        for model in models
    )
    propagation = np.exp(dt * linear)
    poisson_rate = n**2 / VOLUME * sigma**2 * q
    normalisation = VOLUME * mult / n**2
    diffusion_trace = 0.5 * np.sum(normalisation * kinetic * poisson_rate)
    point_rate = np.sum(mult * poisson_rate) / n**2

    def spectral_mean(power, multiplier):
        return jnp.sum(power * normalisation * multiplier, axis=(-2, -1))

    def rate(state):
        if gradient:
            u = ex.ifft(state, num_spatial_dims=1, num_points=n)
            first = (
                2 * potential[2] * u + 3 * potential[3] * u**2 + 4 * potential[4] * u**3
            )
            chemical = kinetic * state + ex.fft(first, num_spatial_dims=1)
            deterministic = -spectral_mean(jnp.abs(chemical) ** 2, mobility)
            curvature = (
                2 * potential[2] + 6 * potential[3] * u + 12 * potential[4] * u**2
            )
            return (
                deterministic
                + diffusion_trace
                + 0.5 * VOLUME * point_rate * jnp.mean(curvature, axis=(-2, -1))
            )
        return spectral_mean(jnp.abs(state) ** 2, linear.real) + diffusion_trace

    def energy(state, kick_power):
        energy = 0.5 * spectral_mean(jnp.abs(state) ** 2 + kick_power, kinetic)
        if gradient:
            u = ex.ifft(state, num_spatial_dims=1, num_points=n)
            s2 = np.sum(mult * kick_power) / n**2
            p2 = u**2
            value = potential[2] * (p2 + s2) + potential[3] * (u**3 + 3 * u * s2)
            value += potential[4] * (u**4 + 6 * p2 * s2 + 3 * s2**2)
            energy += VOLUME * jnp.mean(value, axis=(-2, -1))
        return energy

    def convolution_power(h):
        z = 2 * h * linear.real
        return (
            poisson_rate
            * h
            * np.divide(np.expm1(z), z, out=np.ones_like(z), where=z != 0)
        )

    powers = tuple(convolution_power(factor * dt) for factor in FACTORS)
    start = jnp.broadcast_to(ex.fft(_initial(n)), (BATCH, 1, n // 2 + 1))
    zero = jnp.zeros_like(start)

    @jax.jit
    def batch(key):
        def advance(carry, tick):
            key, states, partial, totals = carry
            key, subkey = jax.random.split(key)
            inc = draw(jax.random.split(subkey, BATCH))
            results = []
            for factor, det, power, u, acc, total in zip(
                FACTORS, drift, powers, states, partial, totals, strict=True
            ):
                accumulated = propagation * acc + inc

                def update(args, det=det, power=power, h=factor * dt):
                    u, accumulated, total = args
                    a = det(u)
                    residual = (
                        energy(a, power) - energy(u, np.zeros_like(k)) - h * rate(u)
                    )
                    return a + accumulated, zero, total + residual

                results.append(
                    jax.lax.cond(
                        (tick + 1) % factor == 0,
                        update,
                        lambda values: values,
                        (u, accumulated, total),
                    )
                )
            return (key, *map(tuple, zip(*results, strict=True))), None

        carry = (
            key,
            (start,) * len(FACTORS),
            (zero,) * len(FACTORS),
            (jnp.zeros(BATCH),) * len(FACTORS),
        )
        (_, _, _, totals), _ = jax.lax.scan(advance, carry, jnp.arange(64))
        return jnp.stack(totals, axis=1)

    return batch


@pytest.mark.slow
@pytest.mark.parametrize("index", range(len(LABELS)), ids=LABELS)
def test_conditional_ito_energy_budget(index):
    """Compare E[E(a+O)|u]−E(u) with left-point dissipation and Itô trace.

    For the quartic well, E[(a+O)^4]=a⁴+6a²s²+3s⁴ and the second moment is
    a²+s². Parseval weights give the gradient contribution from the exact
    OU mode powers. For a kinetic multiplier A, its trace is Σ A_k q_k;
    the local trace is the pointwise variance rate times mean F''(u).
    Coupled h-dependent residuals are accumulated on a fixed time interval.
    """
    samples = chunks(_budget_trial(index), PATHS[index], 311300 + index)
    mean = samples.mean(axis=0)
    se = samples.std(axis=0, ddof=1) / np.sqrt(len(samples))
    rse = np.max(se / abs(mean))
    log_h = np.log(FACTORS)
    fit_weights = (log_h - log_h.mean()) / np.sum((log_h - log_h.mean()) ** 2)
    order = np.log(abs(mean)) @ fit_weights
    rng = np.random.default_rng(311400 + index)
    slopes = []
    for _ in range(20):
        selected = samples[rng.integers(len(samples), size=(100, len(samples)))]
        slopes.extend(np.log(abs(selected.mean(axis=1))) @ fit_weights)
    lo, hi = np.quantile(slopes, [0.025, 0.975])
    print(
        f"DIAGNOSTIC {LABELS[index]}: M={len(samples)} residual={mean.tolist()} "
        f"SE={se.tolist()} slope={order:.5f} paired 95%=[{lo:.5f}, {hi:.5f}] "
        f"RSE={rse:.5f}"
    )
    assert lo >= 0.8 and rse <= 0.04
