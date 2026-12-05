"""Deterministic and exact diagonal Itô Cole–Hopf references."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import chi2, norm

from exponax_spde import (
    StochasticAllenCahn,
    StochasticBurgers,
    StochasticKuramotoSivashinsky,
)
from exponax_spde.noise import Modes

L, NU, ETA = 2 * np.pi, 0.2, 0.65
SPACE_GRIDS = (18, 30, 48)
TIME_COUNTS = np.array([16, 32, 64, 128])


def exact_fields(n, t):
    """Differentiate the heat-mode solution without a grid derivative."""
    x = 2 * np.pi * np.arange(n) / n
    a = ETA * np.exp(-NU * t)
    z = 1 + a * np.cos(x)
    h = np.log(z)
    return z, h - h.mean(), 2 * NU * a * np.sin(x) / z


def heat_solver(n, dt):
    return StochasticAllenCahn(
        1,
        L,
        n,
        dt,
        lambda_=0,
        diffusivity=NU,
        sigma=0.0,
        use_taming=False,
        order=2,
    )


def terminal(model, initial, count):
    n = initial.size
    start = jnp.asarray(np.fft.rfft(initial)[None])
    key = jax.random.key(651301)

    @jax.jit
    def run(state):
        state = jax.lax.fori_loop(
            0, count, lambda i, u: model.step_fourier(u, key=key), state
        )
        return jnp.fft.irfft(state, n, axis=-1)[0]

    return np.asarray(run(start))


@pytest.mark.parametrize("n", SPACE_GRIDS)
def test_cole_hopf_exact_heat(n):
    """The constant and cos(x) evolve at eigenvalues 0 and -nu."""
    solver = heat_solver(n, 1 / 16)
    actual = terminal(solver, exact_fields(n, 0)[0], 16)
    target = exact_fields(n, 1)[0]
    error = np.max(np.abs(actual - target)) / np.max(np.abs(target))
    print(f"heat N={n}: max relative error={error:.9g}")
    assert error <= 1e-13


def transformed_error(kind, n, count):
    h = 1 / count
    if kind == "height":
        solver = StochasticKuramotoSivashinsky(
            1,
            L,
            n,
            h,
            second_order_scale=-NU,
            fourth_order_scale=0,
            gradient_norm_scale=-2 * NU,
            sigma=0.0,
            mean_noise=False,
            order=2,
            dealiasing_fraction=2 / 3,
        )
        index = 1
    else:
        solver = StochasticBurgers(
            1,
            L,
            n,
            h,
            diffusivity=NU,
            convection_scale=1,
            conservative=True,
            sigma=0.0,
            mean_noise=False,
            order=2,
            dealiasing_fraction=2 / 3,
        )
        index = 2
    # Project the non-bandlimited start, but compare to the unprojected oracle.
    initial = exact_fields(n, 0)[index]
    cutoff = (2 / 3) * (n // 2) - 1
    projected = np.fft.irfft(
        np.fft.rfft(initial) * (np.arange(n // 2 + 1) <= cutoff), n=n
    )
    actual = terminal(solver, projected, count)
    if kind == "height":
        actual = actual - actual.mean()
    exact = exact_fields(n, 1)[index]
    return np.linalg.norm(actual - exact) / np.linalg.norm(exact)


@pytest.mark.parametrize("kind", ["height", "burgers"])
def test_cole_hopf_time_and_space_refinement(kind):
    """Check centred log Z and -2ν ∂x log Z by separate refinements."""
    temporal = np.asarray([transformed_error(kind, 64, int(m)) for m in TIME_COUNTS])
    spatial = np.asarray([transformed_error(kind, n, 1024) for n in SPACE_GRIDS])
    slope = np.polyfit(-np.log(TIME_COUNTS), np.log(temporal), 1)[0]
    ratios = spatial[1:] / spatial[:-1]
    print(f"{kind}: time relative L2={temporal}, slope={slope:.9g}")
    print(f"{kind}: space relative L2={spatial}, ratios={ratios}")
    assert (np.diff(temporal) < 0).all() and 1.75 <= slope <= 2.25
    assert temporal[-1] <= 1e-5
    assert (ratios <= 0.5).all() and spatial[-1] <= 1e-5


def test_cole_hopf_exact_diagonal_noise_control():
    """DC grid amplitude has variance q₀ h/L in the sigma-free sampler.

    Raw FFT variance N and the sample gain sqrt(q₀ h/dx) give variance
    N q₀ h/dx. Divide by N², with dx=L/N. The exact Ito factor uses
    variance gamma² q₀ T/L and log mean minus half that variance.
    """
    n, dt, q, variance = 32, 1 / 8, 1.7, 2.0
    gamma = np.sqrt(variance * L / q)
    sampler = StochasticAllenCahn(
        1,
        L,
        n,
        dt,
        lambda_=0,
        diffusivity=NU,
        noise_type="multiplicative",
        noise_spectrum=Modes([(0,)], (q,)),
        sigma=gamma,
        mean_noise=True,
        use_taming=False,
        order=2,
    )
    z, h_ref, _ = exact_fields(n, 1)
    heat = jnp.asarray(terminal(heat_solver(n, dt), exact_fields(n, 0)[0], 8))
    wave = 2j * np.pi * np.fft.rfftfreq(n, L / n)
    reference_u = -2 * NU * np.fft.irfft(wave * np.fft.rfft(h_ref), n=n)
    key = jax.random.key(651300)

    def path(i):
        path_key = jax.random.fold_in(key, i)
        keys = jax.vmap(lambda j: jax.random.fold_in(path_key, j))(jnp.arange(8))
        kicks = jax.vmap(sampler.sample_increment)(keys)
        rate = gamma * jnp.sum(kicks[:, 0, 0].real) / n
        noisy = heat * jnp.exp(rate - variance / 2)
        logs = jnp.log(noisy)
        height = logs - jnp.mean(logs)
        velocity = -2 * NU * jnp.fft.irfft(wave * jnp.fft.rfft(height), n=n)
        return noisy, height, velocity, kicks[..., 1:]

    batch = jax.jit(jax.vmap(path))
    size = 4096
    recover = []
    height_error = velocity_error = 0.0
    minimum = float("inf")
    for i in range(0, size, 256):
        noisy, height, velocity, absent = map(np.asarray, batch(jnp.arange(i, i + 256)))
        assert not absent.any()
        assert np.isfinite(noisy).all() and (noisy > 0).all()
        minimum = min(minimum, float(noisy.min()))
        height_error = max(
            height_error, float(np.max(np.abs(height - h_ref)) / np.max(np.abs(h_ref)))
        )
        velocity_error = max(
            velocity_error,
            float(np.max(np.abs(velocity - reference_u)) / np.max(np.abs(reference_u))),
        )
        recover.append(np.log(noisy.mean(axis=-1) / z.mean()))
    factor = np.concatenate(recover)
    centered = factor + variance / 2
    power = centered**2
    mean_z = float(centered.mean() / np.sqrt(variance / size))
    power_z = float((power.mean() / variance - 1) * np.sqrt(size / 2))
    quantile = power.sum() / variance
    mean_p = 2 * norm.sf(abs(mean_z))
    power_p = 2 * min(chi2.cdf(quantile, size), chi2.sf(quantile, size))
    mean_rse = factor.std(ddof=1) / (np.sqrt(size) * abs(factor.mean()))
    power_rse = power.std(ddof=1) / (np.sqrt(size) * power.mean())
    print(
        f"exact multiplicative: paths={size}, min Z={minimum:.9g}, "
        f"height={height_error:.9g}, velocity={velocity_error:.9g}"
    )
    print(f"log factor mean={factor.mean():.9g}, known-mean power={power.mean():.9g}")
    print(f"mean z={mean_z:.9g}, p={mean_p:.9g}, RSE={mean_rse:.9g}")
    print(f"power z={power_z:.9g}, p={power_p:.9g}, RSE={power_rse:.9g}")
    assert max(height_error, velocity_error) <= 1e-12
    assert max(abs(mean_z), abs(power_z)) <= 5 and min(mean_p, power_p) >= 0.005
    assert max(mean_rse, power_rse) <= 0.04
