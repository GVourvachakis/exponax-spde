"""Independent Fourier checks for phase-aware additive convolutions."""

import warnings

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _registry import BATCH
from test_contracts import check_powers, convolution_factor

import exponax_spde as spde

MODEL = spde.StochasticAdvectionDiffusion
VELOCITIES = ((1.0, -0.5), (0.0, 0.5), (0.7, 0.0))


def symbol(d, n, extent, velocity, diffusivity):
    axes = [np.fft.fftfreq(n, d=extent / n)] * (d - 1)
    axes += [np.fft.rfftfreq(n, d=extent / n)]
    k = 2 * np.pi * np.array(np.meshgrid(*axes, indexing="ij"))
    v = np.broadcast_to(velocity, (d,))
    k2 = np.sum(k * k, axis=0)
    return -diffusivity * k2 - 1j * np.einsum("d,d...->...", v, k), k2


def inconsistent_modes(L, n):
    planes = {0, n // 2} if n % 2 == 0 else {0}
    return {
        i
        for i in np.ndindex(L.shape)
        if i[-1] in planes
        and L[i] != L[tuple((-k) % n for k in i[:-1]) + (i[-1],)].conjugate()
    }


@pytest.mark.parametrize("velocity", VELOCITIES)
@pytest.mark.parametrize("n", [8, 9])
def test_exact_unforced_boundary_sets(velocity, n):
    expected_even = (
        {(4, 0)} | {(i, 4) for i in range(8)},
        {(i, 4) for i in range(8)},
        {(4, 0), (4, 4)},
    )
    expected = expected_even[VELOCITIES.index(velocity)] if n % 2 == 0 else set()
    extent = 1.3
    model = MODEL(2, extent, n, 0.02, velocity=jnp.asarray(velocity))
    upstream = ex.stepper.AdvectionDiffusion(
        2,
        extent,
        n,
        0.02,
        velocity=jnp.asarray(velocity),
    )
    derivative = ex.spectral.build_derivative_operator(2, extent, n)
    oracle = inconsistent_modes(
        np.asarray(upstream._build_linear_operator(derivative))[0], n
    )
    np.testing.assert_array_equal(
        model._linear_symbol, upstream._build_linear_operator(derivative)
    )
    inc = jax.vmap(model.sample_increment)(jax.random.split(jax.random.key(263250), 4))
    measured = set(map(tuple, np.argwhere(np.all(np.asarray(inc)[:, 0] == 0, axis=0))))
    print(f"N={n} v={velocity}: oracle={sorted(oracle)} measured={sorted(measured)}")
    assert oracle == expected == measured
    if n % 2:
        no_dc = MODEL(2, extent, n, 0.02, velocity=velocity, mean_noise=False)
        inc = np.asarray(no_dc.sample_increment(jax.random.key(263251)))[0]
        assert set(map(tuple, np.argwhere(inc == 0))) == {(0, 0)}


@pytest.mark.parametrize(("d", "n"), [(1, 8), (1, 9), (2, 8), (2, 9)])
def test_upstream_bit_exact_and_odd_grid_rollouts(d, n):
    velocity = 0.7 if d == 1 else jnp.asarray([1.0, -0.5])
    args = (d, 1.3, n, 0.015)
    u = jnp.linspace(-0.3, 0.7, n**d).reshape((1,) + (n,) * d)
    u_hat = ex.fft(u)
    k = jax.random.key(263252)
    deterministic = MODEL(*args, velocity=velocity, sigma=0)
    upstream = ex.stepper.AdvectionDiffusion(*args, velocity=velocity)
    for a, b in (
        (deterministic(u, key=k), upstream(u)),
        (deterministic.step_fourier(u_hat, key=k), upstream.step_fourier(u_hat)),
    ):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    if n % 2:
        stochastic = MODEL(*args, velocity=velocity)
        keys = jax.random.split(k, 12)

        def trajectory(initial, stepper):
            def step(state, key):
                state = stepper(state, key=key)
                return state, state

            return jax.lax.scan(step, initial, keys)[1]

        physical = trajectory(u, stochastic)
        freq = trajectory(u_hat, stochastic.step_fourier)
        inverted = jax.vmap(lambda x: ex.ifft(x, num_points=n))(freq)
        err = np.max(np.abs(np.asarray(physical - inverted)))
        print(f"{d}D N={n}: physical/Fourier rollout max error={err:.8g}")
        assert err <= 1e-13


@pytest.mark.parametrize(("d", "n"), [(1, 8), (1, 9), (2, 8), (2, 9)])
def test_complex_phase_coarsening_and_exact_path(d, n):
    extent, h, r, nu = 1.3, 0.014, 4, 0.05
    velocity = 0.7 if d == 1 else (1.0, -0.5)
    args = (d, extent, n)
    opts = dict(velocity=velocity, diffusivity=nu, sigma=0.3)
    fine = MODEL(*args, h, **opts)
    coarse = MODEL(*args, r * h, **opts)
    u0 = ex.fft(jnp.linspace(-0.3, 0.7, n**d).reshape((1,) + (n,) * d))
    increments = jax.vmap(fine.sample_increment)(
        jax.random.split(jax.random.key(263254), r)
    )
    L, _ = symbol(d, n, extent, velocity, nu)
    truth = sum(
        np.exp((r - 1 - i) * h * L) * inc
        for i, inc in enumerate(np.asarray(increments))
    )
    got = fine.coarsen_increments(increments)
    np.testing.assert_allclose(got, truth, rtol=1e-12, atol=1e-14)

    def step(u, inc):
        return fine.step_with_increment(u, inc), None

    terminal, _ = jax.lax.scan(step, u0, increments)
    combined = coarse.step_with_increment(u0, got)
    error = np.max(np.abs(np.asarray(terminal - combined))) / np.max(
        np.abs(np.asarray(terminal))
    )
    print(f"{d}D N={n}: coupled phase-path relative error={error:.8g}")
    assert error <= 1e-13


@pytest.mark.parametrize("index", range(4))
@pytest.mark.parametrize("steps", [1, 12])
def test_exact_complex_ou_power(index, steps):
    """Real damping sets the covariance of Fourier-normalised circular draws."""
    d, n = ((1, 8), (1, 9), (2, 8), (2, 9))[index]
    extent, h, nu, sigma, alpha = 1.3, 0.02, 0.05, 0.35, 0.5
    velocity = 0.7 if d == 1 else (1.0, -0.5)
    model = MODEL(
        d,
        extent,
        n,
        h,
        velocity=velocity,
        diffusivity=nu,
        sigma=sigma,
        noise_alpha=alpha,
    )
    L, k2 = symbol(d, n, extent, velocity, nu)
    q = (1 + k2) ** (-alpha)
    for mode in inconsistent_modes(L, n):
        q[mode] = 0
    target = (
        n**d * sigma**2 * q * convolution_factor(L.real, steps * h) / (extent / n) ** d
    )
    zero = jnp.zeros((1, *L.shape), dtype=jnp.complex128)

    def one(key):
        def step(u, k):
            return model.step_fourier(u, key=k), None

        last, _ = jax.lax.scan(step, zero, jax.random.split(key, steps))
        return jnp.abs(last[0].ravel()) ** 2

    @jax.jit
    def batch(key):
        return jax.vmap(one)(jax.random.split(key, BATCH))

    check_powers(60 + 2 * index + int(steps > 1), batch, target.ravel())


def test_mean_mode_policy():
    n, extent, h, steps, sigma = 9, 1.3, 0.02, 12, 0.35
    u0 = jnp.linspace(-0.2, 0.8, n * n).reshape(1, n, n)
    no_dc = MODEL(2, extent, n, h, sigma=sigma, mean_noise=False)
    keys = jax.random.split(jax.random.key(263255), steps)
    run = jax.jit(spde.stochastic_rollout(no_dc, num_steps=steps))
    states = np.asarray(run(u0, keys[0]))
    assert np.max(np.abs(states.mean(axis=(-1, -2)) - np.asarray(u0).mean())) <= 1e-13
    force_dc = MODEL(2, extent, n, h, sigma=sigma)
    hat = ex.fft(u0)

    def one(key):
        def step(u, k):
            return force_dc.step_fourier(u, key=k), None

        last, _ = jax.lax.scan(step, hat, jax.random.split(key, steps))
        return ((last[0, 0, 0] - hat[0, 0, 0]).real / n**2) ** 2

    @jax.jit
    def batch(key):
        return jax.vmap(one)(jax.random.split(key, BATCH))

    mean, se = check_powers(68, batch, np.asarray(sigma**2 * h * steps / extent**2))
    print(f"forced 2-D DC mean variance={mean[0]:.8g} ±{se[0]:.5g}")


def test_complex_inputs_warning_and_real_path_dtype():
    for bad in ((1.0,), (1.0, np.inf), np.nan, 1.0j):
        with pytest.raises(ValueError, match="finite real"):
            MODEL(2, 1.3, 8, 0.01, velocity=bad)
    for bad in (0, -1, [0.01, 0.02]):
        with pytest.raises(ValueError, match="positive scalar"):
            MODEL(2, 1.3, 8, 0.01, diffusivity=bad)
    with pytest.warns(
        spde.NoiseRegularityWarning, match="continuum point variance"
    ) as warning:
        model = MODEL(2, 1.3, 8, 0.01, noise_alpha=0)
    assert warning[0].filename == __file__
    assert jnp.iscomplexobj(model._propagator)
    shapes = (
        spde.StochasticAllenCahn,
        spde.StochasticDiffusion,
        spde.StochasticBurgers,
        spde.StochasticKuramotoSivashinsky,
        spde.StochasticKuramotoSivashinskyConservative,
    )
    for cls in shapes:
        solver = cls(1, 1.3, 8, 0.01)
        assert jnp.isrealobj(solver._linear_symbol)
        assert jnp.isrealobj(solver._propagator)
    with warnings.catch_warnings():
        warnings.simplefilter("error", spde.NoiseRegularityWarning)
        MODEL(1, 1.3, 8, 0.01, noise_alpha=0)
        MODEL(2, 1.3, 8, 0.01, noise_alpha=0, sigma=0)
