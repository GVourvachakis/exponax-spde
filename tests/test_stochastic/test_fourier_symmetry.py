"""Fourier states of real fields keep their conjugate symmetry in long loops."""

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exponax_spde import richardson_weak_extrapolation
from exponax_spde._increments import _keep_real_field
from exponax_spde._mlmc import _path_kernel
from exponax_spde.experimental import adaptive_rollout
from exponax_spde.stepper import StochasticAllenCahn

N, LENGTH, RATE = 24, 2 * np.pi, 8.0
# Round-off in the unstable mode k = (1, 0) grows by exp(7 T), and it reaches the
# field once that factor passes 1 / eps**2.
H, STEPS = 0.03125, 400
GRID = jnp.arange(N) * LENGTH / N
U0 = (0.5 * jnp.sin(GRID)[:, None] * jnp.cos(2 * GRID) + 0.8)[None]


def allen_cahn(h, order=2):
    return StochasticAllenCahn(
        2,
        LENGTH,
        N,
        h,
        diffusivity=1.0,
        lambda_=RATE,
        sigma=0.05,
        noise_alpha=2.0,
        order=order,
        dealiasing_fraction=0.5,
        use_taming=False,
    )


@pytest.mark.parametrize("n", [8, 9])
@pytest.mark.parametrize("d", [2, 3])
def test_projection_matches_a_round_trip_through_physical_space(d, n):
    shape = (2,) + (n,) * (d - 1) + (n // 2 + 1,)
    parts = jax.random.normal(jax.random.key(1), (2, *shape))
    raw = parts[0] + 1j * parts[1]
    expected = ex.fft(
        ex.ifft(raw, num_spatial_dims=d, num_points=n), num_spatial_dims=d
    )
    actual = _keep_real_field(raw, d, n)
    tolerance = 50 * jnp.finfo(actual.real.dtype).eps
    assert jnp.linalg.norm(raw - expected) > 0.1 * jnp.linalg.norm(raw)
    assert jnp.linalg.norm(actual - expected) < tolerance * jnp.linalg.norm(raw)


def test_projection_leaves_one_dimensional_states_alone():
    state = jnp.arange(5) + 1j
    assert _keep_real_field(state, 1, 8) is state


def test_projection_keeps_the_largest_finite_values():
    state = jnp.zeros((1, 8, 5)) + 0j
    state = state.at[0, 0, jnp.array([0, 4])].set(jnp.finfo(U0.dtype).max)
    assert jnp.array_equal(_keep_real_field(state, 2, 8), state)


def test_coupled_extrapolation_matches_physical_space_stepping():
    coarse, fine = allen_cahn(2 * H), allen_cahn(H)
    key = jax.random.key(2)
    result = richardson_weak_extrapolation(
        coarse, fine, U0, STEPS // 2, key, num_samples=2, coupled=True
    )

    def path(rng):
        def step(carry, _):
            u, v, rng = carry
            rng, first = jax.random.split(rng)
            rng, second = jax.random.split(rng)
            kicks = [fine.sample_increment(k) for k in (first, second)]
            joined = fine.coarsen_increments(jnp.stack(kicks))
            u = advance(coarse, u, joined)
            for kick in kicks:
                v = advance(fine, v, kick)
            return (u, v, rng), None

        return jax.lax.scan(step, (U0, U0, rng), None, length=STEPS // 2)[0][:2]

    expected = jax.jit(jax.vmap(path))(jax.random.split(key, 2))
    tolerance = 1e5 * jnp.finfo(U0.dtype).eps
    for name, fields in zip(("mean_coarse", "mean_fine"), expected, strict=True):
        assert jnp.max(jnp.abs(result[name] - fields.mean(0))) < tolerance


def advance(stepper, u, kick):
    u_hat = stepper.step_with_increment(ex.fft(u, num_spatial_dims=2), kick)
    return ex.ifft(u_hat, num_spatial_dims=2, num_points=N)


@pytest.mark.parametrize("paired", [False, True])
def test_multilevel_paths_stay_bounded(paired):
    kernel = _path_kernel(
        allen_cahn, lambda _: U0, lambda u: jnp.mean(u**2), H, STEPS, paired
    )
    values = kernel(jax.random.key(3), jnp.arange(2, dtype=jnp.uint32))
    # The wells are at +1 and -1. A pair returns its correction and both payoffs.
    correction, *payoffs = values if paired else (jnp.zeros(2), values)
    assert jnp.all(jnp.abs(correction) < 0.2)
    assert jnp.all(jnp.abs(jnp.asarray(payoffs) - 1) < 0.2)


def test_adaptive_paths_stay_bounded():
    result = adaptive_rollout(
        allen_cahn(H, order=1),
        U0,
        (12.5,),
        jax.random.key(4),
        delta=0.05,
        h_max=0.0625,
        levels=3,
    )
    assert jnp.abs(jnp.mean(result.states[-1] ** 2) - 1) < 0.2
