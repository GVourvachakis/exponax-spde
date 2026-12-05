"""Public adaptive rollout checks against independently stepped fixed paths."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from exponax import fft, ifft

from exponax_spde import StochasticAllenCahn, StochasticDiffusion, bounded
from exponax_spde.experimental import AdaptiveRolloutResult, adaptive_rollout
from exponax_spde.noise import Modes

N = 16


def model(d=1, **options):
    dt = options.pop("dt", 0.125)
    defaults = dict(
        sigma=0.35, use_taming=False, dealiasing_fraction=0.5, noise_alpha=3, order=1
    )
    return StochasticAllenCahn(d, 2 * np.pi, N, dt, **(defaults | options))


def start(d):
    u = 1.5 + 0.1 * jnp.cos(2 * jnp.pi * jnp.arange(N) / N)
    return u[None] if d == 1 else jnp.broadcast_to(u[None, :, None], (1, N, N))


def assert_same(x, y):
    for a, b in zip(jax.tree.leaves(x), jax.tree.leaves(y), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("noise", ["additive", "multiplicative"])
@pytest.mark.parametrize("level", range(6))
def test_adaptive_fixed_width_path_is_bitwise_equal(d, noise, level):
    """The one-width ladder uses the fixed ETDRK1 kick and drift at each width."""
    u0 = start(d)
    key = jax.random.fold_in(jax.random.key(602100), d)
    h = 0.125 / 2**level
    fixed = model(d, dt=h, noise_type=noise)
    fixed_times = (h, 2 * h, 3 * h)

    @jax.jit
    def exact_fixed(u, key):
        def step(u_hat, i):
            kick = fixed.sample_increment(jax.random.fold_in(key, i))
            u_hat = fixed.step_with_increment(u_hat, kick)
            return u_hat, u_hat

        hat = jax.lax.scan(step, fft(u, num_spatial_dims=d), jnp.arange(3))[1]
        return jax.vmap(lambda x: ifft(x, num_spatial_dims=d, num_points=N))(hat)

    @jax.jit
    def run(u, key):
        return adaptive_rollout(
            fixed, u, fixed_times, key, delta=100.0, h_max=h, levels=1
        )

    actual = run(u0, key)
    assert not actual.failed
    assert actual.backstops == 0
    assert actual.t_reached == 3 * h
    np.testing.assert_array_equal(np.asarray(actual.steps_per_level), [3])
    np.testing.assert_array_equal(
        np.asarray(actual.states), np.asarray(exact_fixed(u0, key))
    )


@pytest.mark.parametrize("noise", ["additive", "multiplicative"])
def test_adaptive_vmap_reproducibility_and_key_dependence(noise):
    stepper = model(noise_type=noise)
    u = start(1)

    @jax.jit
    def run(u, key):
        return adaptive_rollout(
            stepper, u, (0.25, 0.5), key, delta=0.25, h_max=0.125, levels=6
        )

    keys = jax.random.split(jax.random.key(602101), 3)
    starts = jnp.stack((u, u, 2 * u))
    batched = jax.jit(jax.vmap(run))(starts, keys)
    for i, (state, key) in enumerate(zip(starts, keys, strict=True)):
        assert_same(jax.tree.map(lambda x, i=i: x[i], batched), run(state, key))
    assert_same(run(u, keys[0]), run(u, keys[0]))
    assert not np.array_equal(
        np.asarray(batched.states[0]), np.asarray(batched.states[1])
    )


@pytest.mark.parametrize(
    "times,levels,match",
    [
        ((0.125, 0.0), 6, "t_out"),
        ((0.125, 0.1875), 6, "t_out"),
        ((0.0,), 6, "t_out"),
        ((), 6, "t_out"),
        ((0.125,), 0, "levels"),
    ],
)
def test_adaptive_rejects_bad_schedule(times, levels, match):
    with pytest.raises(ValueError, match=match):
        adaptive_rollout(
            model(),
            start(1),
            times,
            jax.random.key(602102),
            delta=0.25,
            h_max=0.125,
            levels=levels,
        )


@pytest.mark.parametrize(
    "make,match",
    [
        (lambda: model(order=2), "order"),
        (lambda: model(d=3), "num_spatial_dims"),
        (lambda: model(dealiasing_fraction=2 / 3), "dealiasing_fraction"),
        (lambda: model(use_taming=True), "use_taming"),
        (lambda: model(noise_type="multiplicative", use_milstein=True), "use_milstein"),
        (lambda: model(noise_spectrum=Modes([(0,)])), "noise_spectrum"),
        (lambda: model(noise_symmetry="even"), "noise_symmetry"),
        (lambda: model(scheme="lie"), "scheme"),
        (lambda: model(order=2, scheme="etdrk_taylor"), "scheme"),
        (lambda: model(noise_type="multiplicative", scheme="ewp"), "scheme"),
        (lambda: model(noise_type="multiplicative", scheme="erkm15"), "scheme"),
        (lambda: StochasticDiffusion(1, 2 * np.pi, N, 0.125), "StochasticAllenCahn"),
        (lambda: bounded.StochasticAllenCahn(1, 2 * np.pi, N, 0.125), "periodic"),
    ],
)
def test_adaptive_rejects_out_of_scope_options(make, match):
    with pytest.raises(ValueError, match=match):
        adaptive_rollout(
            make(),
            start(1),
            (0.125,),
            jax.random.key(602103),
            delta=0.25,
            h_max=0.125,
            levels=6,
        )


def test_adaptive_failure_masks_nonfinite_lane_without_advancing_time():
    stepper = model(sigma=0.0)
    key = jax.random.key(602104)

    def run(u):
        return adaptive_rollout(
            stepper, u, (0.125, 0.25), key, delta=0.25, h_max=0.125, levels=6
        )

    result = jax.jit(jax.vmap(run))(jnp.stack((start(1), 1e110 * start(1))))
    assert isinstance(result, AdaptiveRolloutResult)
    np.testing.assert_array_equal(np.asarray(result.failed), [False, True])
    np.testing.assert_array_equal(np.asarray(result.t_reached), [0.25, 0.0])
    assert np.isfinite(np.asarray(result.states[0])).all()
    assert np.isnan(np.asarray(result.states[1])).all()
    assert not np.any(np.asarray(result.steps_per_level[1]))
