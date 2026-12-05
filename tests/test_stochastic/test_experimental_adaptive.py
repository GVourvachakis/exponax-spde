"""Public adaptive rollout checks against independently stepped fixed paths."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from exponax import fft, ifft

from exponax_spde import StochasticAllenCahn, StochasticDiffusion, bounded
from exponax_spde._adaptive import _adaptive_rollout
from exponax_spde.experimental import AdaptiveRolloutResult, adaptive_rollout
from exponax_spde.noise import Modes
from validation._adaptive import initial
from validation._adaptive import stepper as validation_stepper
from validation._adaptive_direct import apply_direct, coefficient_map
from validation._adaptive_gather import drift_and_choice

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


def state_errors(x, y):
    a, b = np.asarray(x), np.asarray(y)
    axes = tuple(range(1, a.ndim))
    diff = np.max(np.abs(a - b), axis=axes)
    scale = np.max(np.abs(b), axis=axes)
    return diff, scale


def assert_parity(actual, ref, trace, ref_trace):
    np.testing.assert_array_equal(np.asarray(trace), np.asarray(ref_trace))
    assert_same(actual[1:], ref[1:])
    diff, scale = state_errors(actual.states, ref.states)
    print(
        dict(
            width_ticks=np.asarray(trace).tolist(),
            absolute=diff.tolist(),
            scale=scale.tolist(),
        )
    )
    assert np.all(diff <= 1e-13 * scale)


@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("noise", ["additive", "multiplicative"])
@pytest.mark.parametrize("level", range(6))
def test_adaptive_fixed_width_parity(d, noise, level):
    """The one-width ladder uses the fixed ETDRK1 kick and drift at each width."""
    u0 = start(d)
    key = jax.random.fold_in(jax.random.key(622100), d)
    key = jax.random.fold_in(key, int(noise == "multiplicative"))
    key = jax.random.fold_in(key, level)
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
    traced, trace = jax.jit(
        lambda u, k: _adaptive_rollout(
            fixed, u, fixed_times, k, 100.0, h, 1, trace=True
        )
    )(u0, key)
    ref = AdaptiveRolloutResult(exact_fixed(u0, key), jnp.array([3]), 0, False, 3 * h)
    fixed_trace = np.ones(3, dtype=int)
    assert_parity(actual, ref, trace, fixed_trace)
    assert_parity(traced, ref, trace, fixed_trace)


@pytest.mark.parametrize("noise", ["additive", "multiplicative"])
def test_adaptive_vmap_reproducibility_and_key_dependence(noise):
    stepper = model(noise_type=noise)
    u = start(1)

    @jax.jit
    def run(u, key):
        return adaptive_rollout(
            stepper, u, (0.25, 0.5), key, delta=0.25, h_max=0.125, levels=6
        )

    @jax.jit
    def traced(u, key):
        return _adaptive_rollout(
            stepper, u, (0.25, 0.5), key, 0.25, 0.125, 6, trace=True
        )

    base_key = jax.random.fold_in(
        jax.random.key(622101), int(noise == "multiplicative")
    )
    keys = jax.random.split(base_key, 3)
    starts = jnp.stack((u, u, 2 * u))
    batched = jax.jit(jax.vmap(run))(starts, keys)
    traced_batches, traces = jax.jit(jax.vmap(traced))(starts, keys)
    for i, (state, key) in enumerate(zip(starts, keys, strict=True)):
        one, trace = traced(state, key)
        public_lane = jax.tree.map(lambda x, i=i: x[i], batched)
        traced_lane = jax.tree.map(lambda x, i=i: x[i], traced_batches)
        assert_parity(public_lane, run(state, key), traces[i], trace)
        assert_parity(traced_lane, one, traces[i], trace)
    assert_same(run(u, keys[0]), run(u, keys[0]))
    assert not np.array_equal(
        np.asarray(batched.states[0]), np.asarray(batched.states[1])
    )


@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("noise", ["additive", "multiplicative"])
def test_adaptive_supplied_step_parity_in_one_computation(d, noise):
    state = initial(False, d, N)
    at = coefficient_map(noise, False, d, N, computed=False)
    key = jax.random.fold_in(jax.random.key(622105), d)
    key = jax.random.fold_in(key, int(noise == "multiplicative"))
    for level in range(6):
        model = validation_stepper(noise, False, 0.125 / 2**level, d=d, n=N)
        coefficient = at(level)

        @jax.jit
        def both(u_hat, increment):
            _, _, p, f = drift_and_choice(u_hat, 0, 0, d, N, False)
            actual = apply_direct(
                u_hat,
                increment,
                coefficient,  # noqa: B023
                False,
                p,
                f,
                d,
                N,
                noise,  # noqa: B023
            )
            return actual, model.step_with_increment(u_hat, increment)  # noqa: B023

        increment = model.sample_increment(jax.random.fold_in(key, level))
        actual, expected = both(state, increment)
        actual, expected = np.asarray(actual), np.asarray(expected)
        delta = float(np.max(np.abs(actual - expected)))
        scale = float(np.max(np.abs(expected)))
        print(dict(level=level, max_abs=delta, scale=scale))
        if noise == "additive":
            np.testing.assert_array_equal(actual, expected)
        else:
            assert delta <= 1e-13 * scale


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
            jax.random.key(622102),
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
            jax.random.key(622103),
            delta=0.25,
            h_max=0.125,
            levels=6,
        )


def test_adaptive_failure_masks_nonfinite_lane_without_advancing_time():
    stepper = model(sigma=0.0)
    key = jax.random.key(622104)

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
