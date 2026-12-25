"""Contract checks for the experimental Oregonator split scheme."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from exponax import fft, ifft

import exponax_spde as spde


def _model(dt=0.001, **options):
    return spde.StochasticOregonator(1, 2 * np.pi, 16, dt, scheme="strang", **options)


def test_split_step_replays_the_diffusion_kick():
    model = _model()
    u = jnp.full((2, 16), model.equilibrium[0])
    key = jax.random.key(192001)

    @jax.jit
    def advance(u, key):
        kick = model.sample_increment(key)
        replayed = model.step_with_increment(fft(u, num_spatial_dims=1), kick)
        return model.step(u, key=key), ifft(replayed, num_spatial_dims=1, num_points=16)

    state, replayed = advance(u, key)
    np.testing.assert_array_equal(np.asarray(state), np.asarray(replayed))


def test_split_step_matches_independent_supplied_increment_reference():
    """Solve both ROS2 stages directly at each point around the raw FFT kick."""
    dt, epsilon, f, q, phi = 0.01, 0.05, 1.4, 0.002, 0.003
    counts, diffusion = 4, np.array([1.0, 0.6])
    model = _model(
        dt,
        epsilon=epsilon,
        f=f,
        q=q,
        phi=phi,
        diffusivity=tuple(diffusion),
        reaction_substeps=counts,
    )
    x = 2 * np.pi * np.arange(16) / 16
    state = np.array([0.13 + 0.02 * np.cos(x), 0.08 + 0.01 * np.sin(x)])
    kick = np.fft.rfft(np.array([0.002 * np.sin(2 * x), 0.001 * np.cos(3 * x)]))
    tau = dt / (2 * counts)
    gamma = 1 + 1 / np.sqrt(2)

    def rhs(y):
        u, v = y
        return np.array(
            [(u * (1 - u) - (f * v + phi) * (u - q) / (u + q)) / epsilon, u - v]
        )

    def half_step(y):
        result = []
        for value in y.T:
            for _ in range(counts):
                u, v = value
                jac = np.array(
                    [
                        [
                            (1 - 2 * u - 2 * q * (f * v + phi) / (u + q) ** 2)
                            / epsilon,
                            -f * (u - q) / (epsilon * (u + q)),
                        ],
                        [1, -1],
                    ]
                )
                stage = np.eye(2) - gamma * tau * jac
                k1 = np.linalg.solve(stage, rhs(value))
                k2 = np.linalg.solve(stage, rhs(value + tau * k1) - 2 * k1)
                value = value + tau * (1.5 * k1 + 0.5 * k2)
            result.append(value)
        return np.asarray(result).T

    # L = 2π gives integer k. A raw FFT kick needs no dx or N factor.
    decay = np.exp(-dt * diffusion[:, None] * np.arange(9) ** 2)
    middle = np.fft.irfft(decay * np.fft.rfft(half_step(state)) + kick, n=16)
    expected = half_step(middle)
    result = jax.jit(lambda u, kick: model.step_with_increment(u, kick))(
        jnp.asarray(np.fft.rfft(state)), jnp.asarray(kick)
    )
    actual = np.asarray(ifft(result, num_spatial_dims=1, num_points=16))
    assert np.max(np.abs(actual - expected)) <= (
        32 * np.finfo(actual.dtype).eps * np.max(np.abs(expected))
    )


def test_split_step_size_gradient_with_unforced_mean():
    u = jnp.full((2, 16), 0.1)
    key = jax.random.key(192001)

    def terminal_norm(dt):
        model = _model(dt, reaction_substeps=4, sigma=(0.002, 0.001))
        return jnp.sum(model.step(u, key=key) ** 2)

    derivative = jax.jit(jax.grad(terminal_norm))(0.001)
    assert np.isfinite(np.asarray(derivative))


def test_split_pole_check_applies_after_the_supplied_kick():
    model = _model(sigma=(0, 0))
    u = jnp.full((2, 16), model.equilibrium[0])
    state = fft(u, num_spatial_dims=1)
    kick = jnp.zeros_like(state).at[0, 0].set(-16 * (model.equilibrium[0] + 0.003))
    actual = jax.jit(lambda u, kick: model.step_with_increment(u, kick))(state, kick)
    assert np.isnan(np.asarray(actual)).all()


def test_split_requires_explicit_substeps_for_traced_parameters():
    u = jnp.full((2, 16), 0.01)
    key = jax.random.key(192002)

    @jax.jit
    def default(dt):
        return _model(dt, sigma=(0, 0)).step(u, key=key)

    @jax.jit
    def explicit(dt, epsilon, q):
        return _model(dt, epsilon=epsilon, q=q, reaction_substeps=4, sigma=(0, 0)).step(
            u, key=key
        )

    with pytest.raises(ValueError, match="explicit reaction_substeps"):
        default(0.001)
    assert np.isfinite(np.asarray(explicit(0.001, 0.05, 0.002))).all()


@pytest.mark.parametrize(
    ("arguments", "reason"),
    [
        ({"order": 4}, "order=2"),
        ({"dealiasing_fraction": 2 / 3}, "dealiasing_fraction"),
        ({"reaction_substeps": 0}, "positive integer"),
        ({"reaction_substeps": 1.5}, "positive integer"),
    ],
)
def test_split_rejects_unregistered_options(arguments, reason):
    with pytest.raises(ValueError, match=reason):
        _model(**arguments)
