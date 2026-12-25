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
