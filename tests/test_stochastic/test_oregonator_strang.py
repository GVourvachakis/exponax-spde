"""Contract checks for the experimental Oregonator split scheme."""

from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from exponax import fft, ifft

import exponax_spde as spde
from exponax_spde.stepper._oregonator import _reaction_substep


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
    """Solve the production-loss stages at each point around the raw FFT kick."""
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

    def rates(y):
        u, v = y
        g = (f * v + phi) / (u + q)
        gain = np.array([(u + q * g) / epsilon, u])
        return gain, np.array([(u + g) / epsilon, np.ones_like(v)])

    def alpha(z):
        r = 1 / z
        top = 180 * r**3 + 60 * r**2 + 11 * r + 1
        return top / (360 * r**3 + 60 * r**2 + 12 * r + 1)

    def half_step(y):
        for _ in range(counts):
            gain, loss = rates(y)
            z = tau * loss
            predicted = (y * (1 + (alpha(z) - 1) * z) + tau * gain) / (1 + alpha(z) * z)
            next_gain, next_loss = rates(predicted)
            z = tau * (loss + next_loss) / 2
            gain = alpha(z) * next_gain + (1 - alpha(z)) * gain
            y = (y * (1 + (alpha(z) - 1) * z) + tau * gain) / (1 + alpha(z) * z)
        return y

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


@pytest.mark.parametrize("ratio", [0.03, 1.0, 100.0])
def test_reaction_keeps_concentrations_non_negative(ratio):
    """The collapse behind a wave cannot carry u to the pole at any substep."""
    epsilon, q = 0.05, 2e-4
    u, v = np.meshgrid([0.0, 1e-6, 1e-3, 0.1, 1.0], [0.0, 1e-3, 0.1, 0.5])
    state = jnp.asarray(np.stack([u.ravel(), v.ravel()]))
    for _ in range(50):
        state = _reaction_substep(state, ratio * epsilon, epsilon, 2.5, q, 0.0)
        assert np.min(np.asarray(state)) >= 0


@pytest.mark.parametrize(
    ("activator", "inhibitor"),
    [(0.8, 1), (1e2, 1), (1e4, 1), (1e6, 1), (0.1, -1.3097)],
)
def test_reaction_matches_exact_arithmetic(activator, inhibitor):
    """Evaluate Eqs. (31)-(34) and (39) of Mott et al. (2000) in rationals.

    A form that subtracts loss times value loses all digits of the activator
    once the loss exceeds the inverse substep by the inverse precision. In the
    last case noise made v negative and loss times substep is close to -1.
    """
    dtype = jnp.asarray(1.0).dtype
    values = [
        jnp.asarray(c, dtype)
        for c in (activator, inhibitor, 0.05 / 32, 0.05, 2.5, 2e-3)
    ]
    u, v, tau, epsilon, f, q = [Fraction(float(c)) for c in values]

    def alpha(z):
        return (180 + z * (60 + z * (11 + z))) / (360 + z * (60 + z * (12 + z)))

    def advance(y, gain, loss):
        return y + tau * (gain - loss * y) / (1 + alpha(tau * loss) * tau * loss)

    def rates(a, b):
        g = f * b / (a + q)
        return (a + q * g) / epsilon, (a + g) / epsilon

    gain, loss = rates(u, v)
    first = advance(u, gain, loss)
    next_gain, next_loss = rates(first, advance(v, u, Fraction(1)))
    loss = (loss + next_loss) / 2
    weight = alpha(tau * loss)
    expected = advance(u, weight * next_gain + (1 - weight) * gain, loss)
    state = np.asarray(_reaction_substep(jnp.stack(values[:2]), *values[2:], 0.0))
    error = abs(Fraction(float(state[0])) - expected) / abs(expected)
    assert float(error) <= 1e3 * np.finfo(state.dtype).eps


@pytest.mark.parametrize("activator", [1e8, 1e12, 1e16])
def test_reaction_stays_finite_and_non_negative_at_extreme_concentrations(activator):
    state = jnp.asarray([[activator], [1.0]])
    state = np.asarray(_reaction_substep(state, 0.05 / 32, 0.05, 2.5, 2e-3, 0.0))
    assert np.isfinite(state).all() and (state >= 0).all()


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
