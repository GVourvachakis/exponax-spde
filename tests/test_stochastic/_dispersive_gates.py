"""Independent normalisations for the registered periodic dispersive gates."""

import jax
import jax.numpy as jnp
import numpy as np


def relative_error(value, reference):
    return float(np.linalg.norm(value - reference) / np.linalg.norm(reference))


def physical_path(model, initial, kicks):
    """Evolve without calling the random sampler."""
    coeff = jnp.fft.rfft(jnp.asarray(initial)[None])
    zero = jnp.zeros_like(coeff)

    @jax.jit
    def advance(coeff, kicks):
        def step(u, kick):
            drift = model.step_with_increment(u, zero)
            updated = model.step_with_increment(u, kick)
            return updated, (drift, updated)

        return jax.lax.scan(step, coeff, kicks)

    final, (drift, states) = advance(coeff, jnp.fft.rfft(jnp.asarray(kicks)[:, None]))
    n = initial.size
    return tuple(
        np.fft.irfft(np.asarray(value), n=n) for value in (final, drift, states)
    )


def energy_balance(model, initial, h, regularization):
    """Use physical quadrature and an independent spectral derivative."""
    n = initial.size
    length = model.domain_extent
    angles = 2 * np.pi * np.arange(n) / n
    power = np.array([1.0, 0.25])
    modes = np.array([1, 2])
    phases = 2 * np.pi * np.arange(1, round(0.4 / h) + 1)[:, None] * modes / np.sqrt(5)
    kicks = np.cos(modes[:, None] * angles - phases[..., None])
    # Each real sine or cosine mode has norm one after sqrt(2/L).
    kicks = (kicks * np.sqrt(4 * h * 0.3**2 * power / length)[None, :, None]).sum(
        axis=1
    )
    _, drift, states = physical_path(model, initial, kicks)
    drift, states = drift[:, 0], states[:, 0]
    prior = np.vstack((initial, states[:-1]))
    k = 2 * np.pi * np.fft.fftfreq(n, d=length / n)

    def derivative(u):
        return np.fft.ifft(1j * k * np.fft.fft(u)).real

    def inner(u, v):
        return length * (u * v + regularization * derivative(u) * derivative(v)).mean(
            axis=-1
        )

    closure = inner(states, states) - (
        inner(drift, drift) + 2 * inner(drift, kicks) + inner(kicks, kicks)
    )
    defect = (inner(drift, drift) - inner(prior, prior)).sum()
    # Both orthonormal real harmonics of each positive index are forced.
    injection = (
        0.4
        * 0.3**2
        * 2
        * np.sum((1 + regularization * (2 * np.pi * modes / length) ** 2) * power)
    )
    return np.max(np.abs(closure)) / np.max(inner(states, states)), defect / injection


def covariance_from_unit_normals(model, steps, monkeypatch):
    """Run the actual kick map on unit inputs without consuming a key."""
    n = model.num_points

    kicks = []
    with monkeypatch.context() as patch:
        for unit in jnp.eye(n)[:, None, :]:
            patch.setattr(jax.random, "normal", lambda *_, unit=unit, **__: unit)
            kicks.append(model.sample_increment(None))
    kicks = jnp.stack(kicks)

    def evolve(kicks):
        def step(u, kick):
            return model.step_with_increment(u, kick), None

        initial = jnp.zeros(kicks.shape[1:], dtype=kicks.dtype)
        final, _ = jax.lax.scan(step, initial, kicks)
        return jnp.fft.irfft(final, n=n)[0]

    # Every space-time input column has a single nonzero terminal kick.
    unit = jnp.eye(steps)[:, None, :, None, None] * kicks[None, :, None]
    unit = unit.reshape(steps * n, steps, *kicks.shape[1:])
    responses = np.asarray(jax.jit(jax.vmap(evolve))(unit))
    points = 2 * np.pi * np.arange(n) / n
    harmonics = np.arange(1, (n + 1) // 2)[:, None] * points
    length = model.domain_extent
    # Finite-grid orthonormal real basis in the dx-weighted inner product.
    basis = np.vstack(
        (
            np.full((1, n), 1 / np.sqrt(length)),
            np.sqrt(2 / length) * np.cos(harmonics),
            np.sqrt(2 / length) * np.sin(harmonics),
        )
    )
    mapped = (length / n) * responses @ basis.T
    return mapped.T @ mapped


def covariance_discrepancy(model, steps, weights, monkeypatch):
    cov = covariance_from_unit_normals(model, steps, monkeypatch)
    k = np.arange(1, (model.num_points + 1) // 2)
    modal = np.array([weights.get(mode, 0.0) for mode in k])
    target = np.diag(np.r_[weights.get(0, 0.0), modal, modal])
    target *= model.sigma**2 * model.dt * steps
    unforced = np.diag(target) == 0
    return (
        np.max(np.abs(cov - target)) / np.max(target),
        np.max(np.abs(cov[unforced])) / np.max(target),
    )
