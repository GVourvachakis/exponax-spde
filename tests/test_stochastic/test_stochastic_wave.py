"""Registered finite-grid wave and Klein–Gordon checks (issue #134)."""

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_block_linear import normwise, requires_x64

import exponax_spde as spde
from exponax_spde.noise import Modes

L, N, SPEED, DT, POWER = 2 * np.pi, 16, 1.25, 1 / 16, 0.36
MASSES = (0.0, 0.75)
ACTIVE = (0, 2, 8)
K = np.arange(N // 2 + 1)
SIZE, CHUNK = 8192, 512


def _solver(mass, h=DT, sigma=0.6):
    return spde.StochasticWave(
        1,
        L,
        N,
        h,
        speed_of_sound=SPEED,
        mass=mass,
        sigma=sigma,
        mean_noise=True,
        noise_spectrum=Modes([(k,) for k in ACTIVE]),
    )


def _propagation(mass, t):
    freq = np.hypot(SPEED * K, mass)
    angle = t * freq
    cosine, sinc = np.cos(angle), t * np.sinc(angle / np.pi)
    matrix = np.stack((cosine, sinc, -(freq**2) * sinc, cosine), axis=1).reshape(
        -1, 2, 2
    )
    return matrix


def _apply(matrix, state):
    return np.einsum("kij,jk->ik", matrix, state)


def _quadrature(angles, h):
    nodes, weights = np.polynomial.legendre.leggauss(32)
    s = h * (nodes + 1) / 2
    x = np.asarray(angles)[..., None] * (nodes + 1) / 2
    response = np.stack((s * np.sinc(x / np.pi), np.cos(x)), axis=-1)
    return (
        POWER * (h / 2) * np.einsum("...ni,n,...nj->...ij", response, weights, response)
    )


def _initial():
    x = np.arange(N) * L / N
    return np.stack(
        (
            0.2 + 0.3 * np.cos(2 * x) + 0.1 * np.cos(8 * x),
            0.4 + 0.1 * np.sin(2 * x) - 0.25 * np.cos(8 * x),
        )
    )


def _real_coordinates(raw):
    zero = raw[..., 0].real
    cos2 = np.sqrt(2) * raw[..., 2].real
    sin2 = -np.sqrt(2) * raw[..., 2].imag
    nyquist = raw[..., 8].real
    return (np.sqrt(L) / N) * np.stack((zero, cos2, sin2, nyquist), axis=-2)


def _key(root, mass_idx):
    return jax.random.fold_in(jax.random.key(root), mass_idx)


@pytest.mark.parametrize("mass", MASSES)
@requires_x64
def test_wave_deterministic(mass):
    """W1. Two-channel oscillation, including the mean mode and Nyquist."""
    solver = _solver(mass, sigma=0)
    state = _initial()
    initial = jnp.asarray(state)
    key = jax.random.key(0)
    single = jax.jit(lambda u: solver.step(u, key=key))(initial)
    final = jax.lax.fori_loop(0, 8, lambda n, u: solver.step(u, key=key), initial)
    errors = []
    for steps, actual in ((1, single), (8, final)):
        reference = np.fft.irfft(
            _apply(_propagation(mass, steps * DT), np.fft.rfft(state)), n=N
        )
        errors.append(normwise(actual, reference, 1e-12))
        target = _propagation(mass, steps * DT)[0] @ state.mean(axis=-1)
        normwise(np.asarray(actual).mean(axis=-1), target, 1e-12)
    if mass == 0:
        stock = ex.stepper.Wave(1, L, N, DT, speed_of_sound=SPEED)
        np.testing.assert_array_equal(single, jax.jit(lambda u: stock.step(u))(initial))
    print(
        f"W1 mass={mass:g}: step 1={errors[0]:.12g}, step 8={errors[1]:.12g}, DC agrees"
    )


@requires_x64
def test_wave_covariance_sweep():
    """W2. Integrate the two propagated velocity responses independently."""
    fixture_errors = []
    for mass in MASSES:
        solver = _solver(mass)
        target = _quadrature(DT * np.hypot(SPEED * np.asarray(ACTIVE), mass), DT)
        current = np.asarray(solver.kick_covariance())[list(ACTIVE)]
        assert np.linalg.eigvalsh(target).min() > 0
        fixture_errors.append(np.max(np.abs(current / target - 1)))
        assert np.max(np.abs(current / target - 1)) <= 1e-12
    angles = np.concatenate(([0.0], np.geomspace(1e-8, 1, 41)))
    target = _quadrature(angles, DT)
    actual = np.stack(
        [np.asarray(_solver(angle / DT).kick_covariance())[0] for angle in angles]
    )
    errors = np.abs(actual / target - 1)
    assert np.isfinite(actual).all() and np.all(errors <= 1e-12)
    np.testing.assert_allclose(
        actual[0],
        POWER * np.array([[DT**3 / 3, DT**2 / 2], [DT**2 / 2, DT]]),
        rtol=1e-15,
        atol=0,
    )
    worst = angles[np.unravel_index(errors.argmax(), errors.shape)[0]]
    print(
        f"W2 fixture entrywise maxima={fixture_errors}; "
        f"sweep maximum={errors.max():.12g}, at omega*h={worst:.12g}"
    )


def _moments(batch):
    total, squares = None, None
    for start in range(0, SIZE, CHUNK):
        values = np.asarray(batch(jnp.arange(start, start + CHUNK)))
        if total is None:
            total = values.sum(axis=0)
            squares = np.square(values).sum(axis=0)
        else:
            total += values.sum(axis=0)
            squares += np.square(values).sum(axis=0)
    return total / SIZE, np.sqrt(
        np.maximum(0, (squares - total**2 / SIZE) / (SIZE * (SIZE - 1)))
    )


def _verdict(gate, labels, target, estimate, error):
    z = (estimate - target) / error
    rse = error / np.abs(estimate)
    for name, t, a, e, v, p in zip(
        labels, target, estimate, error, z, rse, strict=True
    ):
        verdict = "PASS" if abs(v) <= 3.57 and p <= 0.04 else "FAIL"
        print(
            f"{gate} {name}: target={t:.12g}, estimate={a:.12g}, "
            f"SE={e:.12g}, z={v:.12g}, RSE={p:.12g}, {verdict}"
        )
    assert np.all(np.abs(z) <= 3.57) and np.all(rse <= 0.04)


@pytest.mark.parametrize("idx", (0, 1))
@pytest.mark.slow
@requires_x64
def test_wave_joint_covariance(idx):
    """W3. The same Wiener path induces the nonzero position–velocity covariance."""
    mass = MASSES[idx]
    solver = _solver(mass)
    root = _key(134119301, idx)
    zero = jnp.zeros((2, 9), dtype=complex)

    @jax.jit
    @jax.vmap
    def draws(i):
        key = jax.random.fold_in(jax.random.fold_in(root, i), 0)
        return solver.step_fourier(zero, key=key)

    def products(i):
        raw = np.asarray(draws(i))
        np.testing.assert_array_equal(raw[..., [1, 3, 4, 5, 6, 7]], 0)
        coords = _real_coordinates(raw)
        height, velocity = coords[..., 0], coords[..., 1]
        return np.stack((height**2, height * velocity, velocity**2), axis=-1).reshape(
            -1, 12
        )

    estimates, error = _moments(products)
    target = _quadrature(DT * np.hypot(SPEED * np.array([0, 2, 2, 8]), mass), DT)
    expected = target[:, (0, 0, 1), (0, 1, 1)].reshape(-1)
    labels = [
        f"mass={mass:g} {mode} {moment}"
        for mode in ("DC", "cos2", "sin2", "Nyquist")
        for moment in ("uu", "uv", "vv")
    ]
    _verdict("W3", labels, expected, estimates, error)


@pytest.mark.parametrize("idx", (0, 1))
@requires_x64
def test_wave_replay_and_coarsening(idx):
    """W4. Independent weighted kick sum and bitwise own-draw replay."""
    mass = MASSES[idx]
    solver = _solver(mass)
    root = _key(134119302, idx)
    keys = jax.vmap(lambda i: jax.random.fold_in(root, i))(jnp.arange(4))
    kicks = jax.vmap(solver.sample_increment)(keys)
    first = solver.sample_increment(keys[0])
    np.testing.assert_array_equal(first, solver.sample_increment(keys[0]))
    initial = ex.fft(jnp.asarray(_initial()), num_spatial_dims=1)
    np.testing.assert_array_equal(
        solver.step_fourier(initial, key=keys[0]),
        solver.step_with_increment(initial, first),
    )
    reference = sum(
        _apply(_propagation(mass, (3 - j) * DT), np.asarray(kick))
        for j, kick in enumerate(kicks)
    )
    coarse = solver.coarsen_increments(kicks)
    weighted = normwise(coarse, reference, 1e-12)
    final = jax.lax.scan(
        lambda u, k: (solver.step_with_increment(u, k), None), initial, kicks
    )[0]
    coarse_result = _solver(mass, 4 * DT).step_with_increment(initial, coarse)
    error = normwise(coarse_result, final, 1e-12)
    print(
        f"W4 mass={mass:g}: replay bitwise, sum error={weighted:.12g}, "
        f"terminal error={error:.12g}"
    )


@pytest.mark.parametrize("idx", (0, 1))
@pytest.mark.slow
@requires_x64
def test_wave_energy_trace(idx):
    """W5. Energy grows at half the trace of the velocity noise power."""
    mass = MASSES[idx]
    solver = _solver(mass)
    root = _key(134119303, idx)
    zero = jnp.zeros((2, 9), dtype=complex)
    frequency_sq = np.hypot(SPEED * np.array([0, 2, 2, 8]), mass) ** 2

    @jax.jit
    @jax.vmap
    def trajectory(i):
        path = jax.random.fold_in(root, i)

        def advance(u, n):
            u = solver.step_fourier(u, key=jax.random.fold_in(path, n))
            return u, u

        return jax.lax.scan(advance, zero, jnp.arange(8))[1][jnp.array([3, 7])]

    def energy(i):
        coords = _real_coordinates(np.asarray(trajectory(i)))
        return 0.5 * np.sum(
            coords[..., 0] ** 2 * frequency_sq + coords[..., 1] ** 2, axis=-1
        )

    estimates, error = _moments(energy)
    times = DT * np.array([4, 8])
    _verdict(
        "W5",
        [f"mass={mass:g} t={t:g}" for t in times],
        2 * POWER * times,
        estimates,
        error,
    )


@requires_x64
def test_wave_refinement_diagnostic():
    """Same-path time ladder of the exact step, with no numerical rate fit."""
    root = jax.random.key(134120304)
    coarse_steps = (1 / 8, 1 / 16, 1 / 32, 1 / 64)
    fine_h = coarse_steps[-1]
    steps = round(1 / fine_h)
    for i, mass in enumerate(MASSES):
        fine = _solver(mass, fine_h)
        path = jax.random.fold_in(root, i)
        keys = jax.vmap(lambda n, path=path: jax.random.fold_in(path, n))(
            jnp.arange(steps)
        )
        kicks = jax.jit(jax.vmap(fine.sample_increment))(keys)
        initial = ex.fft(jnp.asarray(_initial()), num_spatial_dims=1)

        def terminal(solver, k, initial=initial):
            return jax.lax.scan(
                lambda u, x: (solver.step_with_increment(u, x), None), initial, k
            )[0]

        final = terminal(fine, kicks)
        for h in coarse_steps:
            ratio = round(h / fine_h)
            combined = kicks
            if ratio > 1:
                grouped = kicks.reshape((-1, ratio, 2, 9))
                combined = jax.vmap(fine.coarsen_increments)(grouped)
            error = np.max(
                np.abs(np.asarray(terminal(_solver(mass, h), combined) - final))
            )
            print(f"DIAGNOSTIC mass={mass:g}, h={h:g}: terminal max abs={error:.12g}")
    print(
        "DIAGNOSTIC massless DC displacement variance at t=1 is "
        f"q/(3L)={POWER / (3 * L):.12g}."
    )
