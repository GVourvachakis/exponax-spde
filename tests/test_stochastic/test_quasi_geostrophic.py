"""Registered finite-grid gates for stochastic β-plane quasi-geostrophy."""

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import norm

from exponax_spde import StochasticNavierStokesVorticity
from exponax_spde.noise import Modes
from exponax_spde.stepper import phi1
from validation.quasi_geostrophic_study import (
    BETA,
    DEFORMATIONS,
    DIFFUSIVITY,
    DRAG,
    LENGTH,
    MODES,
    POINTS,
    initial_field,
    raw_rfft,
    registered_order_result,
    registered_stepper,
    signed_galerkin,
)

pytestmark = pytest.mark.skipif(
    not jax.config.jax_enable_x64, reason="Registered float64 comparisons."
)
H = 1 / 32
T = 1 / 4
POWER = 0.36
PATHS = 4096
BATCH = 128
Z_LIMIT = norm.ppf(1 - 0.01 / (2 * 16))
SPECTRUM = Modes(MODES, reflect=False)


def _error(actual, expected):
    return float(np.max(np.abs(actual - expected)) / np.max(np.abs(expected)))


@pytest.fixture(scope="module")
def verified_order():
    """Require the deterministic Q5 ladder before any stochastic check."""
    return tuple(registered_order_result(f) for f in DEFORMATIONS)


def _require_order(result):
    for errors, rates, shift in result:
        assert np.all((rates >= 3.9) & (rates <= 4.1))
        assert errors[2] <= 2e-8
        assert shift < 0.01 * errors[-1]


def test_qg_nonlinear_deterministic_order(verified_order):
    """Q5 uses independent DOP853 on the exact retained-mode convolution."""
    for f, (errors, rates, shift) in zip(DEFORMATIONS, verified_order, strict=True):
        print(
            f"Q5 F={f}: errors={errors}; rates={rates.tolist()}; "
            f"reference shift={shift:.12g}; shift fraction={shift / errors[-1]:.12g}",
            flush=True,
        )
    _require_order(verified_order)


def _symbol(deformation, drag=DRAG, diffusivity=DIFFUSIVITY):
    kx = np.fft.fftfreq(POINTS, 1 / POINTS)[:, None]
    ky = np.fft.rfftfreq(POINTS, 1 / POINTS)[None, :]
    square = kx**2 + ky**2
    inverse = np.divide(
        1, square + deformation, out=np.zeros_like(square), where=square != 0
    )
    return -drag - diffusivity * square + 1j * BETA * kx * inverse


@pytest.mark.parametrize("deformation", DEFORMATIONS)
def test_qg_inversion_and_westward_phase(deformation):
    """Q1 uses sine and cosine waves with a vanishing Jacobian."""
    solver = registered_stepper(H, deformation)
    x = np.arange(POINTS) * LENGTH / POINTS
    symbol = _symbol(deformation)

    @jax.jit
    def propagate(u):
        zero = jnp.zeros_like(u)

        def step(_, state):
            return solver.step_with_increment(state, zero)

        return step(0, u), jax.lax.fori_loop(0, 8, step, u)

    inversion = jax.jit(lambda q: solver.streamfunction(q))
    for kx, ky in MODES:
        for wave in (np.cos, np.sin):
            psi = wave(kx * x[:, None] + ky * x[None, :])[None]
            q = -(kx**2 + ky**2 + deformation) * psi
            assert _error(np.asarray(inversion(q)), psi) <= 1e-12
            raw = np.fft.rfft2(q)
            for t, actual in zip((H, T), propagate(raw), strict=True):
                expected = raw * np.exp(t * symbol)
                assert _error(np.asarray(actual), expected) <= 1e-12
                phase = np.angle(np.asarray(actual)[0, kx, ky] / raw[0, kx, ky])
                if kx > 0:
                    assert phase > 0
                else:
                    assert abs(phase) <= 1e-12
                full = np.fft.fft2(
                    np.fft.irfft2(actual, s=(POINTS, POINTS), axes=(-2, -1))
                )
                indices = (-np.arange(POINTS)) % POINTS
                mirror = full[:, indices, :][:, :, indices].conj()
                assert _error(full, mirror) <= 1e-12
                assert _error(full[..., : POINTS // 2 + 1], actual) <= 1e-12
                print(f"Q1 F={deformation} mode={(kx, ky)} t={t}: phase={phase:.12g}")


def test_qg_vorticity_parity_at_zero_beta():
    """Q1 matches the public vorticity stepper with its opposite flux convention."""
    solver = registered_stepper(H, 0, beta=0.0)
    stock = StochasticNavierStokesVorticity(
        2,
        LENGTH,
        POINTS,
        H,
        sigma=0.0,
        diffusivity=DIFFUSIVITY,
        drag=-DRAG,
        vorticity_convection_scale=-1.0,
        order=4,
        dealiasing_fraction=0.5,
    )
    raw = jnp.fft.rfft2(initial_field()).at[:, 0, 0].set(0)
    zero = jnp.zeros_like(raw)
    actual, reference = jax.jit(
        lambda q: (
            solver.step_with_increment(q, zero),
            stock.step_with_increment(q, zero),
        )
    )(raw)
    error = _error(actual, reference)
    print(f"Q1 beta=F=0 public vorticity parity: {error:.12g}")
    assert error <= 1e-12


def test_noisy_paths_match_navier_stokes_at_zero_beta():
    """The same key gives the same path when beta and F vanish."""
    qg = registered_stepper(H, 0, beta=0.0, sigma=0.5, noise_spectrum=SPECTRUM)
    vorticity = StochasticNavierStokesVorticity(
        2,
        LENGTH,
        POINTS,
        H,
        sigma=0.5,
        noise_spectrum=SPECTRUM,
        diffusivity=DIFFUSIVITY,
        drag=-DRAG,
        vorticity_convection_scale=-1.0,
        order=4,
        dealiasing_fraction=0.5,
    )
    start = jnp.fft.rfft2(initial_field()).at[:, 0, 0].set(0)
    keys = jax.random.split(jax.random.key(16), 50)

    def path(stepper):
        def step(state, key):
            kick = stepper.sample_increment(key)
            return stepper.step_with_increment(state, kick), None

        return jax.jit(lambda: jax.lax.scan(step, start, keys)[0])()

    assert _error(path(qg), path(vorticity)) <= 1e-12


def _keys(root, index, path_indices):
    base = jax.random.fold_in(jax.random.key(root), index)
    return jax.vmap(lambda i: jax.random.fold_in(base, i))(path_indices)


def _modal_samples(solver, root, index, *, paths=PATHS):
    kx, ky = np.asarray(MODES).T
    zero = jnp.zeros((1, POINTS, POINTS // 2 + 1), dtype=jnp.complex128)
    factor = np.sqrt(2) * LENGTH / POINTS**2

    def path(key):
        def step(n, u):
            return solver.step_fourier(u, key=jax.random.fold_in(key, n))

        terminal = jax.lax.fori_loop(0, 8, step, zero)
        modes = terminal[0, kx, ky]
        return factor * jnp.stack((modes.real, -modes.imag), axis=1)

    batch = jax.jit(jax.vmap(path))
    return np.concatenate(
        [
            np.asarray(batch(_keys(root, index, jnp.arange(start, start + BATCH))))
            for start in range(0, paths, BATCH)
        ]
    )


def _check_statistics(label, observations, targets):
    estimate = observations.mean(axis=0)
    se = observations.std(axis=0, ddof=1) / np.sqrt(PATHS)
    z = (estimate - targets) / se
    rse = se / estimate
    for name, value in (
        ("targets", targets),
        ("estimates", estimate),
        ("SE", se),
        ("z", z),
        ("RSE", rse),
    ):
        print(f"{label} {name}={np.asarray(value).tolist()}")
    assert np.all(rse <= 0.04)
    assert np.all(np.abs(z) <= Z_LIMIT)


@pytest.mark.parametrize("index", range(len(DEFORMATIONS)))
def test_qg_rossby_ou_covariance_and_replay(index, verified_order):
    """Q2 uses exact covariance in each orthonormal sine and cosine coordinate."""
    _require_order(verified_order)
    f = DEFORMATIONS[index]
    options = dict(convection_scale=0.0, sigma=0.6, noise_spectrum=SPECTRUM)
    solver = registered_stepper(H, f, **options)
    coarse = registered_stepper(4 * H, f, **options)
    indices = jnp.arange(4)
    first = _keys(133122101, index, jnp.arange(1))[0]
    keys = jax.vmap(lambda n: jax.random.fold_in(first, n))(indices)
    sample = jax.jit(jax.vmap(solver.sample_increment))
    kicks = sample(keys)
    np.testing.assert_array_equal(kicks, sample(keys))
    np.testing.assert_array_equal(kicks[:, 0, 0, 0], np.zeros(4))
    zero = jnp.zeros_like(kicks[0])

    @jax.jit
    def replay(u, key):
        draw = solver.sample_increment(key)
        return solver.step_fourier(u, key=key), solver.step_with_increment(u, draw)

    actual, supplied = replay(zero, keys[0])
    np.testing.assert_array_equal(actual, supplied)
    coarsened = jax.jit(lambda values: solver.coarsen_increments(values))(kicks)
    generator = _symbol(f)
    weights = np.exp(H * np.arange(3, -1, -1)[:, None, None] * generator)
    expected_kick = (weights[:, None] * np.asarray(kicks)).sum(axis=0)
    kick_error = _error(coarsened, expected_kick)

    @jax.jit
    def follow(kicks_):
        def step(state, kick):
            return solver.step_with_increment(state, kick), None

        return jax.lax.scan(step, zero, kicks_)[0]

    terminal = jax.jit(lambda q, inc: coarse.step_with_increment(q, inc))(
        zero, coarsened
    )
    terminal_error = _error(terminal, follow(kicks))
    print(
        f"Q2 F={f} replay exact, kick error={kick_error:.12g}, "
        f"terminal={terminal_error:.12g}"
    )
    assert max(kick_error, terminal_error) <= 1e-12
    square = (np.asarray(MODES) ** 2).sum(axis=1)
    z = -2 * T * (DRAG + DIFFUSIVITY * square)
    targets = np.repeat(POWER * T * np.expm1(z) / z, 2)
    observations = _modal_samples(solver, 133122102, index).reshape(PATHS, 6) ** 2
    _check_statistics(f"Q2 F={f}", observations, targets)


@pytest.mark.parametrize("deformation", DEFORMATIONS)
def test_qg_galerkin_invariants_and_tendency(deformation):
    """Q3 evaluates signed Galerkin convolution and the extrapolated tendency."""
    modes, start, square, rossby, flux = signed_galerkin(deformation)
    jacobian = flux(start)
    inverse = np.divide(
        1,
        square + deformation,
        out=np.zeros_like(square, dtype=float),
        where=square > 0,
    )
    ratios = [
        abs(np.vdot(weight * start, jacobian).real)
        / (np.linalg.norm(weight * start) * np.linalg.norm(jacobian))
        for weight in (inverse, 1)
    ]
    state = jnp.fft.rfft2(initial_field()).at[:, 0, 0].set(0)
    zero = jnp.zeros_like(state)
    quotients = []
    for h in (2**-14, 2**-15):
        solver = registered_stepper(h, deformation, linear_drag=0.0, diffusivity=0.0)
        step = jax.jit(lambda q, solver=solver: solver.step_with_increment(q, zero))
        quotients.append((step(state) - state) / h)
    target = raw_rfft(modes, jacobian + rossby * start)
    error = _error(2 * quotients[1] - quotients[0], target)
    print(f"Q3 F={deformation} invariant ratios={ratios}, tendency={error:.12g}")
    assert max(ratios) <= 1e-12
    assert error <= 2e-7


def _quadratic_weights(f):
    square = (np.asarray(MODES) ** 2).sum(axis=1)
    return np.stack((1 / (square + f), np.ones_like(square)))


@pytest.mark.parametrize("damped", (False, True), ids=("undamped", "damped"))
@pytest.mark.parametrize("f", DEFORMATIONS)
def test_qg_exact_terminal_covariance(f, damped, verified_order):
    """Q4a differentiates the real-normal to real-coordinate map."""
    _require_order(verified_order)
    drag, diffusivity = (DRAG, DIFFUSIVITY) if damped else (0.0, 0.0)
    solver = registered_stepper(
        H,
        f,
        linear_drag=drag,
        diffusivity=diffusivity,
        convection_scale=0.0,
        sigma=0.6,
        noise_spectrum=SPECTRUM,
    )
    derivative = ex.spectral.build_derivative_operator(2, LENGTH, POINTS)
    laplacian = ex.spectral.build_laplace_operator(derivative).real
    decay = diffusivity * laplacian - drag
    weights = SPECTRUM(-laplacian)
    amp = 0.6 * jnp.sqrt(weights * (H * phi1(2 * H * decay)) / solver.dx**2)
    raw_shape = (1, POINTS, POINTS)
    key = jax.random.key(133122106)
    normal = jax.random.normal(key, raw_shape, dtype=amp.dtype)

    def kick(white):
        return amp * ex.fft(white, num_spatial_dims=2)

    explicit = np.asarray(kick(normal))
    sampled = np.asarray(solver.sample_increment(key))
    assert explicit.tobytes() == sampled.tobytes()
    kx, ky = np.asarray(MODES).T
    scale = np.sqrt(2) * LENGTH / POINTS**2

    def terminal(white):
        zero = jnp.zeros_like(amp, dtype=jnp.complex128)

        def advance(state, normal_grid):
            return solver.step_with_increment(state, kick(normal_grid)), None

        final, _ = jax.lax.scan(advance, zero, white)
        modes = final[0, kx, ky]
        return (scale * jnp.stack((modes.real, -modes.imag), axis=1)).reshape(6)

    transform = np.asarray(
        jax.jit(jax.jacrev(terminal))(jnp.zeros((8, *raw_shape), dtype=amp.dtype))
    ).reshape(6, -1)
    covariance = transform @ transform.T
    z = -2 * T * (drag + diffusivity * (kx**2 + ky**2))
    factor = np.divide(np.expm1(z), z, out=np.ones_like(z), where=z != 0)
    targets = np.repeat(POWER * T * factor, 2)
    error = _error(covariance, np.diag(targets))
    print(
        f"Q4a F={f} damped={damped} formula bitwise; "
        f"covariance error={error:.12g}; diagonal={covariance.diagonal().tolist()}"
    )
    assert error <= 1e-12
    if not damped:
        moments = (
            0.5 * _quadratic_weights(f) @ covariance.diagonal().reshape(3, 2).sum(1)
        )
        expected = np.asarray([0.1305 if f == 0 else 0.03925, 0.27])
        relative = np.abs(moments - expected) / expected
        print(f"Q4a F={f} moments={moments.tolist()}; errors={relative.tolist()}")
        assert np.all(relative <= 1e-12)


def run_confirmatory_q4b():
    """Evaluate the one registered confirmatory run outside routine CI."""
    paths = 16384
    limit = norm.ppf(1 - 0.01 / 8)
    result = []
    for index, f in enumerate(DEFORMATIONS):
        solver = registered_stepper(
            H,
            f,
            linear_drag=0.0,
            diffusivity=0.0,
            convection_scale=0.0,
            sigma=0.6,
            noise_spectrum=SPECTRUM,
        )
        modal = _modal_samples(solver, 133122105, index, paths=paths)
        weights = _quadratic_weights(f)
        observations = 0.5 * (modal**2).sum(axis=2) @ weights.T
        targets = POWER * T * weights.sum(axis=1)
        exact_se = POWER * T * np.sqrt((weights**2).sum(axis=1) / paths)
        means = observations.mean(axis=0)
        observed_se = observations.std(axis=0, ddof=1) / np.sqrt(paths)
        exact_z = (means - targets) / exact_se
        result.append(
            dict(
                deformation=f,
                paths=paths,
                target=targets.tolist(),
                mean=means.tolist(),
                exact_se=exact_se.tolist(),
                observed_se=observed_se.tolist(),
                exact_z=exact_z.tolist(),
                observed_z=((means - targets) / observed_se).tolist(),
                lower=(means - limit * exact_se).tolist(),
                upper=(means + limit * exact_se).tolist(),
                passed=bool(np.all(np.abs(exact_z) <= limit)),
            )
        )
    return result
