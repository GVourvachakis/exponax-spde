"""Independent reaction, modal, noise and replay checks for the Oregonator."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm, solve_continuous_lyapunov
from scipy.optimize import brentq
from scipy.special import ndtri
from test_block_linear import LENGTH, normwise, requires_x64

import exponax_spde as spde
from exponax_spde.noise import Modes

EPSILON, Q = 0.1, 0.002
DIFFUSION = (1.0, 0.25)
COMMON = dict(epsilon=EPSILON, f=3.0, q=Q, diffusivity=DIFFUSION)


def _reaction(state, f, phi, xp=np):
    u, v = state
    return xp.stack(((u - u**2 - (f * v + phi) * (u - Q) / (u + Q)) / EPSILON, u - v))


def _fixed_point(f, phi=0):
    return brentq(
        lambda s: _reaction((s, s), f, phi)[0],
        Q,
        1,
        xtol=1e-16,
        rtol=4 * np.finfo(float).eps,
    )


def _analytic_jacobian(s, f, phi):
    return np.array(
        [
            [
                (1 - 2 * s - (f * s + phi) * (2 * Q) / (s + Q) ** 2) / EPSILON,
                -(f / EPSILON) * (s - Q) / (s + Q),
            ],
            [1, -1],
        ]
    )


@pytest.mark.parametrize("phi", [0.0, 0.002])
@requires_x64
def test_oregonator_equilibrium_and_jacobian(phi):
    """O1. Compare the public centre and the analytic derivatives of R."""
    s = _fixed_point(3, phi)
    if not phi:
        b = 3 + Q - 1
        root = (-b + np.sqrt(b**2 + 4 * Q * 4)) / 2
        normwise(s, root, 1e-13)
    step = spde.StochasticOregonator(
        1, LENGTH, 16, 1 / 16, phi=phi, sigma=(0, 0), **COMMON
    )
    centre_error = normwise(step.equilibrium, [s, s], 1e-13)
    state = jnp.full((2, 16), step.equilibrium[0])
    key = jax.random.key(101019001)
    equilibrium_error = normwise(
        jax.jit(lambda u: step(u, key=key))(state), state, 1e-12
    )
    derivative = jax.jacfwd(lambda w: _reaction(w, 3, phi, jnp))(jnp.array([s, s]))
    jacobian_error = normwise(derivative, _analytic_jacobian(s, 3, phi), 1e-13)
    print(
        f"O1 phi={phi:g}: s={s:.12g}, equilibrium error={centre_error:.6g}, "
        f"fixed step error={equilibrium_error:.6g}, Jacobian error={jacobian_error:.6g}"
    )


def _hopf(bracket):
    def trace(f):
        return np.trace(_analytic_jacobian(_fixed_point(f), f, 0))

    f = brentq(trace, *bracket, xtol=1e-14)
    s = _fixed_point(f)
    jacobian = _analytic_jacobian(s, f, 0)
    return f, s, jacobian, trace


def _hopf_coefficients(s, f, jacobian):
    # Derivative tensors of the original physical reaction, with no division
    # by factorials. Resolvents remove the constant and second harmonics.
    def derivative(w):
        return _reaction(w, f, 0, jnp)

    point = jnp.array([s, s])
    quadratic = np.asarray(jax.jacfwd(jax.jacfwd(derivative))(point))
    cubic = np.asarray(jax.jacfwd(jax.jacfwd(jax.jacfwd(derivative)))(point))
    eigenvalues, vectors = np.linalg.eig(jacobian)
    i = np.argmax(eigenvalues.imag)
    omega = eigenvalues[i].imag
    right = vectors[:, i]
    adjoint = np.linalg.inv(vectors).conj().T[:, i]

    def B(a, b):
        return np.einsum("ijk,j,k->i", quadratic, a, b)

    C = np.einsum("ijkl,j,k,l->i", cubic, right, right, right.conj())
    h11 = -np.linalg.solve(jacobian, B(right, right.conj()))
    h20 = np.linalg.solve(2j * omega * np.eye(2) - jacobian, B(right, right))
    g21 = np.vdot(adjoint, C + 2 * B(right, h11) + B(right.conj(), h20))
    return right, adjoint, omega, g21, quadratic, cubic


def _planar_sign(right, omega, quadratic, cubic):
    rotation = np.column_stack((right.real, -right.imag))
    inverse = np.linalg.inv(rotation)
    b = np.einsum("ai,ijk,jb,kc->abc", inverse, quadratic, rotation, rotation)
    c = np.einsum(
        "ai,ijkl,jb,kc,ld->abcd", inverse, cubic, rotation, rotation, rotation
    )
    fxx, fxy, fyy = b[0, 0, 0], b[0, 0, 1], b[0, 1, 1]
    gxx, gxy, gyy = b[1, 0, 0], b[1, 0, 1], b[1, 1, 1]
    third = c[0, 0, 0, 0] + c[0, 0, 1, 1] + c[1, 0, 0, 1] + c[1, 1, 1, 1]
    second = fxy * (fxx + fyy) - gxy * (gxx + gyy) - fxx * gxx + fyy * gyy
    return (third + second / omega) / 16


@pytest.mark.parametrize(("bracket", "sign"), [((0.5, 0.65), 1), ((2, 2.4), -1)])
@requires_x64
def test_oregonator_hopf(bracket, sign):
    """O2. Project the cubic and independently check the planar Hopf sign."""
    f, s, J, trace = _hopf(bracket)
    right, adjoint, omega, g21, quadratic, cubic = _hopf_coefficients(s, f, J)
    det = np.linalg.det(J)
    assert abs(np.trace(J)) <= 1e-12 and det > 0
    normwise(omega, np.sqrt(det), 1e-13)
    assert trace(f - 1e-4) * trace(f + 1e-4) < 0
    normwise(np.vdot(adjoint, right), 1, 1e-13)
    lyapunov = g21.real / (2 * omega)
    independent = _planar_sign(right, omega, quadratic, cubic)
    assert np.sign(lyapunov) == np.sign(independent) == sign
    print(
        f"O2 f_H={f:.12g}, omega={omega:.12g}, trace={np.trace(J):.6g}, "
        f"det={det:.9g}, first Lyapunov coefficient={lyapunov:+.9g}, "
        f"planar sign={sign:+d}"
    )


@pytest.mark.parametrize("phi", [0.0, 0.002])
@requires_x64
def test_oregonator_modal_tangent(phi):
    """O3. The quadratic remainder leaves exp(h J_k) as the exact tangent."""
    n, h = 16, 1 / 16
    step = spde.StochasticOregonator(1, LENGTH, n, h, phi=phi, sigma=(0, 0), **COMMON)
    point = jnp.full((2, n), step.equilibrium[0])
    x = LENGTH * jnp.arange(n) / n
    key = jax.random.key(101019001)
    s = _fixed_point(3, phi)
    modes = jnp.cos(jnp.array([0, 1, 3, 5])[:, None] * x)

    def tangent(probe):
        def step_mode(a):
            result = step(point + a[:, None] * probe, key=key)
            return (result @ probe) / (probe @ probe)

        return jax.jacfwd(step_mode)(jnp.zeros(2))

    actual = jax.jit(jax.vmap(tangent))(modes)
    for k, matrix in zip((0, 1, 3, 5), actual, strict=True):
        B = _analytic_jacobian(s, 3, phi) - k * k * np.diag(DIFFUSION)
        expected = expm(h * B)
        error = normwise(matrix, expected, 1e-12)
        rate_error = normwise(
            np.sort_complex(np.linalg.eigvals(matrix)),
            np.sort_complex(np.exp(h * np.linalg.eigvals(B))),
            1e-12,
        )
        print(f"O3 phi={phi:g} k={k}: tangent={error:.6g}, eigenvalue={rate_error:.6g}")


def _matrix_weights(J, h, n, count):
    results = []
    for k in range(n // 2 + 1):
        block = h * (J - k * k * np.diag(DIFFUSION))
        size = 2 * (count + 1)
        augmented = np.zeros((size, size))
        augmented[:2, :2] = block
        for offset in range(0, size - 2, 2):
            augmented[offset : offset + 2, offset + 2 : offset + 4] = np.eye(2)
        results.append(expm(augmented)[:2].reshape(2, count + 1, 2).transpose(1, 0, 2))
    return np.asarray(results).transpose(1, 0, 2, 3)


@requires_x64
def test_oregonator_replay_and_coarsening():
    """O5. Compare supplied kicks, matrix-weighted coarsening and NumPy stages."""
    n, h, phi = 12, 1 / 16, 0.002
    options = dict(phi=phi, mean_noise=True, sigma=(0.001, 0.002), **COMMON)
    coarse = spde.StochasticOregonator(1, LENGTH, n, h, **options)
    fine = spde.StochasticOregonator(1, LENGTH, n, h / 4, **options)
    key = jax.random.key(101019002)
    parts = jax.jit(jax.vmap(fine.sample_increment))(jax.random.split(key, 4))
    combine = jax.jit(lambda values: fine.coarsen_increments(values))
    kicks = combine(parts)
    np.testing.assert_array_equal(kicks, combine(parts))

    s = _fixed_point(3, phi)
    J = _analytic_jacobian(s, 3, phi)
    (propagation,) = _matrix_weights(J, h / 4, n, 0)
    expected_kicks = np.zeros_like(kicks)
    for part in np.asarray(parts):
        expected_kicks = np.einsum("kij,jk->ik", propagation, expected_kicks) + part
    coarsening = normwise(kicks, expected_kicks, 1e-12)

    x = LENGTH * np.arange(n) / n
    w = 0.0002 * np.stack((np.cos(x), np.sin(2 * x)))
    initial = jnp.asarray(np.fft.rfft(s + w))
    step = jax.jit(lambda z, kick: coarse.step_with_increment(z, kick))
    actual = step(initial, kicks)
    np.testing.assert_array_equal(actual, step(initial, kicks))
    keyed = jax.jit(lambda state, k: coarse.step_fourier(state, key=k))(initial, key)
    own = step(initial, jax.jit(lambda k: coarse.sample_increment(k))(key))
    replay = normwise(keyed, own, 1e-12)
    E, phi1, phi2 = _matrix_weights(J, h, n, 2)
    mask = np.arange(n // 2 + 1) <= 2

    def residual(z):
        dw = np.fft.irfft(mask * z, n=n)
        return mask * np.fft.rfft(_reaction(s + dw, 3, phi) - J @ dw)

    start = np.fft.rfft(w)
    drift = residual(start)
    stage = np.einsum("kij,jk->ik", E, start) + h * np.einsum("kij,jk->ik", phi1, drift)
    reference = stage + h * np.einsum("kij,jk->ik", phi2, residual(stage) - drift)
    reference[:, 0] += n * s
    oracle = normwise(actual, reference + expected_kicks, 1e-12)
    print(f"O5 replay={replay:.6g}, coarsening={coarsening:.6g}, oracle={oracle:.6g}")


@requires_x64
def test_oregonator_pole():
    """O6. The physical and keyed APIs flag pole violations without clipping."""
    n = 8
    step = spde.StochasticOregonator(1, LENGTH, n, 1 / 16, sigma=(0, 0), **COMMON)
    s = step.equilibrium[0]
    state = jnp.full((2, n), s)
    key = jax.random.key(101019003)
    advance = jax.jit(lambda u: step(u, key=key))
    normwise(advance(state), state, 1e-12)
    for u in (-Q, -2 * Q):
        bad = state.at[0, 0].set(u)
        assert np.isnan(np.asarray(advance(bad))).all()
    raw = jnp.asarray(np.fft.rfft(state))
    kick = jnp.zeros_like(raw).at[0, 0].set(-2 * n * (s + Q))
    bad = jax.jit(lambda z, k: step.step_with_increment(z, k))(raw, kick)
    assert np.isnan(np.asarray(bad)).all()
    print("O6 equilibrium finite, pole inputs and kicked crossing flagged as NaN")


@pytest.mark.parametrize("d", [1, 2, 3])
def test_oregonator_dimensions(d):
    """O7. Use the same public fixture with the configured JAX precision."""
    model = spde.StochasticOregonator(d, LENGTH, 8, 1 / 16)
    state = jnp.full((2,) + (8,) * d, model.equilibrium[0] + 0.0002)
    key = jax.random.fold_in(jax.random.key(101019004), d)
    result = jax.jit(lambda u, k: model(u, key=k))(state, key)
    assert result.dtype == state.dtype and result.shape == state.shape
    assert np.isfinite(np.asarray(result)).all()
    print(f"O7 d={d} {result.dtype}: finite physical step")


def test_oregonator_noise_scope():
    with pytest.warns(spde.NoiseRegularityWarning, match=r"\[mathematical\].*rational"):
        spde.StochasticOregonator(2, LENGTH, 8, 1 / 16, noise_alpha=0)
    with pytest.warns(spde.NoiseRegularityWarning, match=r"\[mathematical\].*rational"):
        spde.StochasticOregonator(
            3, LENGTH, 8, 1 / 16, diffusivity=(1, 0), noise_alpha=1.5
        )
    with pytest.raises(ValueError, match=r"\[not yet validated\]"):
        spde.StochasticOregonator(4, LENGTH, 8, 1 / 16)
    print(
        "O7 rough-noise warnings for diffusing and nondiffusing channels; d=4 rejected"
    )


def _stationary_sampler():
    n, h, large = 8, 1 / 8, 4e-5
    scale = np.sqrt(2 * LENGTH) / n
    model = spde.StochasticOregonator(
        1, LENGTH, n, h, sigma=(large, large), noise_spectrum=Modes([(1,)]), **COMMON
    )
    s = _fixed_point(3)
    J = _analytic_jacobian(s, 3, 0) - np.diag(DIFFUSION)
    covariance = solve_continuous_lyapunov(J, -np.eye(2))
    basis = jnp.asarray(np.linalg.cholesky(covariance))
    propagation = jnp.asarray(expm(h * J))
    centre = jnp.zeros((2, n // 2 + 1), dtype=complex).at[:, 0].set(n * s)
    amplitudes = jnp.array((large / 2, large))
    signed = jnp.stack((amplitudes, -amplitudes), axis=1).reshape(4)

    def products(coordinates):
        u, v = coordinates.T
        return jnp.stack((u**2, u * v, v**2), axis=-1)

    def simulate(initial_key, kick_key):
        coordinates = basis @ jax.random.normal(initial_key, (2, 2))
        normalised = (coordinates[:, 0] + 1j * coordinates[:, 1]) / scale
        initial = jnp.broadcast_to(centre, (4, *centre.shape))
        initial = initial.at[:, :, 1].set(signed[:, None] * normalised)

        def advance(carry, j):
            state, linear = carry
            raw = model.sample_increment(jax.random.fold_in(kick_key, j)) / large
            state = jax.vmap(model.step_with_increment)(
                state, signed[:, None, None] * raw
            )
            return (state, propagation @ linear + raw[:, 1]), None

        (endpoint, linear), _ = jax.lax.scan(
            advance, (initial, normalised), jnp.arange(32)
        )
        modal = endpoint[:, :, 1].real * scale / signed[:, None]
        nonlinear = products(modal).reshape(2, 2, 3).mean(axis=1)
        return nonlinear, products((linear.real * scale)[None])[0]

    return covariance, jax.jit(jax.vmap(simulate))


def _draw_ensemble(simulate, paths, initial_seed, kick_seed):
    def folded(seed, i):
        return jax.vmap(lambda j: jax.random.fold_in(jax.random.key(seed), j))(i)

    outputs = []
    for start in range(0, paths, 256):
        indices = jnp.arange(start, start + 256)
        nonlinear, linear = simulate(
            folded(initial_seed, indices), folded(kick_seed, indices)
        )
        outputs.append((np.asarray(nonlinear), np.asarray(linear)))
    squares, baseline = (np.concatenate(part) for part in zip(*outputs, strict=True))
    assert np.isfinite(squares).all() and np.isfinite(baseline).all()
    return squares, baseline


def _bias(squares, linear):
    return squares[:, :, 0] - linear[:, 0, None]


@pytest.mark.slow
@requires_x64
def test_oregonator_stationary_covariance():
    r"""O4. Test stationary modal powers and the paired normalised bias.

    The raw real rFFT coefficient at k=1 times sqrt(2L)/N is the real
    cosine coefficient. Its stationary covariance solves J C+C Jᵀ=−Q.
    The product variance is C_ii C_jj+C_ij² by Gaussian fourth moments.
    Averaging ± noise removes terms odd in sigma from the normalised
    second moment. The leading nonlinear bias is quadratic in sigma.
    """
    covariance, simulate = _stationary_sampler()
    paths = 131_072
    pilot = _bias(*_draw_ensemble(simulate, 1_024, 101019012, 101019013))
    rng = np.random.default_rng(101019014)
    cvs = []
    for _ in range(2_000):
        sample = pilot[rng.integers(len(pilot), size=len(pilot))]
        cvs.append(sample.std(axis=0, ddof=1) / np.abs(sample.mean(axis=0)))
    cv = np.quantile(cvs, 0.95, axis=0)
    design = np.ceil((cv / 0.025) ** 2)
    power = np.ceil(((5 + 3.09) * cv / 0.5) ** 2)
    print(
        f"O4 pilot CV95={cv.tolist()}, precision sizes={design.tolist()}, "
        f"power sizes={power.tolist()}"
    )
    assert max(np.max(design), np.max(power)) <= paths

    nonlinear, linear = _draw_ensemble(simulate, paths, 101019015, 101019016)
    target = covariance[[0, 0, 1], [0, 1, 1]]
    marginals = covariance.diagonal()
    variance = target**2 + marginals[[0, 0, 1]] * marginals[[0, 1, 1]]
    reference_se = np.sqrt(variance / paths)
    limit = min(5, ndtri(1 - 0.01 / 24))
    for level, amplitude in enumerate((2e-5, 4e-5)):
        for name, draws in (("linear", linear), ("nonlinear", nonlinear[:, level])):
            observed_se = draws.std(axis=0, ddof=1) / np.sqrt(paths)
            rse = observed_se / np.abs(target)
            estimate = draws.mean(axis=0)
            z = (estimate - target) / reference_se
            print(
                f"O4 {name} sigma={amplitude:g}, estimate={estimate.tolist()}, "
                f"target={target.tolist()}, SE={observed_se.tolist()}, z={z.tolist()}, "
                f"max RSE={max(rse):.3%}, limit={limit:.6g}"
            )
            assert np.max(np.abs(z)) <= limit
            assert np.max(rse) <= 0.04

    bias = _bias(nonlinear, linear)
    low, high = bias.mean(axis=0)
    observed_se = bias.std(axis=0, ddof=1) / np.sqrt(paths)
    rse = observed_se / np.abs((low, high))
    ratio = high / low
    delta = (bias[:, 1] - ratio * bias[:, 0]) / low
    se = delta.std(ddof=1) / np.sqrt(paths)
    ci = ratio + np.array([-1, 1]) * ndtri(0.995) * se
    print(
        f"O4 covariance bias={low:+.9g},{high:+.9g}, SE={observed_se.tolist()}, "
        f"max RSE={max(rse):.3%}, ratio={ratio:.9g}, SE={se:.6g}, 99% CI={ci.tolist()}"
    )
    assert np.max(rse) <= 0.04
    assert 3.6 <= ci[0] <= ci[1] <= 4.4


def _arrival(history, h):
    marker = np.flatnonzero((history[:-1] < 0.2) & (history[1:] >= 0.2))
    if not len(marker):
        return None
    i = marker[0]
    return h * (i + (0.2 - history[i]) / (history[i + 1] - history[i]))


def _pulse_speed(n, h, horizon):
    length = 48
    model = spde.StochasticOregonator(1, length, n, h, sigma=(0, 0))
    x = length * jnp.arange(n) / n
    distance = (x - 12 + length / 2) % length - length / 2
    centre = model.equilibrium[0]
    initial = jnp.stack(
        (centre + 0.9 * jnp.exp(-((distance / 0.8) ** 2)), jnp.full((n,), centre))
    )
    key = jax.random.key(101019020)
    sensors = jnp.array((3 * n // 8, n // 2))

    def observe(state, _):
        result = model(state, key=key)
        return result, result[0, sensors]

    def record(state):
        return jax.lax.scan(observe, state, None, length=round(horizon / h))[1]

    traces = np.concatenate(
        (np.asarray(initial[0, sensors])[None], np.asarray(jax.jit(record)(initial)))
    )
    front, rear = (_arrival(trace, h) for trace in traces.T)
    if front is None or rear is None or rear <= front:
        return None, front, rear
    return 6 / (rear - front), front, rear


@pytest.mark.slow
@requires_x64
def test_oregonator_pulse_speed_diagnostic():
    """Follow threshold arrivals on independent time and spatial ladders."""
    for horizon, configs in (
        (
            8,
            (
                (512, 1 / 100),
                (512, 1 / 200),
                (512, 1 / 400),
                (128, 1 / 400),
                (256, 1 / 400),
            ),
        ),
        (
            10,
            (
                (4096, 1 / 400),
                (4096, 1 / 800),
                (4096, 1 / 1600),
                (1024, 1 / 1600),
                (2048, 1 / 1600),
            ),
        ),
    ):
        speeds = {}
        for n, h in configs:
            speed, t18, t24 = _pulse_speed(n, h, horizon)
            speeds[n, h] = speed
            print(
                f"Pulse T={horizon} N={n}, h={h:g}: speed={speed}, t18={t18}, t24={t24}"
            )
        ladders = (("time", configs[:3]), ("space", configs[3:] + configs[2:3]))
        for label, sequence in ladders:
            estimates = [speeds[config] for config in sequence]
            changes = [
                None if a is None or b is None else b - a
                for a, b in zip(estimates[:-1], estimates[1:], strict=True)
            ]
            print(f"Pulse T={horizon} {label} refinement changes={changes}")


@pytest.mark.slow
@requires_x64
def test_oregonator_hopf_reduction_diagnostic():
    """Project the cubic and locate an operational finite-epsilon canard bracket."""
    f, s, jacobian, _ = _hopf((2, 2.4))
    right, adjoint, omega, g21, _, _ = _hopf_coefficients(s, f, jacobian)
    diffusion = np.vdot(adjoint, np.diag(DIFFUSION) @ right)
    gamma = np.vdot(adjoint, adjoint).real
    print(
        f"Hopf e={right.tolist()}, adjoint={adjoint.tolist()}, "
        f"normalisation={np.vdot(adjoint, right)}, omega={omega:.9g}"
    )
    print(f"Hopf diffusion={diffusion}, cubic={g21 / 2}, Gamma={gamma:.12g}")
    offsets = (
        0.0005,
        0.001,
        0.002,
        0.004,
        0.008,
        0.016,
        0.032,
        0.064,
        0.128,
        0.192,
        0.256,
        0.384,
    )
    small, large = [], None
    for offset in offsets:
        parameter = f - offset
        rest = _fixed_point(parameter)
        result = solve_ivp(
            lambda _t, state, f=parameter: _reaction(state, f, 0),
            (0, 600),
            (rest + 0.001, rest),
            method="DOP853",
            t_eval=np.linspace(570, 600, 1_201),
            rtol=2e-9,
            atol=1e-11,
        )
        amplitude = float(np.ptp(result.y[0])) if result.success else float("nan")
        roots = np.linalg.eigvals(_analytic_jacobian(rest, parameter, 0))
        growth = float(np.max(roots.real))
        print(
            f"Canard scan f_H−f={offset:g}: "
            f"peak-to-peak u={amplitude:.9g}, mu={growth:.9g}"
        )
        if amplitude < 0.01 and large is None:
            small.append((offset, growth))
        if amplitude > 0.2 and large is None:
            large = offset
    if small and large is not None:
        print(
            f"Canard growth bracket f_H−f in [{small[-1][0]:g}, {large:g}] "
            f"at epsilon={EPSILON}"
        )
    else:
        print("Canard growth bracket unresolved on the registered offsets.")
    for offset, growth in small:
        if growth > 0:
            scaling = tuple(growth ** (1 - d / 4) for d in (1, 2, 3))
            print(f"Small-cycle f_H−f={offset:g}: formal sigma/sigma_tilde={scaling}")
