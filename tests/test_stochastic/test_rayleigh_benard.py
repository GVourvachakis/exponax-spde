"""Registered deterministic gates and random-number diagnostic for #191."""

from itertools import combinations, product

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from scipy.linalg import block_diag, expm, solve_continuous_lyapunov
from scipy.stats import norm

from exponax_spde import StochasticRayleighBenard
from exponax_spde.noise import Modes

LENGTH = 2 * np.sqrt(2)
RA_CRITICAL = 27 * np.pi**4 / 4
H = 1 / 256
GRID = (2, 32, 16)
FORCED = tuple(product((1, 2), repeat=2))
POWER = 0.36


def _relative(value, reference):
    return float(np.max(np.abs(value - reference)) / np.max(np.abs(reference)))


def _block(prandtl, rayleigh, j, n):
    k = 2 * np.pi * j / LENGTH
    d = k**2 + (n * np.pi) ** 2
    return np.array([[-prandtl * d, prandtl * rayleigh * k], [k / d, -d]]), k, d


def _model(prandtl, rayleigh, sigma=0.0):
    return StochasticRayleighBenard(
        2,
        LENGTH,
        GRID[1],
        H,
        num_vertical_points=GRID[2],
        prandtl=prandtl,
        rayleigh=rayleigh,
        nonlinear=False,
        sigma=sigma,
        noise_spectrum=Modes(FORCED),
    )


def _extract(state, j, n):
    omega, theta = state[:, j, n - 1]
    return np.sqrt(2) * jnp.array([omega.real, -theta.imag, -omega.imag, -theta.real])


def _unit_pairs(j, n):
    columns = np.zeros((4, 2, GRID[1] // 2 + 1, GRID[2]), dtype=complex)
    columns[0, 0, j, n - 1] = 1 / np.sqrt(2)
    columns[1, 1, j, n - 1] = -1j / np.sqrt(2)
    columns[2, 0, j, n - 1] = -1j / np.sqrt(2)
    columns[3, 1, j, n - 1] = -1 / np.sqrt(2)
    return columns


@pytest.mark.parametrize("prandtl", [1.0, 10.0])
@pytest.mark.parametrize("ratio", [0.9, 1.0, 1.1])
def test_r1_dispersion(prandtl, ratio):
    """The two diffusion rates and coupling yield the registered roots."""
    rayleigh = ratio * RA_CRITICAL
    model = _model(prandtl, rayleigh)
    modes = tuple(product((1, 2, 3), (1, 2)))
    columns = jnp.concatenate([_unit_pairs(*mode) for mode in modes])
    get_tendency = jax.jit(jax.vmap(model.fourier_tendency))
    advance = jax.jit(
        jax.vmap(lambda state: model.step_with_increment(state, jnp.zeros_like(state)))
    )
    propagated, derivatives = advance(columns), get_tendency(columns)
    normwise = entrywise = growth = 0.0
    neutral = []
    for i, (j, n) in enumerate(modes):
        block, k, d = _block(prandtl, rayleigh, j, n)
        neutral.append(d**3 / k**2)
        extract = jax.vmap(lambda value, j=j, n=n: _extract(value, j, n))
        actual = np.asarray(extract(propagated[4 * i : 4 * (i + 1)])).T
        reference = block_diag(expm(H * block), expm(H * block))
        normwise = max(normwise, _relative(actual, reference))
        nz = reference != 0
        entrywise = max(entrywise, np.max(np.abs(actual[nz] / reference[nz] - 1)))
        generator = np.asarray(extract(derivatives[4 * i : 4 * (i + 1)])).T
        target_trace = -(1 + prandtl) * d / 2
        gap = np.sqrt((1 - prandtl) ** 2 * d**2 / 4 + prandtl * rayleigh * k**2 / d)
        expected = np.sort(np.tile([target_trace - gap, target_trace + gap], 2))
        roots = np.sort(np.linalg.eigvals(generator))
        scale = (
            max(d, prandtl * d)
            if (j, n, ratio) == (1, 1, 1)
            else np.max(np.abs(expected))
        )
        growth = max(growth, np.max(np.abs(roots - expected)) / scale)
        if (j, n) == (1, 1):
            if ratio == 1:
                assert abs(roots[-1]) / scale <= 1e-12
            else:
                assert np.sign(roots[-1]) == np.sign(ratio - 1)
    assert np.argmin(neutral) == 0
    assert neutral[0] == pytest.approx(RA_CRITICAL, rel=1e-14)
    print(
        f"R1 Pr={prandtl:g} ratio={ratio:g} map={normwise:.16g} "
        f"entry={entrywise:.16g} growth={growth:.16g}"
    )
    assert normwise <= 1e-12
    assert entrywise <= 1e-10
    assert growth <= 1e-12


def test_r1_shear():
    """Streamfunction vanishes at both plates, allowing shear with zero net momentum."""
    model = _model(10.0, RA_CRITICAL)
    z = (np.arange(GRID[2]) + 0.5) / GRID[2]
    state = jnp.broadcast_to(
        jnp.stack([np.sin(np.pi * z), np.sin(2 * np.pi * z)])[:, None], GRID
    )
    dt_rates = H * np.array([10 * np.pi**2, 4 * np.pi**2])
    expected = np.asarray(state) * np.exp(-dt_rates[:, None, None])
    coefficients = model.to_coefficients(state)
    stepped = jax.jit(lambda u, kick: model.step_with_increment(u, kick))(
        coefficients, jnp.zeros_like(coefficients)
    )
    actual = np.asarray(model.to_physical(stepped))
    u, w = np.asarray(jax.jit(lambda u: model.velocity(u))(state))
    reference_u = np.broadcast_to(np.cos(np.pi * z) / np.pi, u.shape)
    shear = _relative(u, reference_u)
    damping = _relative(actual, expected)
    print(f"R1 shear={shear:.16g} damping={damping:.16g} bulk={abs(u.mean()):.16g}")
    assert shear <= 1e-12
    assert damping <= 1e-12
    assert np.max(np.abs(w)) <= 1e-12
    assert abs(u.mean()) <= 1e-12


def _quadrature(block, time, count):
    nodes, weights = leggauss(count)
    # e^(sA)G G^T e^(sA^T), where G=(sqrt(0.36),0)^T.
    columns = np.stack([expm(s * block)[:, 0] for s in (nodes + 1) * time / 2])
    return (POWER * time / 2) * np.einsum("s,si,sj->ij", weights, columns, columns)


def _collect_pairs(state):
    return jnp.concatenate([_extract(state, *mode) for mode in FORCED])


@pytest.mark.parametrize("steps", [1, 8])
def test_r2_covariance(steps):
    """Compose the linear kick maps, then integrate the independent continuous block."""
    rayleigh = 0.8 * RA_CRITICAL
    model = _model(1.0, rayleigh, sigma=np.sqrt(POWER))
    zero = model.to_coefficients(jnp.zeros(GRID))

    def terminal(normals):
        def step(state, values):
            kick = model.increment_from_normals(values)
            return model.step_with_increment(state, kick), None

        return jax.lax.scan(step, zero, normals)[0]

    derivative = jax.jit(jax.jacrev(lambda noise: _collect_pairs(terminal(noise))))
    linear_map = np.asarray(derivative(jnp.zeros((steps, *GRID)))).reshape(16, -1)
    actual = linear_map @ linear_map.T
    comparisons = [_block(1.0, rayleigh, *mode)[0] for mode in FORCED]
    exact = [_quadrature(block, steps * H, 64) for block in comparisons]
    reference = block_diag(*(c for c in exact for _ in range(2)))
    quadrature = max(
        _relative(_quadrature(block, steps * H, 32), target)
        for block, target in zip(comparisons, exact, strict=True)
    )
    normwise = _relative(actual, reference)
    scale = np.sqrt(np.outer(np.diag(reference), np.diag(reference)))
    scaled = np.max(np.abs(actual - reference) / scale)
    cross = np.max(np.abs(actual[reference == 0])) / np.max(reference)
    assert quadrature <= 1e-14
    assert normwise <= 1e-12
    assert scaled <= 1e-10
    assert cross <= 1e-12

    # A finite-grid unit basis covers every input normal. The block
    # propagator cannot populate an unforced mode that has zero kick.
    unforced = invariant = 0.0
    if steps == 1:
        basis = jnp.eye(np.prod(GRID)).reshape(-1, *GRID)
        mapped = np.array(jax.jit(jax.vmap(model.increment_from_normals))(basis))
        for j, n in FORCED:
            mapped[:, :, j, n - 1] = 0
        unforced = np.max(np.sum(np.abs(mapped) ** 2, axis=0)) / np.max(reference)
        assert unforced <= 1e-12

        columns = jnp.concatenate([_unit_pairs(*mode) for mode in FORCED])
        propagator = jax.jit(jax.vmap(lambda s: model.step_with_increment(s, zero)))
        p = np.asarray(jax.vmap(_collect_pairs)(propagator(columns))).T
        power = np.diag([POWER, 0])
        steady = block_diag(
            *(
                solve_continuous_lyapunov(block, -power)
                for block in comparisons
                for _ in range(2)
            )
        )
        invariant = _relative(p @ steady @ p.T + actual, steady)
        assert invariant <= 1e-12
    print(
        f"R2 steps={steps} covariance={normwise:.16g} scaled={scaled:.16g} "
        f"quadrature={quadrature:.16g} cross={cross:.16g} "
        f"unforced={unforced:.16g} invariant={invariant:.16g}"
    )


def _lorenz_reference(value, linear, step):
    augmented = np.kron(np.diag(np.ones(3), 1), np.eye(3))
    augmented[:3, :3] = step * linear
    full = expm(augmented)[:3]
    propagation, phi1, phi2, phi3 = np.split(full, 4, axis=1)
    half = expm(augmented / 2)[:3]
    half_propagation = half[:, :3]
    half_weight = step * half[:, 3:6]

    def nonlinear(y):
        x, y, z = y
        return np.array([0, -x * z, x * y])

    first = nonlinear(value)
    a = half_propagation @ value + half_weight @ first
    na = nonlinear(a)
    b = half_propagation @ value + half_weight @ na
    nb = nonlinear(b)
    c = half_propagation @ a + half_weight @ (2 * nb - first)
    return propagation @ value + step * (
        (phi1 - 3 * phi2 + 4 * phi3) @ first
        + (2 * phi2 - 4 * phi3) @ (na + nb)
        + (4 * phi3 - phi2) @ nonlinear(c)
    )


def test_r3_lorenz_projection():
    """Project the two Jacobians onto the three harmonics and compare coupled ETDRK4."""
    prandtl, ratio = 10.0, 1.2
    k = np.pi / np.sqrt(2)
    d = k**2 + np.pi**2
    tau = 1 / 64
    model = StochasticRayleighBenard(
        2,
        LENGTH,
        6,
        tau / d,
        num_vertical_points=4,
        prandtl=prandtl,
        rayleigh=ratio * RA_CRITICAL,
        sigma=0,
    )
    linear = np.array(
        [[-prandtl, prandtl, 0], [ratio, -1, 0], [0, 0, -4 * np.pi**2 / d]]
    )
    to_lorenz = np.array(
        [np.pi * k / (np.sqrt(2) * d), np.pi * ratio / np.sqrt(2), -np.pi * ratio]
    )
    # A sine/cosine harmonic times sin(pi*z) has squared norm L/4.
    # The horizontal half spectrum divides the real coefficient by sqrt(2).
    spec_scales = np.array(
        [-d * np.sqrt(LENGTH / 8), np.sqrt(LENGTH / 8), np.sqrt(LENGTH / 2)]
    )
    conversion = spec_scales / to_lorenz

    def encode(state):
        a, b, c = np.asarray(state) * conversion
        coefficients = np.zeros((2, 4, 4), dtype=complex)
        coefficients[0, 1, 0] = -1j * a
        coefficients[1, 1, 0] = b
        coefficients[1, 0, 1] = c
        return coefficients

    def decode(coefficients):
        omega, theta = np.asarray(coefficients)
        return (
            np.array([-omega[1, 0].imag, theta[1, 0].real, theta[0, 1].real])
            / conversion
        )

    # Unaliased midpoint quadrature of the independent analytic trigonometric
    # products. The Jacobian of psi and omega vanishes on the single roll.
    x_angle = 2 * np.pi * np.arange(32)[:, None] / 32
    z_angle = np.pi * (np.arange(32) + 0.5) / 32
    temperature = np.cos(x_angle) * np.sin(z_angle)
    mean_temperature = np.sin(2 * z_angle)

    def projected(value):
        a, b, c = value / to_lorenz
        dx_psi = a * k * temperature
        dz_psi = a * np.pi * np.sin(x_angle) * np.cos(z_angle)
        dx_temp = -b * k * np.sin(x_angle) * np.sin(z_angle)
        dz_temp = np.pi * (
            b * np.cos(x_angle) * np.cos(z_angle) + 2 * c * np.cos(2 * z_angle)
        )
        minus_jacobian = dz_psi * dx_temp - dx_psi * dz_temp
        correction = np.array(
            [
                0,
                4 * np.mean(minus_jacobian * temperature),
                2 * np.mean(minus_jacobian * mean_temperature),
            ]
        )
        return linear @ value + correction * to_lorenz / d

    initial = np.array([0.25, -0.125, 0.05])
    probes = np.vstack([initial, np.eye(3), [0.1, 0.2, -0.3]])
    drift = jax.jit(lambda u: model.fourier_tendency(u))
    drift_error = 0.0
    for value in probes:
        x, y, z = value
        exact = linear @ value + np.array([0, -x * z, x * y])
        expected = projected(value)
        actual = decode(drift(jnp.asarray(encode(value)))) / d
        drift_error = max(
            drift_error, _relative(actual, exact), _relative(expected, exact)
        )
    assert drift_error <= 1e-12

    @jax.jit
    def path(state, kicks):
        def step(state, kick):
            updated = model.step_with_increment(state, kick)
            return updated, updated

        return jax.lax.scan(step, state, kicks)[1]

    indices = np.arange(1, 33)
    fixed = 1e-3 * np.column_stack(
        [np.sin(indices), np.cos(indices), np.zeros_like(indices)]
    )
    errors = []
    for kicks in (np.zeros_like(fixed), fixed):
        reference = initial
        discrepancies = []
        all_modes = np.asarray(
            path(
                jnp.asarray(encode(initial)),
                jnp.asarray(np.stack([encode(k) for k in kicks])),
            )
        )
        for coefficients, kick in zip(all_modes, kicks, strict=True):
            reference = _lorenz_reference(reference, linear, tau) + kick
            actual = decode(coefficients)
            discrepancies.append(
                max(
                    _relative(actual, reference),
                    _relative(coefficients, encode(reference)),
                )
            )
        errors.append(max(discrepancies))
    print(
        f"R3 drift={drift_error:.16g} zero={errors[0]:.16g} supplied={errors[1]:.16g}"
    )
    assert max(errors) <= 1e-12


@pytest.mark.slow
def test_random_number_confirmation():
    """Diagnostic, using the exact covariance and the registered 512 path keys."""
    rayleigh = 0.8 * RA_CRITICAL
    model = _model(1.0, rayleigh, sigma=np.sqrt(POWER))
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.key(191125101), i))(
        jnp.arange(512)
    )
    sample = jax.jit(lambda key: model.sample_increment(key))
    expected = sample(keys[0])
    normals = jax.random.normal(keys[0], GRID, dtype=jnp.float64)
    np.testing.assert_array_equal(
        expected, jax.jit(lambda z: model.increment_from_normals(z))(normals)
    )
    pairs = np.asarray(
        jax.jit(jax.vmap(lambda key: _collect_pairs(model.sample_increment(key))))(keys)
    )
    pairs = pairs.reshape(512, 8, 2)
    covariance = np.stack(
        [
            _quadrature(_block(1.0, rayleigh, *mode)[0], H, 64)
            for mode in FORCED
            for _ in range(2)
        ]
    )
    whitened = np.linalg.solve(np.linalg.cholesky(covariance)[None], pairs[..., None])[
        ..., 0
    ]
    squares = whitened**2
    cross = whitened[..., 0] * whitened[..., 1]
    spread = np.std(squares.mean(axis=(1, 2)), ddof=1)
    assert spread > 0
    observed_rse = spread / (np.sqrt(512) * squares.mean())
    exact_se = np.array([1 / np.sqrt(8192), np.sqrt(2 / 8192), 1 / 64])
    estimates = np.array([whitened.mean(), squares.mean(), cross.mean()])
    halfwidths = norm.ppf(1 - 0.01 / 6) * exact_se
    products = np.array(
        [
            (whitened[:, left, 0] * whitened[:, right, 0]).mean()
            for left, right in combinations(range(8), 2)
        ]
    )
    path_mean_se = np.std(whitened[..., 0].mean(axis=1), ddof=1) / np.sqrt(512)
    print(
        f"DIAGNOSTIC estimates={estimates} exact_se={exact_se} halfwidths={halfwidths}"
    )
    print(
        f"DIAGNOSTIC variance_rse={observed_rse:.16g} "
        f"first_coordinate_se={path_mean_se:.16g}"
    )
    print(
        f"DIAGNOSTIC independent_pair_products={products} "
        f"halfwidth={norm.ppf(1 - 0.01 / 56) / np.sqrt(512):.16g}"
    )
    print(
        f"DIAGNOSTIC pair_means={whitened.mean(axis=0)} "
        f"pair_second_moments={squares.mean(axis=0)}"
    )
    assert observed_rse <= 0.04
