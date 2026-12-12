"""Frozen #187 gates for the two real amplitude channels."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import hyp1f1, ndtri

import exponax_spde as spde
from exponax_spde.noise import Modes

LENGTH = 2 * math.pi
PATHS = 16_384
BATCH = 256
Z_LIMIT = min(5, ndtri(1 - 0.01 / (2 * 60)))
MODES = ((0,), (1,), (2,), (4,))
POWER = (0.75, 0.5, 1.0, 1.25)
COORDINATES = ("DC", "cos1", "sin1", "cos2", "sin2", "Nyquist")
requires_x64 = pytest.mark.skipif(not jax.config.x64_enabled, reason="Float64 gate.")


def normwise(actual, expected):
    expected = np.asarray(expected)
    error = np.max(np.abs(np.asarray(actual) - expected))
    scale = np.max(np.abs(expected))
    assert error <= 1e-12 * scale
    return float(error / scale if scale else error)


def raw_modes(coordinates):
    """Convert six real L2 Fourier coordinates to the five stored rFFT modes."""
    dc, cos1, sin1, cos2, sin2, nyquist = np.moveaxis(coordinates, 1, 0)
    return (
        np.stack(
            (
                dc,
                (cos1 - 1j * sin1) / math.sqrt(2),
                (cos2 - 1j * sin2) / math.sqrt(2),
                np.zeros_like(dc),
                nyquist,
            ),
            axis=-1,
        )
        * 8
        / math.sqrt(LENGTH)
    )


def real_modes(raw):
    dc, first, second, _, nyquist = np.moveaxis(raw, -1, 0)
    pair_scale = math.sqrt(2)
    return (
        np.stack(
            (
                dc.real,
                first.real * pair_scale,
                -first.imag * pair_scale,
                second.real * pair_scale,
                -second.imag * pair_scale,
                nyquist.real,
            ),
            axis=1,
        )
        * math.sqrt(LENGTH)
        / 8
    )


@pytest.mark.slow
@requires_x64
@pytest.mark.parametrize("circular", [False, True], ids=["independent", "circular"])
@pytest.mark.parametrize("stationary", [False, True], ids=["zero", "stationary"])
def test_amplitude_linear_modal_law(circular, stationary):
    """G1/G2. Modal OU powers in the real orthonormal Fourier basis.

    At g=0 the deterministic map multiplies by exp(h lambda). For
    input covariance Q the kick has power Q times the integral of
    exp(2s lambda), so Q/(-2 lambda) is invariant at every h. The raw
    real rFFT uses N/sqrt(L) on DC and Nyquist and N/sqrt(2L) per part
    on a pair. This accounts for both the mesh-volume and conjugacy
    factors. Circular coordinates each carry half the complex rate.
    """
    dt, mu = 0.5, -0.5
    spectrum = Modes(MODES, POWER, reflect=False)
    options = (
        dict(noise_factor=((0.5, 0), (0, 0.5)), noise_spectrum=spectrum)
        if circular
        else dict(sigma=(0.25, 0.5), noise_spectrum=(spectrum, spectrum))
    )
    step = spde.StochasticRealGinzburgLandau(
        1, LENGTH, 8, dt, mu=mu, g=0, mean_noise=True, **options
    )
    rates = np.asarray((0.25, 0.25) if circular else (0.0625, 0.25))
    k = np.array([0, 1, 1, 2, 2, 4])
    power = np.asarray(POWER)[[0, 1, 1, 2, 2, 3]]
    lam = mu - 4 * k**2
    invariant = power[:, None] * rates / (-2 * lam[:, None])
    variance = invariant if stationary else invariant * -np.expm1(2 * lam[:, None] * dt)
    rng = np.random.default_rng(np.random.SeedSequence([930101, int(circular)]))
    key = jax.random.fold_in(jax.random.key(930102), int(circular))
    key = jax.random.fold_in(key, int(stationary))

    @jax.jit
    @jax.vmap
    def advance(initial, path):
        return step.step_fourier(initial, key=jax.random.fold_in(key, path))

    totals = np.zeros((len(k), 3 if circular else 2))
    squares = np.zeros_like(totals)
    for begin in range(0, PATHS, BATCH):
        initial = (
            raw_modes(rng.standard_normal((BATCH, len(k), 2)) * np.sqrt(invariant))
            if stationary
            else np.zeros((BATCH, 2, 5), dtype=np.complex128)
        )
        result = np.asarray(advance(initial, jnp.arange(begin, begin + BATCH)))
        assert np.all(result[..., 3] == 0)
        assert np.all(result[..., [0, -1]].imag == 0)
        coordinates = real_modes(result)
        products = coordinates**2
        if circular:
            cross = (coordinates[..., 0] * coordinates[..., 1])[..., None]
            products = np.concatenate((products, cross), axis=-1)
        totals += products.sum(axis=0)
        squares += (products**2).sum(axis=0)

    observed = totals / PATHS
    observed_se = np.sqrt((squares / PATHS - observed**2) / (PATHS - 1))
    target = variance
    analytic_se = variance * math.sqrt(2 / PATHS)
    if circular:
        target = np.column_stack((target, np.zeros(len(k))))
        analytic_se = np.column_stack(
            (analytic_se, np.sqrt(np.prod(variance, axis=-1) / PATHS))
        )
    z = (observed - target) / analytic_se
    rse = observed_se[:, :2] / np.abs(observed[:, :2])
    print(f"max |z|={np.max(np.abs(z)):.5f}/{Z_LIMIT:.5f}, max RSE={np.max(rse):.3%}")
    for i, coord in enumerate(COORDINATES):
        for j, member in enumerate(("Re", "Im", "Re·Im")[: target.shape[1]]):
            print(
                f"{coord} {member}: {observed[i, j]:.8g}, "
                f"target {target[i, j]:.8g}, analytic SE {analytic_se[i, j]:.5g}, "
                f"observed SE {observed_se[i, j]:.5g}, z {z[i, j]:+.5f}"
            )
    assert np.max(np.abs(z)) <= Z_LIMIT
    assert np.max(rse) <= 0.04


@requires_x64
def test_complex_etdrk2_oracle():
    """G3. Full complex FFT and analytic phi functions for the masked cubic."""
    n, dt, mu = 16, 1 / 16, -0.3
    x = np.arange(n) * LENGTH / n
    k = np.fft.fftfreq(n, 1 / n)
    mask = np.abs(k) <= 3
    a = 0.3 + 0.12 * np.cos(x) + 0.04 * np.cos(5 * x)
    a = a + 1j * (0.2 + 0.15 * np.sin(2 * x) - 0.035 * np.sin(5 * x))
    u = np.stack((a.real, a.imag))
    z = dt * (mu - 4 * k**2)
    exp_z = np.exp(z)
    phi_1 = np.expm1(z) / z
    phi_2 = hyp1f1(1, 3, z) / 2

    def cubic(state_hat):
        a = np.fft.ifft(mask * state_hat)
        return mask * np.fft.fft(-3 * np.abs(a) ** 2 * a)

    a_hat = np.fft.fft(a)
    start = cubic(a_hat)
    stage = exp_z * a_hat + dt * phi_1 * start
    expected = np.fft.ifft(stage + dt * phi_2 * (cubic(stage) - start))
    step = spde.StochasticRealGinzburgLandau(1, LENGTH, n, dt, mu=mu, sigma=(0, 0))
    advance = jax.jit(lambda u, key: step(u, key=key))
    real, imag = advance(u, jax.random.key(930103))
    err = normwise(real + 1j * imag, expected)
    print(f"complex Fourier ETDRK2 oracle relative error {err:.6g}")


@pytest.mark.parametrize("dt", [1 / 16, 1 / 32])
@requires_x64
def test_uniform_squared_amplitude(dt):
    """G4. The nonlinear uniform complex amplitude has logistic power."""
    step = spde.StochasticRealGinzburgLandau(1, LENGTH, 8, dt, mu=1, sigma=(0, 0))
    initial = jnp.broadcast_to(
        jnp.asarray([3, 4])[:, None] / (5 * math.sqrt(12)), (2, 8)
    )
    rollout = jax.jit(spde.stochastic_rollout(step, round(6 / dt), include_init=False))
    result = np.asarray(rollout(initial, jax.random.key(930104)))
    for time in (1, 6):
        actual = np.sum(result[round(time / dt) - 1] ** 2, axis=0)
        target = 1 / (3 * (1 + 3 * math.exp(-2 * time)))
        error = np.max(np.abs(actual - target))
        print(
            f"h={dt:g}, T={time}: |A|²={actual[0]:.10g}, exact={target:.10g}, "
            f"error={error:.6g}"
        )
        assert error <= dt**2 / 2
        if time == 6:
            assert np.max(np.abs(actual - 1 / 3)) <= abs(target - 1 / 3) + dt**2 / 2


@requires_x64
def test_amplitude_replay_and_coarsening():
    """G5. Same-array replay and independent exact linear kick weights."""
    dt = 1 / 8
    kw = dict(mu=-0.5, g=0, mean_noise=True, sigma=(0.25, 0.5))
    fine = spde.StochasticRealGinzburgLandau(1, LENGTH, 8, dt, **kw)
    coarse = spde.StochasticRealGinzburgLandau(1, LENGTH, 8, 4 * dt, **kw)
    keys = jax.random.split(jax.random.key(930105), 4)
    kicks = jax.jit(jax.vmap(fine.sample_increment))(keys)
    combine = jax.jit(lambda kicks: fine.coarsen_increments(kicks))(kicks)
    k = np.arange(5)
    weights = np.exp(np.arange(3, -1, -1)[:, None] * dt * (-0.5 - 4 * k**2))
    target = np.sum(np.asarray(kicks) * weights[:, None, :], axis=0)
    kick_error = normwise(combine, target)

    x = np.arange(8) * LENGTH / 8
    initial = np.fft.rfft(np.stack((0.2 + 0.1 * np.cos(x), 0.1 + 0.1 * np.sin(x))))
    fine_step = jax.jit(lambda u, kick: fine.step_with_increment(u, kick))
    coarse_step = jax.jit(lambda u, kick: coarse.step_with_increment(u, kick))
    final = initial
    for kick in kicks:
        final = fine_step(final, kick)
    coupled = coarse_step(initial, combine)
    error = normwise(coupled, final)
    np.testing.assert_array_equal(coupled, coarse_step(initial, combine))
    print(
        f"combined kick relative error {kick_error:.6g}; "
        f"coarse/fine {error:.6g}; replay exact"
    )


@pytest.mark.parametrize("d", [2, 3])
def test_amplitude_dimensions_float32_and_float64(d):
    """G6. The isotropic diagonal preset uses the inherited grid support."""
    step = spde.StochasticRealGinzburgLandau(d, LENGTH, 8, 1 / 16)
    u = jnp.broadcast_to(
        jnp.asarray([0.2, 0.1]).reshape((2,) + (1,) * d), (2,) + (8,) * d
    )
    key = jax.random.fold_in(jax.random.key(930106), d)
    result = jax.jit(lambda u, k: step(u, key=k))(u, key)
    assert result.dtype == u.dtype
    assert result.shape == u.shape
    assert np.isfinite(np.asarray(result)).all()


def test_swift_hohenberg_linear_consistency_diagnostic():
    """Compare linear symbols and the finite-annulus sum with its local limit."""
    q = np.arange(-2, 3)
    lorentzian = 1 / (2 * (1 + 4 * q**2))
    for epsilon in (1 / 8, 1 / 16, 1 / 32):
        k = 1 + epsilon * q
        scaled = epsilon**2 / (2 * (epsilon**2 + (1 - k**2) ** 2))
        relative = np.abs(scaled / lorentzian - 1)
        print(
            f"epsilon={epsilon:g}: maximum Lorentzian relative difference "
            f"{max(relative):.5g}"
        )

    r_abs = 2.0 ** -np.arange(4, 11, 2)
    radial = np.pi / (2 * np.sqrt(r_abs))
    for resolution in (32, 64, 128):
        k = np.arange(-2 * resolution, 2 * resolution + 1) / resolution
        radius_sq = k[:, None] ** 2 + k[None, :] ** 2
        ring = radius_sq[(radius_sq >= 0.75**2) & (radius_sq <= 1.25**2)]
        sums = np.array(
            [
                np.sum(1 / (r + (1 - ring) ** 2)) / (2 * np.pi * resolution**2)
                for r in r_abs
            ]
        )
        slope = np.polyfit(np.log(r_abs), np.log(sums), 1)[0]
        print(
            f"dk=1/{resolution}: sums {sums.tolist()}, "
            f"radial fractions {(sums / radial).tolist()}, slope={slope:.6f}"
        )


@pytest.mark.slow
@requires_x64
def test_swift_hohenberg_envelope_diagnostic():
    """Deterministic finite-grid illustration, not proof of continuum reduction."""
    for i, epsilon in enumerate((1 / 8, 1 / 16, 1 / 32)):
        n, h = round(32 / epsilon), 1 / 8
        X = jnp.arange(n) * LENGTH / n
        carrier = jnp.exp(1j * X / epsilon)
        a = 0.25 + 0.1 * jnp.exp(1j * X)
        start = jnp.stack((a.real, a.imag))
        swift = spde.StochasticSwiftHohenberg(
            1,
            LENGTH / epsilon,
            n,
            h,
            reactivity=epsilon**2,
            critical_number=1,
            polynomial_coefficients=(0, 0, 0, -1),
            order=2,
            sigma=0,
        )
        envelope = spde.StochasticRealGinzburgLandau(
            1,
            LENGTH,
            n,
            epsilon**2 * h,
            mu=1,
            sigma=(0, 0),
        )
        steps = round(1 / epsilon**2)
        key = jax.random.fold_in(jax.random.key(930107), i)
        swift_run = jax.jit(spde.stochastic_rollout(swift, steps, include_init=False))
        amplitude_run = jax.jit(
            spde.stochastic_rollout(envelope, steps, include_init=False)
        )
        field = np.asarray(
            swift_run(2 * epsilon * (a * carrier).real[None], key)[-1, 0]
        )
        real, imag = amplitude_run(start, key)[-1]
        reconstructed = np.asarray(2 * epsilon * ((real + 1j * imag) * carrier).real)
        rms = np.sqrt(np.mean((field - reconstructed) ** 2))
        relative = rms / np.sqrt(np.mean(field**2))
        print(
            f"epsilon={epsilon:g}, N={n}: defect RMS {rms:.7g}, relative {relative:.7g}"
        )
