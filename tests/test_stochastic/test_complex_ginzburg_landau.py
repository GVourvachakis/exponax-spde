"""Frozen #189 gates for complex amplitude dynamics and modal covariance."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm
from scipy.special import hyp1f1, ndtri
from test_block_linear import LENGTH, normwise, requires_x64, roll_step

import exponax_spde as spde
from exponax_spde.noise import Matern, Modes
from exponax_spde.stepper._block_linear import _roll_blocks

PATHS = 32_768
BATCH = 256
Z_LIMIT = min(5, ndtri(1 - 0.01 / (2 * 35)))
H = 1 / 4
MODES = ((0,), (1,), (4,))
POWER = (0.75, 1.0, 1.25)
OPTIONS = dict(mu=-0.5, alpha=2, beta=0.4, g=0, sigma=0.5, mean_noise=True)


def linear_preset(h):
    return spde.StochasticComplexGinzburgLandau(
        1, LENGTH, 8, h, noise_spectrum=Modes(MODES, POWER, reflect=False), **OPTIONS
    )


def moment_gate(batches, targets, variances, names):
    total = np.zeros_like(targets)
    squares = np.zeros_like(targets)
    for products in batches:
        total += products.sum(axis=0)
        squares += (products**2).sum(axis=0)
    estimate = total / PATHS
    measured_se = np.sqrt((squares / PATHS - estimate**2) / (PATHS - 1))
    expected_se = np.sqrt(variances / PATHS)
    z = (estimate - targets) / expected_se
    nonzero = targets != 0
    relative_se = measured_se[nonzero] / np.abs(estimate[nonzero])
    print(f"max |z|={max(np.abs(z)):.6f}/{Z_LIMIT:.6f}, max RSE={max(relative_se):.3%}")
    for name, value, target, se, empirical, zk in zip(
        names, estimate, targets, expected_se, measured_se, z, strict=True
    ):
        print(
            f"{name}: {value:.9g}, target {target:.9g}, SE {se:.6g}, "
            f"observed SE {empirical:.6g}, z {zk:+.6f}"
        )
    assert max(np.abs(z)) <= Z_LIMIT
    assert max(relative_se) <= 0.04


def advance_ensemble(step, seed):
    key = jax.random.key(seed)
    return jax.jit(
        jax.vmap(
            lambda state, i: step.step_fourier(state, key=jax.random.fold_in(key, i))
        )
    )


def raw_modes(coords):
    dc, cosine, sine, nyquist = coords.transpose(1, 0, 2)
    return np.stack(
        (
            dc,
            (cosine - 1j * sine) / math.sqrt(2),
            np.zeros_like(dc),
            np.zeros_like(dc),
            nyquist,
        ),
        axis=-1,
    ) * (8 / math.sqrt(LENGTH))


def real_modes(raw):
    dc, first, _, _, nyquist = raw.transpose(2, 0, 1)
    return np.stack(
        (dc.real, math.sqrt(2) * first.real, -math.sqrt(2) * first.imag, nyquist.real),
        axis=1,
    ) * (math.sqrt(LENGTH) / 8)


def complex_modes(raw):
    return (raw[:, 0, [0, 1, 4]] + 1j * raw[:, 1, [0, 1, 4]]) * math.sqrt(LENGTH) / 8


@pytest.mark.slow
@requires_x64
@pytest.mark.parametrize("stationary", [True, False], ids=["stationary", "zero"])
def test_cgl_modal_law(stationary):
    r"""C1/C2. Check circular complex amplitude powers, cross moments and lag.

    Real cosine and sine coefficients each have q_R/(−2λ) stationary
    variance, or that times 1−exp(2λh) for the kick, with λ=μ−k².
    Real rFFT imposes the N/√L and N/√(2L) coordinate factors. The
    complex mode has twice the real-coordinate power and its proper
    complex Gaussian lag has analytic product variance using Wick's rule.
    """
    step = linear_preset(H)
    k = np.array([0, 1, 1, 4])
    rate = OPTIONS["sigma"] ** 2 * np.array(POWER)[[0, 1, 1, 2]] / 2
    lam = OPTIONS["mu"] - k**2
    invariant = rate / (-2 * lam)
    v = invariant if stationary else invariant * -np.expm1(2 * lam * H)
    names = [
        f"{coord} {part}"
        for coord in ("DC", "cos1", "sin1", "Nyquist")
        for part in ("Re", "Im")
    ]
    targets = np.repeat(v, 2)
    variances = 2 * targets**2
    p = 2 * invariant[[0, 1, 3]]
    z = np.exp((-1.5 - 2j) * H)
    if stationary:
        names += [
            "DC cross",
            "cos1 cross",
            "sin1 cross",
            "Nyquist cross",
            "DC complex power",
            "mode 1 complex power",
            "Nyquist complex power",
            "mode 1 lag real",
            "mode 1 lag imaginary",
        ]
        targets = np.r_[targets, np.zeros(4), p, z.real, z.imag]
        variances = np.r_[
            variances,
            v**2,
            p**2,
            np.array([z.real, z.imag]) ** 2 + (1 - abs(z) ** 2) / 2,
        ]

    rng = np.random.default_rng(950101)
    advance = advance_ensemble(step, 950102 if stationary else 950103)

    def products():
        for start in range(0, PATHS, BATCH):
            initial = (
                raw_modes(
                    rng.standard_normal((BATCH, 4, 2)) * np.sqrt(invariant[:, None])
                )
                if stationary
                else np.zeros((BATCH, 2, 5), dtype=np.complex128)
            )
            after = np.asarray(advance(initial, jnp.arange(start, start + BATCH)))
            assert np.all(after[..., 2:4] == 0)
            assert np.all(after[..., [0, -1]].imag == 0)
            coordinates = real_modes(after)
            marginal = (coordinates**2).reshape(BATCH, -1)
            if not stationary:
                yield marginal
                continue
            cross = coordinates[..., 0] * coordinates[..., 1]
            complex_after = complex_modes(after)
            lag = complex_after[:, 1] * complex_modes(initial)[:, 1].conj() / p[1]
            yield np.column_stack(
                (marginal, cross, np.abs(complex_after) ** 2, lag.real, lag.imag)
            )

    moment_gate(products(), targets, variances, names)


@pytest.mark.slow
@requires_x64
def test_roll_stationary_covariance():
    r"""N. A proper complex Fourier pair has covariance −q_R(2B)⁻¹.

    For the 2-D raw Fourier transform the real-space white noise FFT
    contributes N² and the cell-volume factor is N²/L². Dividing by
    N²/L produces orthonormal coefficients. Real and imaginary parts
    then have covariance blocks Re S/2 and ±Im S/2.
    """
    n = 8
    symbol = _roll_blocks(n, LENGTH, -1)
    power = np.zeros_like(symbol)
    power[1, 1] = 0.5 * np.eye(2)
    step = roll_step(n, 1 / 8, symbol, power)
    analytic_block = np.array([[-6, -4j], [4j, -6]])
    covariance = -0.5 * np.linalg.inv(2 * analytic_block)
    real_covariance = 0.5 * np.block(
        [[covariance.real, -covariance.imag], [covariance.imag, covariance.real]]
    )
    i, j = np.tril_indices(4)
    targets = real_covariance[i, j]
    variances = real_covariance[i, i] * real_covariance[j, j] + targets**2
    names = [f"coordinate covariance {a},{b}" for a, b in zip(i, j, strict=True)]
    factor = np.linalg.cholesky(covariance)
    rng = np.random.default_rng(950104)
    advance = advance_ensemble(step, 950105)

    def products():
        for start in range(0, PATHS, BATCH):
            z = (
                rng.standard_normal((BATCH, 2)) + 1j * rng.standard_normal((BATCH, 2))
            ) / math.sqrt(2)
            initial = np.zeros((BATCH, 2, n, n // 2 + 1), dtype=complex)
            initial[:, :, 1, 1] = (z @ factor.T) * (n**2 / LENGTH)
            final = np.asarray(advance(initial, jnp.arange(start, start + BATCH)))[
                :, :, 1, 1
            ]
            coords = np.column_stack((final.real, final.imag)) * (LENGTH / n**2)
            yield coords[:, i] * coords[:, j]

    moment_gate(products(), targets, variances, names)


def initial_amplitude(n):
    x = np.arange(n) * LENGTH / n
    return (0.3 + 0.12 * np.cos(x) + 0.04 * np.cos(5 * x)) + 1j * (
        0.2 + 0.15 * np.sin(2 * x) - 0.035 * np.sin(5 * x)
    )


def channels(amplitude):
    return jnp.stack((amplitude.real, amplitude.imag))


def complex_step_oracle(initial, order, dt):
    n = len(initial)
    k = np.fft.fftfreq(n, 1 / n)
    mask = np.abs(k) <= 3
    a = dt * (-0.3 - (1 + 0.6j) * k**2)

    def forcing(mode):
        values = np.fft.ifft(mode * mask)
        return mask * np.fft.fft(-(1 + 0.4j) * np.abs(values) ** 2 * values)

    def weight(j, value):
        return dt * hyp1f1(1, j + 1, value) / math.factorial(j)

    y = np.fft.fft(initial)
    f = forcing(y)
    e = np.exp(a)
    k1, k2, k3 = (weight(j, a) for j in (1, 2, 3))
    if order == 1:
        return np.fft.ifft(e * y + k1 * f)
    if order == 2:
        predictor = e * y + k1 * f
        return np.fft.ifft(predictor + k2 * (forcing(predictor) - f))

    half_e = np.exp(a / 2)
    half_k = weight(1, a / 2) / 2
    first = half_e * y + half_k * f
    mid = forcing(first)
    if order == 3:
        last = e * y + k1 * (2 * mid - f)
        middle = 2 * mid
    else:
        extra = forcing(half_e * y + half_k * mid)
        last = half_e * first + half_k * (2 * extra - f)
        middle = mid + extra
    return np.fft.ifft(
        e * y
        + (k1 - 3 * k2 + 4 * k3) * f
        + (2 * k2 - 4 * k3) * middle
        + (4 * k3 - k2) * forcing(last)
    )


@pytest.mark.parametrize("order", range(1, 5))
@requires_x64
def test_public_complex_step_oracle(order):
    """C3. A complex scalar Fourier oracle with independent phi evaluations."""
    dt, n = 1 / 16, 16
    step = spde.StochasticComplexGinzburgLandau(
        1, LENGTH, n, dt, mu=-0.3, alpha=0.6, beta=0.4, sigma=0, order=order
    )
    initial = initial_amplitude(n)
    expected = complex_step_oracle(initial, order, dt)
    y = channels(initial)
    a, b = jax.jit(lambda y, k: step(y, key=k))(y, jax.random.key(950106))
    error = normwise(a + 1j * b, expected, 1e-12)
    x = np.arange(n) * LENGTH / n
    kick = np.stack((0.01 * np.cos(x), 0.02 * np.sin(2 * x)))
    replay = jax.jit(lambda y, z: step.step_with_increment(y, z))
    actual = replay(np.fft.rfft(np.asarray(y)), np.fft.rfft(kick))
    target = np.fft.rfft(np.stack((expected.real, expected.imag)) + kick)
    replay_error = normwise(actual, target, 1e-12)
    print(f"order {order}: complex drift {error:.6g}, supplied-step {replay_error:.6g}")


@requires_x64
def test_cgl_plane_wave_frequency():
    """C4. The exact mode rotates with fixed radius and known frequency."""
    n = 16
    amplitude = math.sqrt(0.5) * np.exp(1j * np.arange(n) * LENGTH / n)
    widths = 2.0 ** -np.arange(4, 8)
    errors = []
    for h in widths:
        step = spde.StochasticComplexGinzburgLandau(
            1, LENGTH, n, h, mu=1.5, alpha=0.6, beta=0.4, sigma=0
        )
        run = jax.jit(spde.stochastic_rollout(step, round(1 / h), include_init=False))
        a, b = np.asarray(run(channels(amplitude), jax.random.key(950107))[-1])
        final = a + 1j * b
        radius_error = np.max(np.abs(np.abs(final) - math.sqrt(0.5)))
        frequency = -np.angle(np.vdot(amplitude, final))
        errors.append(abs(frequency - 0.8))
        print(f"h={h:g}: radius error {radius_error:.6g}, frequency {frequency:.9g}")
        assert radius_error <= h**2
    slope = np.polyfit(np.log(widths), np.log(errors), 1)[0]
    print(f"frequency error slope {slope:.6f}")
    assert 1.8 <= slope <= 2.2


def sideband_rates(alpha, beta, h, mode):
    n = 32
    step = spde.StochasticComplexGinzburgLandau(
        1, 4 * LENGTH, n, h, mu=1, alpha=alpha, beta=beta, sigma=0
    )
    perturbation = jnp.cos(mode * LENGTH * jnp.arange(n) / n)
    initial = channels(jnp.ones(n, dtype=jnp.complex128))
    dirs = jnp.eye(2)[:, :, None] * perturbation
    key = jax.random.key(950108)

    @jax.jit
    @jax.vmap
    def tangent(direction):
        return jax.jvp(lambda u: step(u, key=key), (initial,), (direction,))[1]

    a, b = np.asarray(tangent(dirs)).transpose(1, 0, 2)
    projected = (
        (2 / n) * ((a + 1j * b) @ np.asarray(perturbation)) * np.exp(1j * beta * h)
    )
    jacobian = np.stack((projected.real, projected.imag))
    observed = np.log(np.max(np.abs(np.linalg.eigvals(jacobian)))) / h
    k_sq = (mode / 4) ** 2
    exact = np.max(
        np.linalg.eigvals(
            [[-k_sq - 2, alpha * k_sq], [-alpha * k_sq - 2 * beta, -k_sq]]
        ).real
    )
    return observed, exact


@pytest.mark.parametrize("beta", [-2, 0.5])
@requires_x64
def test_cgl_benjamin_feir_growth(beta):
    """C5. Check numerical tangent growth in the co-moving phase."""
    for h in (1 / 64, 1 / 128):
        observed, exact = sideband_rates(1, beta, h, 1)
        print(f"beta={beta:g}, h={h:g}: rate {observed:+.9g}, exact {exact:+.9g}")
        assert np.sign(observed) == np.sign(exact)
        assert abs(observed - exact) <= 24 * h**2


@requires_x64
def test_cgl_finite_box_diagnostic():
    """A retained, shorter sideband outside the long-wave unstable band."""
    for h in (1 / 64, 1 / 128):
        observed, exact = sideband_rates(1, -2, h, 6)
        print(f"h={h:g}, k=1.5: rate {observed:+.9g}, exact {exact:+.9g}")


@requires_x64
def test_cgl_coarsening_and_replay():
    """C6. Fine kicks combine with matrix exponential weights."""
    fine, coarse = linear_preset(H / 4), linear_preset(H)
    keys = jax.random.split(jax.random.key(950109), 4)
    kicks = jax.jit(jax.vmap(fine.sample_increment))(keys)
    summed = jax.jit(lambda z: fine.coarsen_increments(z))(kicks)
    expected = np.zeros((2, 5), dtype=complex)
    for j, kick in enumerate(np.asarray(kicks)):
        for k in range(5):
            symbol = np.array([[-0.5 - k**2, 2 * k**2], [-2 * k**2, -0.5 - k**2]])
            expected[:, k] += expm((3 - j) * (H / 4) * symbol) @ kick[:, k]
    error = normwise(summed, expected, 1e-12)
    initial = np.fft.rfft(np.asarray(channels(initial_amplitude(8))))
    advance = jax.jit(lambda u, z: fine.step_with_increment(u, z))
    final = initial
    for kick in kicks:
        final = advance(final, kick)
    replay = jax.jit(lambda u, z: coarse.step_with_increment(u, z))
    result = replay(initial, summed)
    path_error = normwise(result, final, 1e-12)
    np.testing.assert_array_equal(result, replay(initial, summed))
    print(
        f"coarsened increment {error:.6g}, "
        f"coarse trajectory {path_error:.6g}, exact replay"
    )


@pytest.mark.parametrize("d", [1, 2, 3])
def test_cgl_float32_and_float64(d):
    """C7. Advance all supported periodic dimensions in each precision."""
    step = spde.StochasticComplexGinzburgLandau(
        d, LENGTH, 8, 1 / 16, alpha=0.6, beta=0.4
    )
    state = jnp.broadcast_to(
        jnp.asarray([0.2, 0.1]).reshape((2,) + (1,) * d), (2,) + (8,) * d
    )
    key = jax.random.fold_in(jax.random.key(950110), d)
    result = jax.jit(lambda y, k: step(y, key=k))(state, key)
    assert result.dtype == state.dtype and result.shape == state.shape
    assert np.isfinite(np.asarray(result)).all()


def test_cgl_rough_noise_warning():
    with pytest.warns(spde.NoiseRegularityWarning, match="require renormalisation"):
        spde.StochasticComplexGinzburgLandau(
            2, LENGTH, 8, 1 / 16, noise_spectrum=Matern(0)
        )
