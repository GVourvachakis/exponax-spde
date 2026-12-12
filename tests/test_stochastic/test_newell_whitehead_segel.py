"""Public verification of the anisotropic two-channel roll preset."""

import math
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm
from scipy.special import hyp1f1, ndtri
from test_block_linear import LENGTH, normwise, requires_x64

import exponax_spde as spde
from exponax_spde.noise import Modes

RollStepper = spde.StochasticNewellWhiteheadSegel
H = 1 / 8
PATHS = 65_536
BATCH = 256
Z_LIMIT = min(5, ndtri(1 - 0.01 / (2 * 184)))
BASE_MODES = ((0, 0), (1, 0), (1, 1), (-1, 1))
EVEN_MODES = ((2, 4), (-4, 1), (0, 4), (-4, 4))


def _reference_block(n, q, p):
    diagonal = -1 - 4 * q**2 - p**4
    coupling = 0 if n % 2 == 0 and abs(q) == n // 2 else -4j * q * p**2
    return np.array([[diagonal, coupling], [-coupling, diagonal]])


def _check_planes(values, n, tolerance):
    partners = -np.arange(n) % n
    planes = (0, n // 2) if n % 2 == 0 else (0,)
    return max(
        normwise(values[..., partners, plane].conj(), values[..., plane], tolerance)
        for plane in planes
    )


@pytest.mark.parametrize("n", [7, 8])
@requires_x64
def test_roll_public_realness_and_spectrum(n):
    """R1–R2. Probe the public propagator and verify the rFFT step."""
    h = 1 / 256
    step = RollStepper(2, LENGTH, n, h, mu=-1, g=0, sigma=0.5, mean_noise=True)
    shape = (2, n, n // 2 + 1)
    probe = np.broadcast_to(np.eye(2)[:, :, None, None], (2, *shape))
    zero = jnp.zeros(shape, dtype=jnp.complex128)
    advance = jax.jit(jax.vmap(lambda u: step.step_with_increment(u, zero)))
    modal = np.asarray(advance(jnp.asarray(probe, dtype=zero.dtype)))
    symbol_realness = _check_planes(modal, n, 1e-13)
    propagator = modal.transpose(2, 3, 1, 0)

    q = np.rint(np.fft.fftfreq(n, 1 / n)).astype(int)[:, None]
    p = np.arange(n // 2 + 1)[None, :]
    lambdas = np.stack((-1 - 4 * (q + p**2 / 2) ** 2, -1 - 4 * (q - p**2 / 2) ** 2))
    if n % 2 == 0:
        assert not np.any(propagator[n // 2, :, [0, 1], [1, 0]])
        lambdas[:, n // 2, :] = -1 - 4 * (n // 2) ** 2 - p**4
    expected = np.sort(np.exp(h * np.moveaxis(lambdas, 0, -1)), axis=-1)
    ratios = np.max(np.abs(np.linalg.eigvalsh(propagator) - expected), axis=-1)
    spectrum_error = np.max(ratios / np.max(expected, axis=-1))
    assert spectrum_error <= 1e-13

    initial_key, noise_key = jax.random.split(
        jax.random.fold_in(jax.random.key(970101), n)
    )
    initial = jax.random.normal(initial_key, (2, n, n), dtype=jnp.float64)
    kick = np.asarray(jax.jit(lambda k: step.sample_increment(k))(noise_key))
    physical = np.asarray(jax.jit(lambda u, k: step(u, key=k))(initial, noise_key))
    advance_fourier = jax.jit(lambda u, k: step.step_fourier(u, key=k))
    fourier = np.asarray(advance_fourier(np.fft.rfft2(np.asarray(initial)), noise_key))
    assert np.isrealobj(physical) and np.isfinite(physical).all()
    inverse = np.fft.irfft2(fourier, s=(n, n), axes=(-2, -1))
    physical_error = normwise(physical, inverse, 1e-12)
    planes = max(_check_planes(values, n, 1e-12) for values in (kick, fourier))
    roundtrip = max(
        normwise(
            np.fft.rfft2(np.fft.irfft2(values, s=(n, n), axes=(-2, -1))),
            values,
            1e-12,
        )
        for values in (kick, fourier)
    )
    print(
        f"R1 N={n}: propagator conjugacy {symbol_realness:.6g}, planes {planes:.6g}, "
        f"FFT round trip {roundtrip:.6g}, real step {physical_error:.6g}"
    )
    print(f"R2 N={n}: relative propagator eigenvalue error {spectrum_error:.6g}")


def _modal_covariance(n, mode, stationary):
    block = _reference_block(n, *mode)
    power = 0.5**2 / 2
    if stationary:
        return -power * np.linalg.inv(2 * block)
    nodes, weights = np.polynomial.legendre.leggauss(48)
    covariance = np.zeros_like(block, dtype=complex)
    for node, weight in zip(nodes, weights, strict=True):
        transition = expm((H / 2) * (1 + node) * block)
        covariance += ((H / 2) * weight * power) * (transition @ transition.conj().T)
    return covariance


def _real_covariance(covariance, self_conjugate):
    if self_conjugate:
        return covariance.real
    real, imag = covariance.real, covariance.imag
    return np.block([[real, -imag], [imag, real]]) / 2


def _stored_partner(n, q, p):
    antipode = ((-q) % n, (-p) % n)
    return antipode if antipode[1] <= n // 2 else None


def _covariance_case(n, modes, stationary):
    positions, factors, names, targets, variances = [], [], [], [], []
    unforced = np.ones((n, n // 2 + 1), dtype=bool)
    for q, p in modes:
        position = (q % n, p)
        partner = _stored_partner(n, q, p)
        self_conjugate = position == partner
        covariance = _real_covariance(
            _modal_covariance(n, (q, p), stationary), self_conjugate
        )
        i, j = np.tril_indices(len(covariance))
        target = covariance[i, j]
        positions.append((position, partner, i, j))
        factors.append(np.linalg.cholesky(covariance) if stationary else None)
        targets.extend(target)
        variances.extend(covariance[i, i] * covariance[j, j] + target**2)
        names.extend(f"({q},{p}) [{a},{b}]" for a, b in zip(i, j, strict=True))
        unforced[position] = False
        if partner is not None:
            unforced[partner] = False
    return positions, factors, names, np.array(targets), np.array(variances), unforced


def _initial_raw(n, positions, factors, rng):
    initial = np.zeros((BATCH, 2, n, n // 2 + 1), dtype=complex)
    for (position, partner, _, _), factor in zip(positions, factors, strict=True):
        coords = rng.standard_normal((BATCH, len(factor))) @ factor.T
        mode = coords if partner == position else coords[:, :2] + 1j * coords[:, 2:]
        q, p = position
        initial[:, :, q, p] = mode * (n**2 / LENGTH)
        if partner is not None and partner != position:
            q, p = partner
            initial[:, :, q, p] = mode.conj() * (n**2 / LENGTH)
    return initial


def _products(raw, n, positions):
    products = []
    for (q, p), partner, i, j in positions:
        mode = raw[:, :, q, p] * (LENGTH / n**2)
        if partner == (q, p):
            assert not np.any(mode.imag)
            coords = mode.real
        else:
            coords = np.column_stack((mode.real, mode.imag))
        products.append(coords[:, i] * coords[:, j])
    return np.column_stack(products)


@pytest.mark.slow
@pytest.mark.parametrize("n", [7, 8])
@pytest.mark.parametrize("stationary", [True, False], ids=["stationary", "zero"])
@requires_x64
def test_roll_public_modal_covariance(n, stationary):
    r"""R3–R4. Test stationary and kick laws at every forced direction.

    Orthonormal complex coordinates scale the raw rFFT by L/N² in
    two dimensions. One member of a conjugate pair is proper complex
    Gaussian with real covariance ½[[Re S,−Im S],[Im S,Re S]], and a
    self-conjugate mode is real with covariance S. Stationarity gives
    S=−q_R(2B)⁻¹ for Hermitian B and power q_R I, where q_R=σ²/2
    for each forced unit-power mode. From zero, integrate
    e^(sB)(q_R I)e^(sBᴴ) for s∈[0,h]. For a real Gaussian pair the
    product variance is S_ii S_jj+S_ij² in real coordinates.
    """
    modes = BASE_MODES + (EVEN_MODES if n == 8 else ())
    spectrum = Modes(modes, reflect=False)
    step = RollStepper(
        2, LENGTH, n, H, mu=-1, g=0, sigma=0.5, mean_noise=True, noise_spectrum=spectrum
    )
    positions, factors, names, target, variances, unforced = _covariance_case(
        n, modes, stationary
    )
    rng = np.random.default_rng(np.random.SeedSequence([970102, n]))
    key = jax.random.fold_in(jax.random.key(970103 if stationary else 970104), n)

    @jax.jit
    @jax.vmap
    def advance(u, path):
        return step.step_fourier(u, key=jax.random.fold_in(key, path))

    total, squares = np.zeros_like(target), np.zeros_like(target)
    zero = np.zeros((BATCH, 2, n, n // 2 + 1), dtype=complex)
    for offset in range(0, PATHS, BATCH):
        initial = _initial_raw(n, positions, factors, rng) if stationary else zero
        final = np.asarray(advance(initial, jnp.arange(offset, offset + BATCH)))
        assert not np.any(final[..., unforced])
        values = _products(final, n, positions)
        total += values.sum(axis=0)
        squares += (values**2).sum(axis=0)

    observed = total / PATHS
    expected_se = np.sqrt(variances / PATHS)
    observed_se = np.sqrt((squares / PATHS - observed**2) / (PATHS - 1))
    z = (observed - target) / expected_se
    nonzero = target != 0
    rse = observed_se[nonzero] / np.abs(observed[nonzero])
    print(
        f"{'R3' if stationary else 'R4'} N={n}, {len(names)} comparisons: "
        f"max |z| {max(np.abs(z)):.6f}/{Z_LIMIT:.6f}, max RSE {max(rse):.3%}"
    )
    for name, actual, expected, se, measured, zk in zip(
        names, observed, target, expected_se, observed_se, z, strict=True
    ):
        print(
            f"{name}: {actual:.9g}, target {expected:.9g}, SE {se:.6g}, "
            f"observed SE {measured:.6g}, z {zk:+.6f}"
        )
    assert len(names) == (59 if n == 8 else 33)
    assert max(np.abs(z)) <= Z_LIMIT
    assert max(rse) <= 0.04


def _amplitude(n):
    x = LENGTH * np.arange(n)[:, None] / n
    y = x.T
    return (
        0.2
        + 0.1j
        + 0.12 * np.exp(1j * (x + y))
        + 0.07j * np.exp(1j * (-x + y))
        + 0.04 * np.exp(1j * ((n // 2) * x + y))
        + 0.03j * np.exp(3j * y)
    )


def _complex_reference(initial, order, h):
    n = len(initial)
    k = np.rint(np.fft.fftfreq(n, 1 / n))
    q, p = k[:, None], k[None, :]
    symbol = -0.3 - 4 * (q + p**2 / 2) ** 2
    if n % 2 == 0:
        symbol[n // 2] = -0.3 - 4 * (n // 2) ** 2 - p**4
    a = h * symbol
    mask = (np.abs(q) <= 1) & (np.abs(p) <= 1)

    def drift(fourier):
        amplitude = np.fft.ifft2(fourier * mask)
        return mask * np.fft.fft2(-3 * np.abs(amplitude) ** 2 * amplitude)

    def weight(j, value):
        return h * hyp1f1(1, j + 1, value) / math.factorial(j)

    y = np.fft.fft2(initial)
    propagated = np.exp(a) * y
    forcing = drift(y)
    w1, w2, w3 = (weight(j, a) for j in (1, 2, 3))
    predictor = propagated + w1 * forcing
    if order == 1:
        return np.fft.ifft2(predictor)
    if order == 2:
        return np.fft.ifft2(predictor + w2 * (drift(predictor) - forcing))

    ehalf, whalf = np.exp(a / 2), weight(1, a / 2) / 2
    first = ehalf * y + whalf * forcing
    mid = drift(first)
    if order == 3:
        last = propagated + w1 * (2 * mid - forcing)
        middle_sum = 2 * mid
    else:
        extra = drift(ehalf * y + whalf * mid)
        last = ehalf * first + whalf * (2 * extra - forcing)
        middle_sum = mid + extra
    return np.fft.ifft2(
        propagated
        + (w1 - 3 * w2 + 4 * w3) * forcing
        + (2 * w2 - 4 * w3) * middle_sum
        + (4 * w3 - w2) * drift(last)
    )


@pytest.mark.parametrize("n", [9, 10])
@pytest.mark.parametrize("order", [1, 2, 3, 4])
@requires_x64
def test_roll_complex_drift_oracle(n, order):
    """R5. Full complex FFT and independently evaluated scalar ETDRK."""
    h = 1 / 16
    step = RollStepper(2, LENGTH, n, h, mu=-0.3, sigma=0, order=order)
    amplitude = _amplitude(n)
    key = jax.random.fold_in(jax.random.fold_in(jax.random.key(970105), n), order)
    advance = jax.jit(lambda u, k: step(u, key=k))
    u, v = np.asarray(advance(np.stack((amplitude.real, amplitude.imag)), key))
    error = normwise(u + 1j * v, _complex_reference(amplitude, order, h), 1e-12)
    print(f"R5 N={n}, order {order}: complex drift error {error:.6g}")


@requires_x64
def test_roll_covariance_replay_and_coarsening():
    """R6. Compare weighted joint kicks and replay to independent expm."""
    n = 8
    spectrum = Modes(BASE_MODES + EVEN_MODES, reflect=False)
    options = dict(mu=-1, g=0, sigma=0.5, mean_noise=True, noise_spectrum=spectrum)
    fine = RollStepper(2, LENGTH, n, H / 4, **options)
    coarse = RollStepper(2, LENGTH, n, H, **options)
    keys = jax.random.split(jax.random.key(970106), 4)
    kicks = jax.jit(jax.vmap(fine.sample_increment))(keys)
    summed = jax.jit(lambda z: fine.coarsen_increments(z))(kicks)
    expected = np.zeros_like(np.asarray(summed))
    for j, kick in enumerate(np.asarray(kicks)):
        for qi, q in enumerate(np.rint(np.fft.fftfreq(n, 1 / n)).astype(int)):
            for p in range(n // 2 + 1):
                transition = expm((3 - j) * (H / 4) * _reference_block(n, q, p))
                expected[:, qi, p] += transition @ kick[:, qi, p]
    weight_error = normwise(summed, expected, 1e-12)

    amplitude = _amplitude(n)
    initial = np.fft.rfft2(np.stack((amplitude.real, amplitude.imag)))
    fine_step = jax.jit(lambda y, z: fine.step_with_increment(y, z))
    final = initial
    for kick in kicks:
        final = fine_step(final, kick)
    replay = jax.jit(lambda y, z: coarse.step_with_increment(y, z))
    actual = replay(initial, summed)
    trajectory_error = normwise(actual, final, 1e-12)
    np.testing.assert_array_equal(actual, replay(initial, summed))
    print(
        f"R6: weight error {weight_error:.6g}, path error {trajectory_error:.6g}, "
        "exact replay"
    )


def test_roll_float32_and_float64():
    """R7. The default step preserves the precision in each CI run."""
    step = RollStepper(2, LENGTH, 8, 1 / 16)
    initial = jnp.broadcast_to(jnp.asarray([0.2, 0.1])[:, None, None], (2, 8, 8))
    advance = jax.jit(lambda u, k: step(u, key=k))
    result = advance(initial, jax.random.key(970107))
    assert result.dtype == initial.dtype and result.shape == initial.shape
    assert np.isfinite(np.asarray(result)).all()
    print(f"R7: finite jitted step in {result.dtype}")


@pytest.mark.parametrize("dimension", [1, 3])
def test_roll_rejects_other_dimensions(dimension):
    with pytest.raises(ValueError, match="requires two dimensions"):
        RollStepper(dimension, LENGTH, 8, 1 / 16)


def test_roll_roughness_screen():
    match = "Weakly damped roll modes require spectral decay faster than power 1/2"
    with pytest.warns(spde.NoiseRegularityWarning, match=match):
        RollStepper(2, LENGTH, 8, 1 / 16, noise_alpha=0.25)
    with warnings.catch_warnings():
        warnings.simplefilter("error", spde.NoiseRegularityWarning)
        RollStepper(2, LENGTH, 8, 1 / 16, noise_alpha=0.5)
