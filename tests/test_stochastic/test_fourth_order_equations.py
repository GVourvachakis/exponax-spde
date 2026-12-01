"""Fourier and pathwise checks for periodic fourth-order steppers."""

import inspect
import warnings

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _registry import BATCH, CAHN_HILLIARD, SWIFT_HOHENBERG, chunks
from test_contracts import check_coupled_order, convolution_factor

import exponax_spde as spde
from exponax_spde.noise import Band, Conservative, Matern

EXTENT = 2 * np.pi
SAMPLES = 3200


def _grid(d, n):
    axes = (np.fft.fftfreq(n, d=1 / n),) * (d - 1) + (np.fft.rfftfreq(n, d=1 / n),)
    return sum(k**2 for k in np.meshgrid(*axes, indexing="ij", sparse=True))


def _initial(d, n):
    x = 2 * jnp.pi * jnp.arange(n) / n
    shape = (1,) + (n,) * d
    field = jnp.full(shape, 0.3)
    for axis in range(d):
        layout = (1,) * (axis + 1) + (n,) + (1,) * (d - axis - 1)
        field += (0.11 * jnp.sin(x) + 0.07 * jnp.cos(2 * x)).reshape(layout)
    return field


def _assert_bit_parity(model, drift, d, n, key):
    u = _initial(d, n)
    u_hat = ex.fft(u)
    values = (
        (model(u, key=key), drift(u)),
        (model.step_fourier(u_hat, key=key), drift.step_fourier(u_hat)),
    )
    for actual, expected in values:
        assert np.asarray(actual).tobytes() == np.asarray(expected).tobytes()


def _check_law(label, model, initial, mean, target, steps, key, mode):
    @jax.jit
    def batch(key):
        def advance(_, carry):
            state, keys = carry
            pairs = jax.vmap(jax.random.split)(keys)
            state = jax.vmap(lambda u, k: model.step_fourier(u, key=k))(
                state, pairs[:, 1]
            )
            return state, pairs[:, 0]

        states = jnp.broadcast_to(initial, (BATCH, *initial.shape))
        result, _ = jax.lax.fori_loop(
            0, steps, advance, (states, jax.random.split(key, BATCH))
        )
        return (result - mean)[:, 0]

    samples = chunks(batch, SAMPLES, key)
    active = target > 0
    np.testing.assert_allclose(samples[:, ~active], 0, rtol=0, atol=8e-14)
    z = samples[:, active]
    powers = np.abs(z) ** 2
    power = powers.mean(axis=0)
    se = powers.std(axis=0, ddof=1) / np.sqrt(SAMPLES)
    power_z = np.max(np.abs(power - target[active]) / se)
    rse = np.max(se / power)

    components = np.stack((z.real, z.imag), axis=-1)
    component_mean = components.mean(axis=0)
    mean_se = components.std(axis=0, ddof=1) / np.sqrt(SAMPLES)
    random = mean_se > 1e-14
    np.testing.assert_allclose(component_mean[~random], 0, rtol=0, atol=8e-14)
    mean_z = np.max(np.abs(component_mean[random]) / mean_se[random])

    index = int(
        np.count_nonzero(active.flat[: np.ravel_multi_index(mode, active.shape)])
    )
    print(
        f"{label}: M={SAMPLES} mode={mode} power={power[index]:.8g} "
        f"± {se[index]:.4g} target={target[mode]:.8g} max power={power_z:.4f} SE, "
        f"mean={mean_z:.4f} SE, RSE={rse:.5f}"
    )
    assert active[mode]
    assert power_z <= 5 and mean_z <= 5 and rse <= 0.04

    if steps == 1:
        # Two distinct interior rFFT modes have four independent real components.
        other = (*mode[:-1], mode[-1] + 1)
        assert active[other] and other[-1] < model.num_points // 2
        zi = samples[(slice(None), *mode)]
        zj = samples[(slice(None), *other)]
        parts = np.stack((zi.real, zi.imag, zj.real, zj.imag), axis=-1)
        products = parts[:, :, None] * parts[:, None, :]
        expected = np.diag(np.repeat([target[mode], target[other]], 2) / 2)
        covariance_z = np.max(
            np.abs(products.mean(axis=0) - expected)
            / (products.std(axis=0, ddof=1) / np.sqrt(SAMPLES))
        )
        print(f"{label}: max two-mode covariance discrepancy={covariance_z:.4f} SE")
        assert covariance_z <= 5


def _assert_signature(cls, upstream, *, mean_noise):
    signature = inspect.signature
    expected = signature(upstream).parameters
    actual = signature(cls).parameters
    stochastic = {"sigma", "noise_alpha", "noise_spectrum", "noise_symmetry", "scheme"}
    assert actual["scheme"].default == "etdrk"
    if mean_noise:
        stochastic.add("mean_noise")
        assert actual["mean_noise"].default is True
    assert set(actual) - set(expected) == stochastic
    for name, param in expected.items():
        assert actual[name].kind is param.kind
        assert actual[name].default == (1 if name == "order" else param.default)
    for name in stochastic:
        assert actual[name].kind is inspect.Parameter.KEYWORD_ONLY


@pytest.mark.parametrize("order", range(1, 5))
def test_cahn_hilliard_2d_bit_parity(order):
    args = 2, EXTENT, 8, 0.01
    model = spde.StochasticCahnHilliard(*args, order=order, sigma=0)
    drift = ex.stepper.reaction.CahnHilliard(*args, order=order)
    _assert_bit_parity(model, drift, 2, 8, jax.random.key(300100))


@pytest.mark.parametrize("d", (1, 2, 3))
@pytest.mark.parametrize(
    "spectrum", (Conservative(Matern(1.25)), Matern(0.75)), ids=("flux", "scalar")
)
def test_cahn_hilliard_pathwise_mass(d, spectrum):
    n = 8
    model = spde.StochasticCahnHilliard(
        d, EXTENT, n, 0.025, sigma=0.25, noise_spectrum=spectrum
    )
    dc = (0,) * (d + 1)
    field = _initial(d, n)
    u_hat = ex.fft(field)
    key = jax.random.key(300101 + d)
    assert np.asarray(model.sample_increment(key))[dc] == 0
    final_hat = jax.jit(lambda u: model.step_fourier(u, key=key))(u_hat)
    np.testing.assert_array_equal(np.asarray(final_hat)[dc], np.asarray(u_hat)[dc])
    trajectory = jax.jit(spde.stochastic_rollout(model, 8))(field, key)
    error = np.max(
        np.abs(
            np.asarray(trajectory).mean(axis=tuple(range(1, d + 2)))
            - float(field.mean())
        )
    )
    print(
        f"Cahn–Hilliard mass d={d} spectrum={type(spectrum).__name__}: "
        f"max drift={error:.4g}"
    )
    assert error <= 32 * np.finfo(np.float64).eps


@pytest.mark.parametrize(
    "h", (0.1, 0.05, 0.25), ids=("spinodal-h1", "spinodal-h2", "stable-OZ")
)
def test_cahn_hilliard_exact_linear_law(h):
    """For L=−νk²(c₁+γk²), the unnormalised rFFT variance is
    σ²(N/dx)q∫₀ᵀexp(2sL)ds. With q=k² the stationary normalised power
    is σ²/(2ν(c₁+γk²)). The real Gaussian-square CV √2 sizes 3,200 paths.
    """
    stable = h == 0.25
    n, nu, gamma, sigma = 16, 0.2, 0.025, 0.25
    c1, alpha, end = (1, 0, 32) if stable else (-1, 0.75, 0.4)
    model = spde.StochasticCahnHilliard(
        1,
        EXTENT,
        n,
        h,
        diffusivity=nu,
        gamma=gamma,
        first_order_coefficient=c1,
        third_order_coefficient=0,
        sigma=sigma,
        noise_alpha=alpha,
    )
    k2 = _grid(1, n)
    linear = -nu * k2 * (c1 + gamma * k2)
    assert np.count_nonzero(linear > 0) == (0 if stable else 6)
    q = k2 * (1 + k2) ** -alpha
    factor = n * sigma**2 / (EXTENT / n)
    finite_target = factor * q * convolution_factor(linear, end)
    target = finite_target
    if stable:
        target = factor / (2 * nu * (c1 + gamma * k2))
        target[0] = 0
        np.testing.assert_allclose(finite_target, target, rtol=4e-6, atol=0)
    initial = jnp.zeros((1, n // 2 + 1), dtype=jnp.complex128)
    _check_law(
        f"Cahn–Hilliard {'Ornstein–Zernike' if stable else 'spinodal'} T={end} h={h}",
        model,
        initial,
        initial,
        target,
        round(end / h),
        {0.1: 300110, 0.05: 300111, 0.25: 300112}[h],
        (2,),
    )


def test_cahn_hilliard_conditional_step_law():
    """For a fixed field, cubic drift only sets the conditional mean.
    The independent linear symbol and exact OU factor give the same
    σ²(N/dx)q∫₀ʰexp(2sL)ds innovation covariance as from zero.
    """
    n, h, nu, gamma, sigma, alpha = 16, 0.05, 0.2, 0.025, 0.25, 0.75
    args = 1, EXTENT, n, h
    parameters = dict(diffusivity=nu, gamma=gamma, order=1)
    model = spde.StochasticCahnHilliard(
        *args, **parameters, sigma=sigma, noise_alpha=alpha
    )
    ref = ex.stepper.reaction.CahnHilliard(*args, **parameters)
    u_hat = ex.fft(_initial(1, n))
    k2 = _grid(1, n)
    target = (
        sigma**2
        * n
        / (EXTENT / n)
        * k2
        * (1 + k2) ** -alpha
        * convolution_factor(-nu * k2 * (-1 + gamma * k2), h)
    )
    _check_law(
        "Cahn–Hilliard cubic conditional",
        model,
        u_hat,
        ref.step_fourier(u_hat),
        target,
        1,
        300113,
        (2,),
    )


def test_cahn_hilliard_signature_and_warnings():
    cls = spde.StochasticCahnHilliard
    _assert_signature(cls, ex.stepper.reaction.CahnHilliard, mean_noise=False)
    spectra = ((2, 0), (3, 0.5))
    for d, alpha in spectra:
        with pytest.warns(spde.NoiseRegularityWarning, match="decay exponent <= d - 4"):
            cls(d, EXTENT, 6, 0.01, noise_spectrum=Conservative(Matern(alpha)))
    with warnings.catch_warnings():
        warnings.simplefilter("error", spde.NoiseRegularityWarning)
        cls(1, EXTENT, 6, 0.01, noise_spectrum=Conservative(Matern(0)))
        cls(3, EXTENT, 6, 0.01, noise_spectrum=Conservative(Matern(0.75)))
        cls(3, EXTENT, 6, 0.01, noise_spectrum=Matern(0))
        cls(3, EXTENT, 6, 0.01, noise_alpha=0, sigma=0)
    with pytest.raises(ValueError, match="1–3"):
        cls(4, EXTENT, 6, 0.01)
    with pytest.raises(ValueError, match="noise_alpha.*default"):
        cls(1, EXTENT, 6, 0.01, noise_alpha=0, noise_spectrum=Band(0, 2))


def test_conservative_spectrum_and_default_paths():
    k2 = jnp.array([0.0, 1.0, 4.0, 9.0, 16.0])
    shell = Conservative(Band(2, 3))
    np.testing.assert_array_equal(jax.jit(lambda x: shell(x))(k2), [0, 0, 4, 9, 0])
    assert shell.decay_exponent == np.inf
    white = Conservative(Matern(0))
    np.testing.assert_array_equal(white(k2), k2)
    assert white.decay_exponent == -2
    coloured = Conservative(Matern(0.75, 1.5))
    np.testing.assert_allclose(coloured(k2), k2 * (1 + 1.5**2 * k2) ** -0.75)
    assert coloured.decay_exponent == -0.5
    np.testing.assert_array_equal(Conservative(Band(0, 0))(k2), np.zeros(5))
    with pytest.raises(TypeError, match="Matern or Band"):
        Conservative(shell)

    args = 1, EXTENT, 8, 0.05
    cls = spde.StochasticCahnHilliard
    a = cls(*args, noise_alpha=0.75)
    b = cls(*args, noise_spectrum=Conservative(Matern(0.75)))
    key = jax.random.key(300114)
    assert (
        np.asarray(a.sample_increment(key)).tobytes()
        == np.asarray(b.sample_increment(key)).tobytes()
    )


@pytest.mark.slow
def test_cahn_hilliard_coupled_strong_order():
    """Couple adjacent grids in time on a fixed spinodal spatial grid.

    The RMS slope uses paired bootstrap resamples and the delta-method
    SE of the square root of the path mean.
    """
    check_coupled_order(CAHN_HILLIARD, "additive", (0.8, 1.2), 70, sigma=0.25, alpha=2)


@pytest.mark.parametrize("order", range(1, 5))
def test_swift_hohenberg_2d_bit_parity(order):
    args = 2, EXTENT, 8, 0.01
    model = spde.StochasticSwiftHohenberg(*args, order=order, sigma=0)
    drift = ex.stepper.reaction.SwiftHohenberg(*args, order=order)
    _assert_bit_parity(model, drift, 2, 8, jax.random.key(300200))


@pytest.mark.parametrize("h", (0.1, 0.05))
def test_swift_hohenberg_exact_linear_law(h):
    """The independent symbol L=r−(k_c−|k|²)² grows on the |k|²=2 shell.
    The exact real-space white-noise FFT has N² modal power. The modal
    variance is σ²(N²/dx²)q∫₀ᵀexp(2sL)ds, across both signs of L.
    """
    n, end, r, kc, alpha, sigma = 8, 0.4, 0.7, 2.0, 0.75, 0.25
    model = spde.StochasticSwiftHohenberg(
        2,
        EXTENT,
        n,
        h,
        reactivity=r,
        critical_number=kc,
        polynomial_coefficients=(0.0, 0.0),
        sigma=sigma,
        noise_alpha=alpha,
    )
    k2 = _grid(2, n)
    linear = r - (kc - k2) ** 2
    np.testing.assert_array_equal(linear > 0, k2 == 2)
    target = (
        sigma**2
        * n**2
        / (EXTENT / n) ** 2
        * (1 + k2) ** -alpha
        * convolution_factor(linear, end)
    )
    zero = jnp.zeros((1, n, n // 2 + 1), dtype=jnp.complex128)
    _check_law(
        f"Swift–Hohenberg unstable shell T={end} h={h}",
        model,
        zero,
        zero,
        target,
        round(end / h),
        {0.1: 300210, 0.05: 300211}[h],
        (1, 1),
    )


def test_swift_hohenberg_conditional_step_law():
    """The nonlinear drift supplies the conditional mean; the innovation
    retains independent OU power σ²(N²/dx²)q∫₀ʰexp(2sL)ds.
    """
    n, h, r, kc, alpha, sigma = 8, 0.05, 0.7, 2.0, 0.75, 0.25
    args = 2, EXTENT, n, h
    params = dict(reactivity=r, critical_number=kc, order=1)
    model = spde.StochasticSwiftHohenberg(
        *args, **params, sigma=sigma, noise_alpha=alpha
    )
    ref = ex.stepper.reaction.SwiftHohenberg(*args, **params)
    u_hat = ex.fft(_initial(2, n))
    k2 = _grid(2, n)
    target = (
        sigma**2
        * n**2
        / (EXTENT / n) ** 2
        * (1 + k2) ** -alpha
        * convolution_factor(r - (kc - k2) ** 2, h)
    )
    _check_law(
        "Swift–Hohenberg nonlinear conditional",
        model,
        u_hat,
        ref.step_fourier(u_hat),
        target,
        1,
        300212,
        (1, 1),
    )


def test_swift_hohenberg_mean_policy():
    args = 2, EXTENT, 8, 0.1
    params = dict(reactivity=0.7, critical_number=1, polynomial_coefficients=(0.0, 0.0))
    key = jax.random.key(300201)
    forced = spde.StochasticSwiftHohenberg(*args, **params)
    unforced = spde.StochasticSwiftHohenberg(*args, **params, mean_noise=False)
    assert np.asarray(forced.sample_increment(key))[0, 0, 0] != 0
    assert np.asarray(unforced.sample_increment(key))[0, 0, 0] == 0
    field = _initial(2, 8)
    result = unforced(field, key=key)
    target = np.exp(-0.3 * args[-1]) * field.mean()
    error = abs(float(result.mean() - target))
    print(f"Swift–Hohenberg mean policy: unforced DC residual={error:.4g}")
    np.testing.assert_allclose(result.mean(), target, rtol=1e-13)


def test_swift_hohenberg_signature_and_warnings():
    cls = spde.StochasticSwiftHohenberg
    _assert_signature(cls, ex.stepper.reaction.SwiftHohenberg, mean_noise=True)
    with pytest.warns(spde.NoiseRegularityWarning, match="decay exponent <= d - 4"):
        cls(2, EXTENT, 6, 0.01, noise_spectrum=Conservative(Matern(0)))
    with pytest.warns(spde.NoiseRegularityWarning, match="decay exponent <= d - 4"):
        cls(3, EXTENT, 6, 0.01, noise_spectrum=Conservative(Matern(0.5)))
    with warnings.catch_warnings():
        warnings.simplefilter("error", spde.NoiseRegularityWarning)
        cls(3, EXTENT, 6, 0.01, noise_alpha=0)
        cls(3, EXTENT, 6, 0.01, noise_spectrum=Conservative(Matern(0.75)))
    with pytest.raises(ValueError, match="1–3"):
        cls(4, EXTENT, 6, 0.01)


@pytest.mark.slow
def test_swift_hohenberg_coupled_strong_order():
    """Paired adjacent-level RMS and delta-method SE for additive noise."""
    check_coupled_order(
        SWIFT_HOHENBERG, "additive", (0.8, 1.2), 71, sigma=0.25, alpha=2
    )
