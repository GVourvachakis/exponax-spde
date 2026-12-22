"""Complex weights against independent finite-grid and high-precision references."""

from math import factorial

import exponax as ex
import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from exponax_spde import SchemeScopeWarning, StochasticAdvectionDiffusion
from exponax_spde.experimental import wrap_additive
from exponax_spde.noise import Matern
from exponax_spde.stepper._complex_etdrk import _complex_weights, _make_etdrk, _phis

X64 = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="float64 bounds")
LADDERS = {
    1: (256, 512, 1024, 2048, 4096, 8192),
    2: (64, 128, 256, 512, 1024, 2048),
    3: (16, 32, 64, 128, 256, 512),
    4: (16, 32, 64, 128, 256),
}
LENGTH, N, KEPT = 2 * np.pi, 33, 7


@pytest.fixture(scope="module")
def kdv():
    """Solve the same projected KdV ODE by direct signed-mode convolution."""
    k = np.arange(-KEPT, KEPT + 1)
    initial = np.zeros(len(k), dtype=complex)
    initial[KEPT - 1], initial[KEPT + 1] = 0.15j, -0.15j
    initial[[KEPT - 2, KEPT + 2]] = 0.075

    def rhs(_, u):
        product = np.convolve(u, u)[KEPT : 3 * KEPT + 1]
        return 1j * (0.25 * k**3 * u - 0.75 * k * product)

    result = solve_ivp(rhs, (0, 0.25), initial, method="DOP853", rtol=3e-13, atol=1e-15)
    if not result.success:
        raise RuntimeError(result.message)

    def raw(values):
        u = np.zeros((1, N // 2 + 1), dtype=complex)
        u[0, : KEPT + 1] = N * values[KEPT:]
        return u

    derivative = ex.spectral.build_derivative_operator(1, LENGTH, N)
    flux = ex.nonlin_fun.ConvectionNonlinearFun(
        1,
        N,
        derivative_operator=derivative,
        dealiasing_fraction=0.5,
        scale=1.5,
        single_channel=True,
        conservative=True,
    )
    return jnp.asarray(raw(initial)), raw(result.y[:, -1]), -0.25 * derivative**3, flux


def _terminal(step, initial, steps):
    return jax.jit(lambda u: jax.lax.fori_loop(0, steps, lambda _, x: step(x), u))(
        initial
    )


def _kdv_errors(kdv, order, *, stock):
    initial, reference, symbol, flux = kdv
    errors = []
    for denominator in LADDERS[order]:
        h = 1 / denominator
        if stock:
            integrator = ex.stepper.KortewegDeVries(
                1,
                LENGTH,
                N,
                h,
                convection_scale=1.5,
                diffusivity=0.0,
                dispersivity=0.25,
                hyper_diffusivity=0.0,
                advect_over_diffuse=False,
                diffuse_over_diffuse=False,
                single_channel=True,
                conservative=True,
                order=order,
                dealiasing_fraction=0.5,
                num_circle_points=16,
                circle_radius=1.0,
            )
        else:
            integrator = _make_etdrk(order, h, symbol, flux)
        difference = (
            _terminal(integrator.step_fourier, initial, denominator // 4) - reference
        )
        errors.append(
            np.linalg.norm(np.fft.irfft(difference, n=N)) * np.sqrt(LENGTH / N)
        )
    rates = np.log2(np.asarray(errors[:-1]) / errors[1:])
    print(
        f"{'stock' if stock else 'corrected'} ETDRK{order}: L2={errors}, rates={rates}"
    )
    return rates


@X64
@pytest.mark.parametrize("order", LADDERS)
def test_stock_kdv_order_diagnostic(kdv, order):
    """C1 records the uncorrected deterministic order."""
    _kdv_errors(kdv, order, stock=True)


@X64
@pytest.mark.parametrize("order", LADDERS)
def test_kdv_complex_deterministic_order(kdv, order):
    """C2 gates corrected order on the last three pairs."""
    corrected = _kdv_errors(kdv, order, stock=False)
    assert np.all(np.abs(corrected[-3:] - order) <= 0.1)


@X64
@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="stock complex weights lose order"
)
def test_upstream_etdrk4_order_canary(kdv):
    """A fixed upstream integrator produces a strict XPASS."""
    rates = _kdv_errors(kdv, 4, stock=True)
    assert min(rates[-3:]) >= 3.8


def _phi_oracle(z):
    x = mp.mpc(complex(z))
    return [mp.hyp1f1(1, p + 1, x) / factorial(p) for p in (1, 2, 3)]


def _full_contour(z, nodes):
    """Record the contour approximation before the stock real projection."""
    lr = z[..., None] + nodes
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.exp(lr)
        weights = (
            (e - 1) / lr,
            (e - 1 - lr) / lr**2,
            (np.exp(lr / 2) - 1) / lr,
            (-4 - lr + e * (4 - 3 * lr + lr**2)) / lr**3,
            (2 + lr + e * (lr - 2)) / lr**3,
            (-4 - 3 * lr - lr**2 + e * (4 - lr)) / lr**3,
        )
        return np.mean(weights, axis=-1)


@X64
def test_phi_high_precision_and_stock_contour():
    """C3 checks phi accuracy and the ETDRK4 weights near their zeros."""
    magnitudes = 10.0 ** np.linspace(-6, 4, 81)
    axis = 10.0 ** np.linspace(-3, 3, 13)
    nodes = np.asarray(jnp.exp(2j * jnp.pi * (jnp.arange(1, 17) - 0.5) / 16))
    samples = {
        "imaginary": 1j * magnitudes,
        "negative real": -magnitudes,
        "unit circle": np.exp(2j * np.pi * np.arange(720) / 720),
        "opposite nodes": -nodes,
        "left half-plane grid": (-axis[:, None] + 1j * axis).ravel(),
    }
    for label, z in samples.items():
        with mp.workdps(60):
            references = [_phi_oracle(value) for value in z]
            targets = np.asarray(references, dtype=complex).T
            contour_targets = np.asarray(
                [
                    (
                        a,
                        b,
                        _phi_oracle(value / 2)[0] / 2,
                        a - 3 * b + 4 * c,
                        b - 2 * c,
                        4 * c - b,
                    )
                    for value, (a, b, c) in zip(z, references, strict=True)
                ],
                dtype=complex,
            ).T
        actual = np.asarray(jax.jit(_phis)(z))
        relative = np.max(np.abs(actual - targets) / np.abs(targets))
        stock = _full_contour(z, nodes)
        finite = np.isfinite(stock)
        contour = np.abs(stock[finite] - contour_targets[finite]) / np.abs(
            contour_targets[finite]
        )
        print(
            f"{label}: phi max={relative:.9g}; contour nonfinite={np.sum(~finite)}, "
            f"finite max={max(contour, default=np.nan):.9g}"
        )
        assert relative <= 2e-11
        stages = np.asarray(jax.jit(lambda values: _complex_weights(4, values, 1.0))(z))
        stage_targets = contour_targets[2:]
        stage_errors = np.abs(stages - stage_targets)
        max_absolute = stage_errors.max(axis=1)
        relative_errors = np.divide(
            stage_errors,
            np.abs(stage_targets),
            out=np.zeros_like(stage_errors),
            where=stage_targets != 0,
        )
        print(
            f"{label}: ETDRK4 absolute maxima={max_absolute.tolist()}; "
            f"relative maxima={relative_errors.max(axis=1).tolist()}"
        )
        assert np.all(stage_errors <= 1e-14)


@pytest.mark.parametrize("order", LADDERS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
def test_real_symbol_stock_parity(order, dtype):
    """C4 compares real weights in a mixed spectrum, with mode-local stages."""
    if dtype is np.float64 and not jax.config.jax_enable_x64:
        pytest.skip("float64 unavailable")
    complex_dtype = np.complex64 if dtype is np.float32 else np.complex128
    h = 0.03125
    k = jnp.arange(9, dtype=dtype)
    # Real symbols of the scalar release steppers: diffusion, diffusion plus
    # reaction, Burgers, fourth-order growth/damping, CH and Swift–Hohenberg,
    # and viscous vorticity including drag. Diagonal systems share these rows.
    real_symbols = jnp.stack(
        (
            -0.01 * k**2,
            1 - 0.01 * k**2,
            k**2 - k**4,
            0.01 * k**2 - 0.0001 * k**4,
            0.2 - (1 - k**2) ** 2,
            -0.1 - 0.01 * k**2,
        )
    ).astype(complex_dtype)
    mixed = real_symbols.at[:, 1::2].add(0.7j)
    initial = (0.1j * k + 0.05).astype(complex_dtype)
    initial = jnp.broadcast_to(initial, real_symbols.shape)

    def nonlinear(u):
        return u + u**2

    stock = getattr(ex.etdrk, f"ETDRK{order}")(h, real_symbols, nonlinear)
    real = _make_etdrk(order, h, real_symbols, nonlinear)
    corrected = _make_etdrk(order, h, mixed, nonlinear)
    truth, actual = jax.jit(lambda u: (stock.step_fourier(u), real.step_fourier(u)))(
        initial
    )
    assert np.asarray(actual).tobytes() == np.asarray(truth).tobytes()
    # Inspect the stock arrays only in this compatibility test. In a
    # mixed spectrum nonlinear stages can couple real and complex modes.
    indices = (1,), (1, 2), (1, 2, 3, 4, 5), (1, 4, 5, 6)
    for weight, index in zip(corrected._weights, indices[order - 1], strict=True):
        expected = getattr(stock, f"_coef_{index}")
        assert (
            np.asarray(weight.real[:, ::2]).tobytes()
            == np.asarray(expected[:, ::2]).tobytes()
        )


@X64
def test_complex_additive_kick_variance():
    """C5 recovers the covariance factor from a shared raw Gaussian draw.

    White values have variance one and the unnormalised DFT has power N.
    The ratio of supplied kick to that draw, squared and multiplied by dx,
    is the physical modal variance. This is a deterministic quadrature check.
    """
    n, h, sigma = 17, 1 / 64, 0.6
    spectrum = Matern(alpha=0)
    key = jax.random.key(123189001)
    white = np.fft.rfft(np.asarray(jax.random.normal(key, (1, n))))
    for diffusivity in (0.0, 0.125):
        airy = wrap_additive(
            ex.stepper.generic.GeneralLinearStepper(
                1,
                LENGTH,
                n,
                h,
                linear_coefficients=(0, 0, diffusivity, -0.25),
            ),
            sigma=sigma,
            noise_spectrum=spectrum,
            mean_noise=True,
        )
        cases = [
            (
                airy,
                -diffusivity * np.arange(n // 2 + 1) ** 2
                + 0.25j * np.arange(n // 2 + 1) ** 3,
            )
        ]
        if diffusivity > 0:
            advection = StochasticAdvectionDiffusion(
                1,
                LENGTH,
                n,
                h,
                velocity=0.7,
                diffusivity=diffusivity,
                sigma=sigma,
                noise_spectrum=spectrum,
            )
            k = np.arange(n // 2 + 1)
            cases.append((advection, -diffusivity * k**2 - 0.7j * k))
        for solver, symbol in cases:
            actual = (
                np.abs(
                    np.asarray(
                        jax.jit(lambda k, solver=solver: solver.sample_increment(k))(
                            key
                        )
                    )
                    / white
                )
                ** 2
            )
            with mp.workdps(50):
                target = np.asarray(
                    [
                        float(
                            mp.quad(
                                lambda s, rate=rate: abs(mp.exp(rate * s)) ** 2, [0, h]
                            )
                        )
                        for rate in symbol
                    ]
                )
            relative = np.max(
                np.abs(actual * (LENGTH / n) / sigma**2 - target) / target
            )
            print(f"{type(solver).__name__} diffusivity={diffusivity}: {relative:.6g}")
            assert relative <= 1e-13


@X64
def test_odd_polynomial_wrap_warns_without_public_settings():
    stepper = ex.stepper.generic.GeneralPolynomialStepper(
        1,
        LENGTH,
        65,
        1 / 16,
        linear_coefficients=(0, -1),
        polynomial_coefficients=(0, 1, -1),
        dealiasing_fraction=0.5,
        order=4,
    )
    with pytest.warns(SchemeScopeWarning, match="order or contour settings"):
        wrap_additive(stepper, sigma=0.0, mean_noise=False)


@X64
@pytest.mark.parametrize("order", LADDERS)
def test_corrected_logistic_transport_order(order):
    """C7 exercises the corrected scalar core with the public polynomial flux."""
    n = 65
    x = jnp.arange(n) * (LENGTH / n)
    initial = jnp.fft.rfft((0.5 + 0.1 * jnp.sin(x))[None, :])
    symbol = -ex.spectral.build_derivative_operator(1, LENGTH, n)
    nonlinear = ex.nonlin_fun.PolynomialNonlinearFun(
        1, n, dealiasing_fraction=0.5, coefficients=(0, 1, -1)
    )

    def solve(p, denominator):
        stepper = _make_etdrk(p, 1 / denominator, symbol, nonlinear)
        return _terminal(stepper.step_fourier, initial, denominator)

    levels = (8, 16, 32, 64)
    reference = solve(4, levels[-1] * 32)
    errors = np.asarray([np.linalg.norm(solve(order, d) - reference) for d in levels])
    rates = np.log2(errors[:-1] / errors[1:])
    print(f"logistic transport ETDRK{order}: errors={errors}, rates={rates}")
    assert np.all(np.abs(rates - order) <= 0.1)
