"""Supplied-kick, parity and full real-basis checks for additive ETDRK Taylor."""

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_reaction_diffusion import _precision

import exponax_spde as spde

LENGTH = 2 * np.pi
H = 1 / 16
SIGMA = 0.7
ALPHA = 2
N = 8
ENABLED = ("reaction", "allen-cahn", "burgers", "ks-flux")


def model(name, d, scheme, order=2, **options):
    classes = {
        "reaction": (spde.StochasticReactionDiffusion, {"reaction": jnp.sin}),
        "allen-cahn": (spde.StochasticAllenCahn, {"use_taming": False, "lambda_": 0.7}),
        "burgers": (spde.StochasticBurgers, {"convection_scale": 0.73}),
        "ks-flux": (spde.StochasticKuramotoSivashinskyConservative, {}),
    }
    cls, extra = classes[name]
    params = dict(
        sigma=SIGMA,
        noise_alpha=ALPHA,
        dealiasing_fraction=0.5,
        order=order,
        scheme=scheme,
    )
    if name != "ks-flux":
        params["diffusivity"] = 0.07
    return cls(d, LENGTH, N, H, **(params | extra | options))


def normwise(actual, expected):
    return float(np.max(np.abs(np.asarray(actual) - expected)) / np.max(abs(expected)))


def projected_reference(d):
    shape = (N,) * d
    axes = tuple(range(-d, 0))
    indices = [
        np.fft.fftfreq(N, 1 / N) if i < d - 1 else np.fft.rfftfreq(N, 1 / N)
        for i in range(d)
    ]
    waves = np.stack(np.meshgrid(*indices, indexing="ij"))
    # Here L=2π, so the integer Fourier indices are the angular wavenumbers.
    mask = np.max(abs(waves), axis=0) <= N // 4 - 1
    k2 = np.sum(waves**2, axis=0)
    weights = np.full(N // 2 + 1, 2).astype(float)
    weights[[0, -1]] = 1
    power = SIGMA**2 * (1 + k2) ** -ALPHA / (LENGTH / N) ** d
    point_rate = np.sum(weights * power * mask) / N**d

    def forward(y):
        return np.fft.rfftn(y, axes=axes)

    def backward(y_hat):
        return np.fft.irfftn(y_hat * mask, s=shape, axes=axes)

    return waves, mask, k2, weights, power, point_rate, forward, backward


@pytest.mark.parametrize(
    ("name", "d", "conservative"),
    [
        ("reaction", 1, False),
        ("reaction", 2, False),
        ("burgers", 1, False),
        ("burgers", 1, True),
    ],
)
def test_taylor_supplied_increment_oracle(name, d, conservative):
    """Use NumPy for ETDRK2, the projected derivative and the trace.

    The stored integrated noise has units of h^(3/2) and already includes
    sigma and the covariance spectrum. This leaves h²/4 multiplying the
    Hessian trace computed from Parseval's raw-FFT point variance rate.
    The Gaussian relation ∫₀ʰ s ds = h²/2 supplies the factor in the trace.
    """
    waves, mask, k2, _, _, rate, fft, ifft = projected_reference(d)
    rng = np.random.default_rng(4602)
    state, dw, integral, ou = [fft(rng.normal(size=(1,) + (N,) * d)) for _ in range(4)]
    dw *= H**0.5
    integral *= H**1.5
    ou *= H**0.5
    options = {} if name == "reaction" else {"conservative": conservative}
    stepper = model(name, d, "etdrk_taylor", **options)
    build = type(stepper.sample_increment(jax.random.key(4601)))
    increment = build(*map(jnp.asarray, (dw, integral, ou)))
    empty_integral = increment._replace(time_integral=jnp.zeros_like(increment[1]))
    z = H * (-0.07 * k2 - (name == "reaction"))
    y, w = ifft(state), ifft(integral)
    if name == "reaction":

        def nonlinear(u):
            return mask * fft(np.sin(ifft(u)))

        nprime = mask * fft(np.cos(y) * w)
        trace = mask * fft(-np.sin(y) * rate)
    else:

        def nonlinear(u):
            return -0.73 * mask * fft(ifft(u) * ifft(1j * waves[0] * u))

        nprime = (
            -0.73
            * mask
            * fft(w * ifft(1j * waves[0] * state) + y * ifft(1j * waves[0] * integral))
        )
        trace = 0
    safe = np.where(z == 0, 1, z)
    f = nonlinear(state)
    phi_1 = np.where(z == 0, 1, np.expm1(safe) / safe)
    phi_2 = np.where(z == 0, 0.5, (np.expm1(safe) - safe) / safe**2)
    stage = np.exp(z) * state + H * phi_1 * f
    drift = stage + H * phi_2 * (nonlinear(stage) - f)
    expected = drift + ou + np.exp(z / 2) * (nprime + H**2 * trace / 4)
    advance = jax.jit(lambda u, kick: stepper.step_with_increment(u, kick))
    actual = np.asarray(advance(jnp.asarray(state), increment))
    no_tangent = np.asarray(advance(jnp.asarray(state), empty_integral))
    error = normwise(actual, expected)
    derivative_error = normwise(actual - no_tangent, np.exp(z / 2) * nprime)
    print(f"oracle normwise={error:.6g}; analytic JVP normwise={derivative_error:.6g}")
    assert error <= 1e-12
    assert derivative_error <= 1e-12


TRACE_CASES = [
    (name, d)
    for name in (
        "reaction",
        "allen-cahn",
        "swift-hohenberg",
        "cahn-hilliard",
        "burgers-advective",
        "burgers-flux",
        "ks-flux",
        "ks-height",
        "ks-height-raw",
    )
    for d in (1, 2)
] + [("navier-stokes", 2), ("kolmogorov", 2), ("vector-burgers", 2)]


def trace_nonlinearity(name, d, derivative):
    if name in ("reaction", "allen-cahn"):
        step = model(name, d, "etdrk_taylor")
    else:
        constructors = {
            "swift-hohenberg": (ex.stepper.reaction.SwiftHohenberg, {}),
            "cahn-hilliard": (
                ex.stepper.reaction.CahnHilliard,
                {"diffusivity": 0.07, "third_order_coefficient": 0.6},
            ),
            "burgers-advective": (
                ex.stepper.Burgers,
                {"single_channel": True, "conservative": False},
            ),
            "burgers-flux": (
                ex.stepper.Burgers,
                {"single_channel": True, "conservative": True},
            ),
            "vector-burgers": (ex.stepper.Burgers, {}),
            "ks-flux": (
                ex.stepper.KuramotoSivashinskyConservative,
                {"single_channel": True},
            ),
            "ks-height": (ex.stepper.KuramotoSivashinsky, {}),
            "navier-stokes": (ex.stepper.NavierStokesVorticity, {}),
            "kolmogorov": (ex.stepper.KolmogorovFlowVorticity, {}),
        }
        if name == "ks-height-raw":
            return ex.nonlin_fun.GradientNormNonlinearFun(
                d,
                N,
                derivative_operator=derivative,
                dealiasing_fraction=0.5,
                zero_mode_fix=False,
            )
        cls, options = constructors[name]
        step = cls(d, LENGTH, N, H, dealiasing_fraction=0.5, **options)
    return step._build_nonlinear_fun(derivative)


@pytest.mark.parametrize(("name", "d"), TRACE_CASES)
def test_taylor_trace_against_full_noise_basis(name, d):
    """Nested JVP sums over the white-grid basis with independent FFT scaling.

    A single physical grid delta has unit variance rate before filtering.
    Its Fourier image has weight sigma*sqrt(q/dx^d). Parseval normalises
    the sum of physical projection squares by N^d. For gradient noise
    the same scalar basis is differentiated into every vector component.
    """
    _, mask, k2, weights, power, rate, forward, backward = projected_reference(d)
    derivative = ex.spectral.build_derivative_operator(d, LENGTH, N)
    nonlinear = trace_nonlinearity(name, d, derivative)
    channels = d if name == "vector-burgers" else 1
    state = jax.random.normal(jax.random.key(4603), (channels,) + (N,) * d)
    state_hat = ex.fft(state, num_spatial_dims=d)
    y = backward(np.asarray(state_hat))
    basis = forward(np.eye(N**d).reshape((N**d, 1) + (N,) * d)) * np.sqrt(power)
    if name == "vector-burgers":
        basis = basis * np.asarray(derivative * ex.spectral.oddball_filter_mask(d, N))

    def second(direction):
        def first(x):
            return jax.jvp(nonlinear, (x,), (direction,))[1]

        return jax.jvp(first, (state_hat,), (direction,))[1]

    brute = np.asarray(jax.jit(lambda b: jax.vmap(second)(b).sum(0))(basis))
    if name == "reaction":
        expected = -rate * mask * forward(np.sin(y))
    elif name == "allen-cahn":
        expected = -6 * 0.7 * rate * mask * np.asarray(state_hat)
    elif name == "swift-hohenberg":
        expected = rate * mask * forward(2 - 6 * y)
    elif name == "cahn-hilliard":
        expected = -6 * 0.07 * 0.6 * rate * k2 * mask * np.asarray(state_hat)
    elif name == "ks-height-raw":
        expected = np.zeros_like(brute)
        expected[(0,) * (d + 1)] = -np.sum(weights * mask * k2 * power)
    else:
        expected = np.zeros_like(brute)
    expected_max = np.max(abs(expected))
    error = float(np.max(abs(brute - expected)) / (expected_max or 1))
    print(f"{name}, d={d}: trace discrepancy={error:.8g}")
    assert error <= 1e-12

    enabled = {
        "reaction": "reaction",
        "allen-cahn": "allen-cahn",
        "burgers-advective": "burgers",
        "burgers-flux": "burgers",
        "ks-flux": "ks-flux",
    }
    if name in enabled and (d == 1 or name in ("reaction", "allen-cahn")):
        options = {"conservative": name == "burgers-flux"} if "burgers" in name else {}
        plain = model(enabled[name], d, "etdrk", **options)
        corrected = model(enabled[name], d, "etdrk_taylor", **options)
        draw = corrected.sample_increment(jax.random.key(0))
        zeros = jax.tree.map(jnp.zeros_like, draw)
        baseline = np.asarray(
            jax.jit(lambda u, kick: plain.step_with_increment(u, kick))(
                state_hat, zeros[0]
            )
        )
        actual = np.asarray(
            jax.jit(lambda u, kick: corrected.step_with_increment(u, kick))(
                state_hat, zeros
            )
        )
        linear = {
            "reaction": -0.07 * k2 - 1,
            "allen-cahn": -0.07 * k2 + 0.7,
            "burgers-advective": -0.07 * k2,
            "burgers-flux": -0.07 * k2,
            "ks-flux": k2 - k2**2,
        }[name]
        expected_step = baseline + np.exp(H / 2 * linear) * H**2 / 4 * expected
        assert normwise(actual, expected_step) <= 1e-12


@pytest.mark.parametrize("name", ENABLED)
@pytest.mark.parametrize("order", [2, 3, 4])
def test_taylor_zero_sigma_bit_parity(name, order):
    plain = model(name, 1, "etdrk", order=order, sigma=0)
    corrected = model(name, 1, "etdrk_taylor", order=order, sigma=0)
    state = ex.fft(jnp.sin(2 * jnp.pi * jnp.arange(N) / N)[None])
    key = jax.random.key(4604)
    expected = np.asarray(
        jax.jit(lambda u, k: plain.step_fourier(u, key=k))(state, key)
    )
    actual = np.asarray(
        jax.jit(lambda u, k: corrected.step_fourier(u, key=k))(state, key)
    )
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("name", ENABLED)
def test_taylor_float32_replay_matches_float64(name):
    key = jax.random.key(4605)

    def run(x64, state, draw):
        with _precision(x64):
            stepper = model(name, 1, "etdrk_taylor")
            dtype = jnp.complex128 if x64 else jnp.complex64
            return np.asarray(
                jax.jit(lambda u, kick: stepper.step_with_increment(u, kick))(
                    jnp.asarray(state, dtype),
                    jax.tree.map(lambda x: jnp.asarray(x, dtype), draw),
                )
            )

    with _precision(True):
        stepper = model(name, 1, "etdrk_taylor")
        state = ex.fft(jnp.cos(2 * jnp.pi * jnp.arange(N) / N)[None])
        draw = stepper.sample_increment(key)
        expected = run(True, state, draw)
        keyed = np.asarray(
            jax.jit(lambda u, k: stepper.step_fourier(u, key=k))(state, key)
        )
        # Fusing the sampler with the update can round its new joint kick differently.
        assert normwise(keyed, expected) <= 1e-14
    actual = run(False, state, draw)
    assert np.isfinite(actual).all()
    assert normwise(actual, expected) <= 1e-5


@pytest.mark.parametrize("name", ENABLED)
def test_taylor_order_one_and_reflection_are_rejected(name):
    with pytest.raises(ValueError, match="order=2, 3 or 4"):
        model(name, 1, "etdrk_taylor", order=1)
    with pytest.raises(ValueError, match="noise_symmetry"):
        model(name, 1, "etdrk_taylor", noise_symmetry="even")


def test_taylor_multiplicative_bounded_and_tamed_are_rejected():
    with pytest.raises(ValueError, match="additive"):
        model("allen-cahn", 1, "etdrk_taylor", noise_type="multiplicative")
    with pytest.raises(ValueError, match="additive"):
        model("reaction", 1, "etdrk_taylor", noise_type="multiplicative")
    with pytest.raises(ValueError, match="taming"):
        model("allen-cahn", 1, "etdrk_taylor", use_taming=True)
    with pytest.raises(ValueError, match="periodic"):
        model("reaction", 1, "etdrk_taylor", boundary="dirichlet")
    with pytest.raises(TypeError, match="scheme"):
        spde.bounded.StochasticAllenCahn(1, LENGTH, N, H, scheme="etdrk_taylor")
