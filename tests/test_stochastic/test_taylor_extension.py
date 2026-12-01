"""Independent supplied-increment oracles for the periodic Taylor extension."""

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_additive_amplitudes import LENGTH, SIGMA, H, N, assert_amplitudes, waves
from test_reaction_diffusion import _precision

import exponax_spde as spde
from exponax_spde.noise import Band, Conservative, Matern, Modes

CLASSES = {
    "navier-stokes": spde.StochasticNavierStokesVorticity,
    "kolmogorov": spde.StochasticKolmogorovFlowVorticity,
    "cahn-hilliard": spde.StochasticCahnHilliard,
    "swift-hohenberg": spde.StochasticSwiftHohenberg,
    "vector-burgers": spde.StochasticVectorBurgers,
    "height-ks": spde.StochasticKuramotoSivashinsky,
}
SPEC = {
    "navier-stokes": Modes([(0, 0), (1, -2)], reflect=False),
    "kolmogorov": Matern(4),
    "cahn-hilliard": Conservative(Matern(4)),
    "swift-hohenberg": Band(0, 2),
    "vector-burgers": Matern(7),
    "height-ks": Matern(4),
}
CASES = [(name, 2) for name in CLASSES] + [
    (name, 1) for name in ("cahn-hilliard", "swift-hohenberg", "height-ks")
]


def options(name):
    if name == "kolmogorov":
        return {"injection_mode": 1, "injection_scale": 0.3}
    if name == "height-ks":
        return {"mean_noise": True}
    return {}


def linear_symbol(name, k):
    k2 = (k**2).sum(axis=0)
    if name == "cahn-hilliard":
        return -0.01 * k2 * (-1 + 0.001 * k2)
    if name == "swift-hohenberg":
        return 0.7 - (1 - k2) ** 2
    if name == "height-ks":
        return k2 - (k**4).sum(axis=0)
    if name == "kolmogorov":
        return -0.001 * k2 - 0.1
    if name == "vector-burgers":
        return -0.1 * k2
    return -0.01 * k2


def model(name, d, order=2, *, scheme="etdrk_taylor", sigma=SIGMA, **kwargs):
    common = dict(
        order=order,
        scheme=scheme,
        sigma=sigma,
        dealiasing_fraction=0.5,
        noise_spectrum=SPEC[name],
    )
    return CLASSES[name](d, LENGTH, N, H, **(common | options(name) | kwargs))


def normwise(actual, expected):
    return float(np.max(np.abs(np.asarray(actual) - expected)) / np.max(abs(expected)))


@pytest.mark.parametrize(("name", "d"), CASES)
def test_extended_taylor_supplied_increment_oracle(name, d):
    """Use raw NumPy FFTs, analytic ETDRK2 coefficients and closed-form traces.

    The noise rate is sigma²/dx^d times the Hermitian-weighted projected
    spectrum divided by N^d. Integrating s/2 gives h²/4 times the trace.
    The supplied integrated Wiener leaf already includes its h^(3/2)
    scale and forcing amplitude.
    """
    k = waves(d)
    k2 = (k**2).sum(axis=0)
    mask = np.max(abs(k), axis=0) <= N // 4 - 1
    axes = tuple(range(-d, 0))
    shape = (N,) * d
    channels = d if name == "vector-burgers" else 1

    def fft(field):
        return np.fft.rfftn(field, axes=axes)

    def phys(spectral):
        return np.fft.irfftn(mask * spectral, s=shape, axes=axes)

    def gradients(spectral):
        return [phys(1j * kj * spectral) for kj in k]

    def advect(velocity, field_gradient):
        return sum(velocity[j] * field_gradient[j] for j in range(d))

    def velocity(spectral):
        stream = -spectral / np.where(k2 == 0, 1, k2)
        return phys(1j * k[1] * stream), phys(-1j * k[0] * stream)

    def form(state, tangent=None):
        y = phys(state)
        w = None if tangent is None else phys(tangent)
        if name == "cahn-hilliard":
            product = y**3 if w is None else 3 * y**2 * w
            return -0.01 * k2 * mask * fft(product)
        if name == "swift-hohenberg":
            product = y**2 - y**3 if w is None else (2 * y - 3 * y**2) * w
            return mask * fft(product)
        dy = gradients(state)
        dw = None if w is None else gradients(tangent)
        if name == "height-ks":
            product = (
                sum(a**2 / 2 for a in dy)
                if dw is None
                else sum(a * b for a, b in zip(dy, dw, strict=True))
            )
            return -(mask * fft(product - np.mean(product)))
        v = y if name == "vector-burgers" else velocity(state)
        product = advect(v, dy)
        if dw is not None:
            v_prime = w if name == "vector-burgers" else velocity(tangent)
            product = advect(v_prime, dy) + advect(v, dw)
        result = -(mask * fft(product))
        if name == "kolmogorov" and w is None:
            result[0, 0, 1] -= 0.3 * N**d / 2
        return result

    rng = np.random.default_rng(4702)
    state, dw, integral, ou = [
        fft(0.1 * rng.normal(size=(channels, *shape))) for _ in range(4)
    ]
    dw *= H**0.5
    integral *= H**1.5
    ou *= H**0.5
    stepper = model(name, d)
    build = type(stepper.sample_increment(jax.random.key(4702)))
    draw = build(*map(jnp.asarray, (dw, integral, ou)))
    empty = jax.tree.map(jnp.zeros_like, draw)

    z = H * linear_symbol(name, k)
    safe = np.where(z == 0, 1, z)
    first = np.where(z == 0, 1, np.expm1(safe) / safe)
    second = np.where(z == 0, 0.5, (np.expm1(safe) - safe) / safe**2)
    nonlinear = form(state)
    stage = np.exp(z) * state + H * first * nonlinear
    drift = stage + H * second * (form(stage) - nonlinear)

    q = np.asarray(SPEC[name](jnp.asarray(k2)[None]))
    weights = np.full(N // 2 + 1, 2)
    weights[[0, -1]] = 1
    point_rate = SIGMA**2 * np.sum(weights * mask * q) / (LENGTH**d)
    trace = np.zeros_like(state)
    if name == "cahn-hilliard":
        trace = -6 * 0.01 * point_rate * k2 * mask * state
    elif name == "swift-hohenberg":
        trace = mask * fft((2 - 6 * phys(state)) * point_rate)
    expected_trace = drift + np.exp(z / 2) * H**2 / 4 * trace
    expected = expected_trace + ou + np.exp(z / 2) * form(state, integral)
    actual = jax.jit(lambda u, kick: stepper.step_with_increment(u, kick))
    error = normwise(actual(state, draw), expected)
    trace_error = normwise(actual(state, empty), expected_trace)
    print(f"{name}, d={d}: oracle={error:.7g}; zero-leaf oracle={trace_error:.7g}")
    assert error <= 1e-12
    assert trace_error <= 1e-12


@pytest.mark.parametrize("name", CLASSES)
@pytest.mark.parametrize("order", (2, 3, 4))
def test_extended_taylor_zero_noise_parity(name, order):
    d = 2
    state = jax.random.normal(
        jax.random.key(4702), (d if name == "vector-burgers" else 1, N, N)
    )
    state_hat = ex.fft(state, num_spatial_dims=d)
    common_key = jax.random.key(4701)
    legacy = model(name, d, order, scheme="etdrk", sigma=0)
    taylor = model(name, d, order, sigma=0)
    left = jax.jit(lambda field, key: legacy.step_fourier(field, key=key))
    right = jax.jit(lambda field, key: taylor.step_fourier(field, key=key))
    assert (
        np.asarray(left(state_hat, common_key)).tobytes()
        == np.asarray(right(state_hat, common_key)).tobytes()
    )


@pytest.mark.parametrize("name", CLASSES)
def test_extended_taylor_float32_replay(name):
    key = jax.random.key(4702)
    channels = 2 if name == "vector-burgers" else 1
    with _precision(True):
        state = ex.fft(
            0.1 * jax.random.normal(key, (channels, N, N)), num_spatial_dims=2
        )
        double = model(name, 2)
        draw = double.sample_increment(key)
        expected = np.asarray(
            jax.jit(lambda y, kick: double.step_with_increment(y, kick))(state, draw)
        )
    with _precision(False):
        single = model(name, 2)
        actual = np.asarray(
            jax.jit(lambda y, kick: single.step_with_increment(y, kick))(
                state.astype(jnp.complex64),
                jax.tree.map(lambda x: x.astype(jnp.complex64), draw),
            )
        )
    error = normwise(actual, expected)
    print(f"{name}: float32 normwise={error:.7g}")
    assert error <= 1e-5


@pytest.mark.parametrize("name", CLASSES)
def test_extended_taylor_amplitude(name):
    assert_amplitudes(
        CLASSES[name],
        2,
        SPEC[name],
        options(name),
        linear_symbol(name, waves(2)),
        name != "height-ks",
    )


@pytest.mark.parametrize("name", CLASSES)
def test_extended_taylor_rejects_unsupported_options(name):
    with pytest.raises(ValueError, match="order=2, 3 or 4"):
        model(name, 2, order=1)
    with pytest.raises(ValueError, match="noise_symmetry"):
        model(name, 2, noise_symmetry="even")
    with pytest.raises(TypeError, match="noise_type"):
        model(name, 2, noise_type="multiplicative")


@pytest.mark.parametrize(
    "cls",
    [
        spde.StochasticAdvectionDiffusion,
        spde.bounded.StochasticCahnHilliard,
        spde.bounded.StochasticSwiftHohenberg,
    ],
)
def test_extended_taylor_unavailable_outside_real_periodic_drift(cls):
    with pytest.raises(TypeError, match="scheme"):
        cls(2, LENGTH, N, H, scheme="etdrk_taylor")


def test_vector_taylor_projects_every_joint_leaf():
    """Each channel uses the same potential, differentiated on its own axis."""
    key = jax.random.key(4701)
    vector = model("vector-burgers", 2)
    scalar = spde.StochasticReactionDiffusion(
        2,
        LENGTH,
        N,
        H,
        reaction=lambda u: 0 * u,
        first_order_coefficient=0,
        diffusivity=0.1,
        order=2,
        dealiasing_fraction=0.5,
        scheme="etdrk_taylor",
        noise_spectrum=Matern(7),
        mean_noise=False,
        sigma=SIGMA,
    )
    k = waves(2)
    gradient = 1j * k * (abs(k) != N // 2).all(axis=0)
    for projected, potential in zip(
        vector.sample_increment(key), scalar.sample_increment(key), strict=True
    ):
        expected = gradient * np.asarray(potential)
        np.testing.assert_array_equal(np.asarray(projected)[gradient == 0], 0)
        np.testing.assert_allclose(np.asarray(projected), expected, atol=0, rtol=2e-15)
