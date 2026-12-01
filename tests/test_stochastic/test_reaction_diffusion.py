"""Fixed-grid verification of the experimental additive schemes."""

from itertools import combinations_with_replacement
from math import factorial
from warnings import catch_warnings, simplefilter

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exponax_spde import NoiseRegularityWarning, StochasticReactionDiffusion

EWP = ("ewp", "ewp_ou")
LENGTH = 2 * np.pi


def _precision(enabled):
    # JAX 0.6 exposes the same context manager under experimental.
    if hasattr(jax, "enable_x64"):
        return jax.enable_x64(enabled)
    return jax.experimental.enable_x64(enabled)


def spectral_grid(d, n):
    axes = [np.fft.fftfreq(n, d=1 / n)] * (d - 1) + [np.fft.rfftfreq(n, d=1 / n)]
    k = np.stack(np.meshgrid(*axes, indexing="ij"))
    # Half rule: ex retains frequencies up to f * floor(N/2) - 1.
    mask = np.all(np.abs(k) <= n // 4 - 1, axis=0)
    return np.sum(k**2, axis=0), mask


def stepper(scheme, d, n, h, nu, r, sigma, alpha, f=jnp.sin):
    return StochasticReactionDiffusion(
        d,
        LENGTH,
        n,
        h,
        reaction=f,
        first_order_coefficient=-r,
        diffusivity=nu,
        sigma=sigma,
        noise_alpha=alpha,
        scheme=scheme,
        dealiasing_fraction=0.5,
    )


def oracle_case(scheme, d):
    n, h, nu, r, sigma, alpha = 8, 1 / 32, 0.07, 0.6, 0.7, 3
    k_sq, mask = spectral_grid(d, n)
    linear = -(nu * k_sq + r)
    axes = tuple(range(1, d + 1))
    rng = np.random.default_rng(4401)
    u, dw, integral, ou = [
        np.fft.rfftn(rng.normal(size=(1,) + (n,) * d), axes=axes) for _ in range(4)
    ]
    y = np.fft.irfftn(mask * u, s=(n,) * d, axes=axes)
    f = np.sin(y)
    F = np.fft.rfftn(f, axes=axes) * mask
    if scheme == "etdrk":
        expected = np.exp(h * linear) * u + np.expm1(h * linear) / linear * F + ou
    else:
        tangent = np.fft.irfftn(
            mask * (h**2 / 2 * (linear * u + F) + integral), s=(n,) * d, axes=axes
        )
        weights = np.full(n // 2 + 1, 2)
        weights[[0, -1]] = 1
        # Raw per-mode rate N^d sigma² q/dx^d; inverse squares divide by N^(2d).
        c = sigma**2 * np.sum(weights * (1 + k_sq) ** -alpha * mask) / LENGTH**d
        body = h * f + np.cos(y) * tangent - h**2 / 4 * f * c
        correction = np.fft.rfftn(body, axes=axes) * mask
        if scheme == "ewp":
            correction = correction + dw + linear * (integral - h / 2 * dw)
        expected = np.exp(h * linear) * u + np.exp(h / 2 * linear) * correction
        if scheme == "ewp_ou":
            expected = expected + ou
    return (n, h, nu, r, sigma, alpha), u, (dw, integral, ou), expected


def advance_with_supplied(scheme, d, params, u, draws):
    model = stepper(scheme, d, *params)
    if scheme == "etdrk":
        inc = jnp.asarray(draws[-1])
    else:
        draw_type = type(model.sample_increment(jax.random.key(0)))
        count = 2 if scheme == "ewp" else 3
        inc = draw_type(*map(jnp.asarray, draws[:count]))
    return np.asarray(jax.jit(lambda y, w: model.step_with_increment(y, w))(u, inc))


@pytest.mark.parametrize("scheme", ("etdrk", *EWP))
@pytest.mark.parametrize("d", (1, 2))
def test_supplied_increment_numpy_step(scheme, d):
    """Use supplied noise and independent NumPy rFFT drift formulae."""
    params, u, draws, expected = oracle_case(scheme, d)
    actual = advance_with_supplied(scheme, d, params, u, draws)
    error = np.max(np.abs(actual - expected)) / np.max(np.abs(expected))
    print(f"NumPy oracle maximum normwise error {error:.6g}")
    assert error <= 1e-12


def covariance(linear, h, rate):
    roots, weights = np.polynomial.legendre.leggauss(24)
    t = (1 + roots) * h / 2
    kernel = np.stack(
        (
            np.ones_like(linear[..., None] * t),
            np.broadcast_to(t, (*linear.shape, t.size)),
            np.exp(linear[..., None] * t),
        ),
        axis=-1,
    )
    return rate[..., None, None] * np.einsum(
        "...qi,...qj,q->...ij", kernel, kernel, weights * h / 2
    )


@pytest.mark.parametrize("d", (1, 2))
@pytest.mark.parametrize("scheme", EWP)
@pytest.mark.parametrize("factor", (1, 2, 4))
def test_ewp_increment_covariance(d, scheme, factor):
    """Integrate 1, h-s and exp(a(h-s)) against the raw modal rate.

    Orthonormal real pairs have Var(XY)=Var(X)Var(Y)+Cov(X,Y)^2.
    Circular complex pairs halve the variance of Re(X conj(Y)). With 4096
    paths the exact relative SE is below 2.5% for all tested entries.
    """
    n, h, nu, r, sigma, alpha = 8, 1 / 64, 0.05, 0.4, 0.7, 3
    k_sq, mask = spectral_grid(d, n)
    model = stepper(scheme, d, n, h, nu, r, sigma, alpha)
    key = jax.random.fold_in(
        jax.random.key(4402), d * 100 + factor * 10 + (scheme == "ewp_ou")
    )
    raw_rate = n**d * sigma**2 * (1 + k_sq) ** -alpha / (LENGTH / n) ** d
    expected = covariance(-(nu * k_sq + r), h * factor, raw_rate)
    count = 2 if scheme == "ewp" else 3

    @jax.jit
    @jax.vmap
    def draw(key):
        if factor == 1:
            return model.sample_increment(key)
        draws = jax.vmap(model.sample_increment)(jax.random.split(key, factor))
        return model.coarsen_increments(draws)

    axes = tuple(range(2, 2 + d))
    pieces = [[] for _ in range(count)]
    for keys in jax.random.split(key, 4096).reshape(32, 128):
        sampled = jax.device_get(draw(keys))
        for blocks, values in zip(pieces, sampled, strict=True):
            blocks.append(values)
    samples = [np.concatenate(part) for part in pieces]
    max_z, max_rse = 0.0, 0.0
    for i, j in combinations_with_replacement(range(count), 2):
        sample = np.real(samples[i] * np.conj(samples[j]))[:, 0]
        target = expected[..., i, j]
        se = sample.std(axis=0, ddof=1) / np.sqrt(len(sample))
        max_z = max(max_z, np.max(np.abs(sample.mean(axis=0) - target) / se))
        max_rse = max(max_rse, np.max(se / np.abs(target)))
    for sample in samples:
        se = np.maximum(sample.std(axis=0, ddof=1) / np.sqrt(len(sample)), 1e-100)
        assert np.max(np.abs(sample.mean(axis=0) / se)) <= 5
    physical = np.fft.irfftn(samples[0] * mask, s=(n,) * d, axes=axes)
    points = physical[(slice(None),) + (0,) * (d + 1)]
    squares = points**2 / (h * factor)
    weights = np.full(n // 2 + 1, 2)
    weights[[0, -1]] = 1
    c = np.sum(weights * raw_rate * mask) / n ** (2 * d)
    se = squares.std(ddof=1) / np.sqrt(len(squares))
    point_z, point_rse = abs(squares.mean() - c) / se, se / c
    print(
        f"{scheme}, d={d}, factor={factor}, M=4096: covariance max z={max_z:.4f}, "
        f"RSE={max_rse:.4%}; point rate z={point_z:.4f}, RSE={point_rse:.4%}"
    )
    assert max(max_z, point_z) <= 5
    assert max(max_rse, point_rse) <= 0.04


@pytest.mark.parametrize("scheme", EWP)
def test_ewp_coarsening_replay(scheme):
    h = 1 / 64
    models = [
        stepper(scheme, 2, 8, size * h, 0.05, 0.4, 0.7, 3, lambda x: 0 * x)
        for size in (1, 2, 4)
    ]
    draw = jax.jit(jax.vmap(models[0].sample_increment))
    fine = draw(jax.random.split(jax.random.key(4402), 4))
    split = jax.tree_util.tree_map(lambda v: v.reshape(2, 2, *v.shape[1:]), fine)
    paired = jax.jit(jax.vmap(models[0].coarsen_increments))(split)
    twice = models[1].coarsen_increments(paired)
    once = models[0].coarsen_increments(fine)
    for a, b in zip(twice, once, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-13, rtol=1e-14)
    if scheme == "ewp_ou":
        zero = jnp.zeros_like(once.convolution)
        advanced = jax.jit(
            lambda state: jax.lax.scan(
                lambda u, inc: (models[0].step_with_increment(u, inc), None),
                state,
                fine,
            )[0]
        )(zero)
        np.testing.assert_allclose(
            advanced, models[2].step_with_increment(zero, once), atol=1e-13, rtol=1e-14
        )


@pytest.mark.parametrize("x64", (False, True))
def test_conditional_ou_residual(x64, monkeypatch):
    """Isolate the third white draw and compare with squared orthogonal error."""
    roots, weights = np.polynomial.legendre.leggauss(24)
    t, weights = (1 + roots) / 2, weights / 2
    basis = np.sqrt(3) * (2 * t - 1)
    key = jax.random.key(4403)
    last = jax.random.split(key, 3)[-1]

    def third_only(key, shape, dtype):
        hit = jnp.all(jax.random.key_data(key) == jax.random.key_data(last))
        return jnp.broadcast_to(hit.astype(dtype), shape)

    with _precision(x64):
        zero_mode = stepper("ewp_ou", 1, 8, 1.0, 0.05, 0.0, 1.0, 3)
        ordinary_draw = jax.jit(lambda k: zero_mode.sample_increment(k))(key)
        np.testing.assert_array_equal(
            ordinary_draw.convolution[0, 0], ordinary_draw.delta_w[0, 0]
        )
        assert ordinary_draw.delta_w[0, 0] != 0

    monkeypatch.setattr(jax.random, "normal", third_only)
    maximum = 0.0
    with _precision(x64):
        for z in (0, -0.001, 0.001, -0.05, 0.05, -0.5, 0.5, -1, 1, -2, 2):
            model = stepper("ewp_ou", 1, 8, 1.0, 0.05, -z, 1.0, 3)
            draw = jax.jit(lambda k, model=model: model.sample_increment(k))(key)
            actual = float(draw.convolution[0, 0].real) * np.sqrt(LENGTH / 8) / 8
            if z == 0:
                np.testing.assert_array_equal(
                    draw.convolution[0, 0], draw.delta_w[0, 0]
                )
                continue
            remainder = sum((z * t) ** i / factorial(i) for i in range(2, 25))
            residual = (
                remainder
                - weights @ remainder
                - basis * (weights @ (basis * remainder))
            )
            expected = np.sqrt(weights @ (residual**2))
            maximum = max(maximum, abs(actual / expected - 1))
    print(f"x64={x64}: maximum conditional residual SD error={maximum:.6g}")
    assert maximum <= (1e-10 if x64 else 1e-5)


@pytest.mark.parametrize("scheme", EWP)
def test_ewp_deterministic_order(scheme):
    """The additive Taylor correction leaves O(h³) deterministic local error."""
    n = 16
    k_sq, mask = spectral_grid(1, n)
    linear = -(0.05 * k_sq + 1)
    initial = np.fft.rfft(np.cos(np.arange(n) * LENGTH / n))[None]

    def velocity(y):
        return linear * y + mask * np.fft.rfft(np.sin(np.fft.irfft(mask * y, n)))

    count = 2**13
    ref = initial.copy()
    for _ in range(count):
        k1 = velocity(ref)
        k2 = velocity(ref + k1 / (2 * count))
        k3 = velocity(ref + k2 / (2 * count))
        k4 = velocity(ref + k3 / count)
        ref += (k1 + 2 * k2 + 2 * k3 + k4) / (6 * count)
    steps = 2 ** np.arange(4, 8)
    errors = []
    for count in steps:
        model = stepper(scheme, 1, n, 1 / int(count), 0.05, 1, 0, 3)
        zero = model.sample_increment(jax.random.key(4404))
        result = jax.jit(
            lambda start, count=count, model=model, zero=zero: jax.lax.fori_loop(
                0, count, lambda _, y: model.step_with_increment(y, zero), start
            )
        )(initial)
        errors.append(np.linalg.norm(np.fft.irfft(np.asarray(result) - ref, n)))
    slope = np.polyfit(-np.log(steps), np.log(errors), 1)[0]
    print(f"{scheme} deterministic order {slope:.6f}; errors {errors}")
    assert 1.9 <= slope <= 2.1


@pytest.mark.parametrize("d", (1, 2))
@pytest.mark.parametrize("order", (1, 2, 3, 4))
def test_periodic_reaction_diffusion_allen_cahn_parity(d, order):
    n, nu, lam, h = 16, 0.05, 0.7, 1 / 64
    params = dict(diffusivity=nu, dealiasing_fraction=0.5, order=order)
    stochastic = StochasticReactionDiffusion(
        d,
        LENGTH,
        n,
        h,
        reaction=lambda u: -lam * u**3,
        first_order_coefficient=lam,
        sigma=0,
        **params,
    )
    deterministic = ex.stepper.reaction.AllenCahn(
        d,
        LENGTH,
        n,
        h,
        first_order_coefficient=lam,
        third_order_coefficient=-lam,
        **params,
    )
    u = jnp.asarray(np.random.default_rng(4401).normal(size=(1,) + (n,) * d))
    u_hat = ex.fft(u)
    key = jax.random.key(4404)
    pairs = (
        (jax.jit(lambda v: stochastic(v, key=key))(u), deterministic(u)),
        (
            jax.jit(lambda v: stochastic.step_fourier(v, key=key))(u_hat),
            deterministic.step_fourier(u_hat),
        ),
    )
    error = max(np.max(np.abs(a - b)) / np.max(np.abs(b)) for a, b in pairs)
    print(f"Allen–Cahn parity d={d}, order={order}: {error:.6g}")
    assert error <= 1e-12


@pytest.mark.parametrize("scheme", ("etdrk", *EWP))
def test_reaction_diffusion_float32(scheme):
    params, u, draws, _ = oracle_case(scheme, 1)
    with _precision(True):
        expected = advance_with_supplied(scheme, 1, params, u, draws)
    with _precision(False):
        actual = advance_with_supplied(scheme, 1, params, u, draws)
    assert np.isfinite(actual).all()
    assert actual.dtype == np.complex64
    assert np.max(np.abs(actual - expected)) / np.max(np.abs(expected)) <= 1e-5


@pytest.mark.parametrize("scheme", EWP)
@pytest.mark.parametrize(
    "options,match",
    [
        ({"noise_type": "multiplicative"}, "additive"),
        ({"noise_symmetry": "even"}, "noise_symmetry"),
        ({"boundary": "dirichlet"}, "periodic"),
        ({"order": 2}, "order=1"),
    ],
)
def test_reaction_diffusion_options(scheme, options, match):
    with pytest.raises(ValueError, match=match):
        StochasticReactionDiffusion(
            1, LENGTH, 8, 0.1, reaction=jnp.sin, scheme=scheme, **options
        )


def test_ewp_smoothness_warning():
    with pytest.warns(NoiseRegularityWarning, match="Matérn alpha"):
        stepper("ewp", 1, 8, 0.1, 0.05, 1, 1, 2.49)
    with catch_warnings(record=True) as captured:
        simplefilter("always", NoiseRegularityWarning)
        stepper("ewp", 1, 8, 0.1, 0.05, 1, 1, 2.5)
        stepper("ewp", 1, 8, 0.1, 0.05, 1, 0, 1)
    assert not any(issubclass(w.category, NoiseRegularityWarning) for w in captured)
