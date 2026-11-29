"""Bounded transforms, mirrored deterministic reference and exact modal noise."""

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _registry import BATCH, chunks
from scipy import fft

import exponax_spde as spde
from exponax_spde import bounded, functionals

STEPPERS = (
    ("diff", bounded.StochasticDiffusion, ex.stepper.Diffusion, {"diffusivity": 0.05}),
    (
        "ac",
        bounded.StochasticAllenCahn,
        ex.stepper.reaction.AllenCahn,
        {"diffusivity": 0.05},
    ),
    (
        "ch",
        bounded.StochasticCahnHilliard,
        ex.stepper.reaction.CahnHilliard,
        {"diffusivity": 0.2, "gamma": 0.03},
    ),
    ("sh", bounded.StochasticSwiftHohenberg, ex.stepper.reaction.SwiftHohenberg, {}),
)
BOUNDARIES = ("neumann", "dirichlet")
ODD_POLYNOMIAL = (0.0, 0.0, 0.0, -1.0)


def params(name, options, boundary):
    result = dict(options)
    if name != "diff":
        result["dealiasing_fraction"] = 0.5
    if name == "sh" and boundary == "dirichlet":
        result["polynomial_coefficients"] = ODD_POLYNOMIAL
    return result


def _field(d, m, boundary):
    coords = (np.arange(m) + 0.5) / m
    basis = np.cos if boundary == "neumann" else np.sin

    def mode(k):
        axes = np.meshgrid(
            *([basis(np.pi * k * coords)] * d), indexing="ij", sparse=True
        )
        result = 1.0
        for a in axes:
            result = result * a
        return result

    return jnp.asarray(
        0.21 * mode(1) + 0.08 * mode(4) + (0.32 if boundary == "neumann" else 0)
    )[None]


def _mirror(field, boundary):
    sign = 1 if boundary == "neumann" else -1
    for axis in range(1, field.ndim):
        field = jnp.concatenate((field, sign * jnp.flip(field, axis)), axis=axis)
    return field


@pytest.mark.parametrize("boundary", BOUNDARIES)
@pytest.mark.parametrize("d", [1, 2, 3])
@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_bounded_transforms_against_scipy(boundary, d, dtype):
    shape = (2,) + (7,) * d
    field = jax.random.normal(jax.random.key(320111), shape, dtype=dtype)
    axes = tuple(range(1, d + 1))
    transform, inverse = (
        (fft.dctn, fft.idctn) if boundary == "neumann" else (fft.dstn, fft.idstn)
    )
    modal = jax.jit(lambda u: bounded.to_coefficients(u, boundary))(field)
    oracle = transform(np.asarray(field), axes=axes, norm="ortho")
    back = jax.jit(lambda c: bounded.to_physical(c, boundary))(modal)
    recovered = inverse(oracle, axes=axes, norm="ortho")
    tolerance = 2e-6 if dtype == jnp.float32 else 8e-15
    transform_error = np.max(abs(np.asarray(modal) - oracle))
    inverse_error = np.max(abs(np.asarray(back) - recovered))
    print(
        f"transform {boundary} d={d} {field.dtype}: "
        f"forward={transform_error:.4g} inverse={inverse_error:.4g}"
    )
    assert modal.dtype == back.dtype == field.dtype
    np.testing.assert_allclose(modal, oracle, rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(back, recovered, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize(
    ("name", "cls", "periodic", "options"), STEPPERS, ids=[case[0] for case in STEPPERS]
)
@pytest.mark.parametrize("boundary", BOUNDARIES)
@pytest.mark.parametrize("d", [1, 2, 3])
@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_bounded_mirrored_deterministic_equivalence(
    name, cls, periodic, options, boundary, d, order
):
    m, h, steps = 6, 1e-4, 200
    settings = params(name, options, boundary)
    # Exercise bounded Allen–Cahn's default against an explicit half-grid mask.
    bounded_settings = options if name == "ac" else settings
    model = cls(
        d, 1.0, m, h, order=order, boundary=boundary, sigma=0, **bounded_settings
    )
    if name == "ac":
        assert model.dealiasing_fraction == 0.5
    ref = periodic(
        d, 2.0, 2 * m, h, **settings, **({} if name == "diff" else {"order": order})
    )
    start = _field(d, m, boundary)
    coefficients = model.to_coefficients(start)
    zero = jnp.zeros_like(coefficients)
    run = jax.jit(
        lambda u: jax.lax.fori_loop(
            0, steps, lambda _, v: model.step_with_increment(v, zero), u
        )
    )
    run_ref = jax.jit(lambda u: jax.lax.fori_loop(0, steps, lambda _, v: ref(v), u))
    final = model.to_physical(run(coefficients))
    expected = run_ref(_mirror(start, boundary))[(slice(None),) + (slice(m),) * d]
    error = float(np.max(abs(np.asarray(final) - np.asarray(expected))))
    print(f"mirror {name} {boundary} d={d} order={order}: max_abs={error:.5g}")
    np.testing.assert_allclose(final, expected, rtol=0, atol=1e-11)


def _symbol(name, k_squared):
    if name == "diff":
        return -0.05 * k_squared
    if name == "ac":
        return 1 - 0.05 * k_squared
    if name == "ch":
        return 0.2 * k_squared * (1 - 0.03 * k_squared)
    return 0.7 - (1 - k_squared) ** 2


@pytest.mark.parametrize(
    ("name", "cls", "_periodic", "options"),
    STEPPERS,
    ids=[case[0] for case in STEPPERS],
)
@pytest.mark.parametrize("boundary", BOUNDARIES)
@pytest.mark.parametrize("basis", ["orthonormal", "unnormalised"])
def test_bounded_modal_law(name, cls, _periodic, options, boundary, basis):
    """The physical orthonormal basis has independent mode noise power q.

    The Euclidean grid coefficients are larger by dx^{-d/2}, so their
    exact convolution power is sigma² q h phi1(2hL)/dx^d. A unit raw sine
    or cosine coefficient instead carries its squared basis norm.
    Real Gaussian-square CV sqrt(2) prescribes 3,200 paths at 2.5% RSE.
    """
    d, m, length, h, sigma = 2, 6, 1.7, 0.03, 0.25
    model = cls(
        d,
        length,
        m,
        h,
        sigma=sigma,
        boundary=boundary,
        noise_basis=basis,
        noise_spectrum=spde.noise.Matern(1.25),
        **params(name, options, boundary),
    )
    low = int(boundary == "dirichlet")
    j = np.arange(low, low + m)
    k2 = (np.pi * j / length) ** 2
    k2 = k2[:, None] + k2[None, :]
    q = (1 + k2) ** -1.25
    if basis == "unnormalised":
        weights = np.where(j == (m if low else 0), length, length / 2)
        q *= weights[:, None] * weights[None, :]
    if name == "ch" and low == 0:
        q[0, 0] = 0
    z = 2 * h * _symbol(name, k2)
    f = h * np.divide(np.expm1(z), z, out=np.ones_like(z), where=z != 0)
    target = sigma**2 * q * f / (length / m) ** d

    @jax.jit
    def batch(key):
        keys = jax.random.split(key, BATCH)
        return jax.vmap(model.sample_increment)(keys)[:, 0] ** 2

    seed = (
        320200
        + 4 * [case[0] for case in STEPPERS].index(name)
        + 2 * low
        + int(basis == "unnormalised")
    )
    powers = chunks(batch, 3200, seed)
    active = target > 0
    mean = powers.mean(axis=0)
    se = powers.std(axis=0, ddof=1) / np.sqrt(len(powers))
    max_z = np.max(abs(mean[active] - target[active]) / se[active])
    max_rse = np.max(se[active] / mean[active])
    print(
        f"law {name} {boundary} {basis}: mode(0,0)={mean[0, 0]:.7g} "
        f"SE={se[0, 0]:.4g} target={target[0, 0]:.7g} "
        f"max_z={max_z:.4f} RSE={max_rse:.5f}"
    )
    np.testing.assert_array_equal(powers[:, ~active], 0)
    assert max_z <= 5 and max_rse <= 0.04


@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_bounded_modes_transforms_and_coupled_replay(boundary):
    low = int(boundary == "dirichlet")
    mode = low + 2
    sigma, h = 0.23, 0.01
    spectrum = spde.noise.Modes([(mode,)], weights=[2.0])
    fine, coarse = (
        bounded.StochasticDiffusion(
            1,
            1.7,
            8,
            dt,
            boundary=boundary,
            sigma=sigma,
            noise_spectrum=spectrum,
            mean_noise=False,
        )
        for dt in (h, 2 * h)
    )
    key = jax.random.key(320230)
    keys = jax.random.split(key, 2)
    draws = jax.jit(jax.vmap(fine.sample_increment))(keys)
    assert np.count_nonzero(np.asarray(draws)) == 2
    state = fine.to_coefficients(_field(1, 8, boundary))
    result = coarse.step_with_increment(state, fine.coarsen_increments(draws))
    fine_result = fine.step_with_increment(
        fine.step_with_increment(state, draws[0]), draws[1]
    )
    np.testing.assert_allclose(result, fine_result, rtol=1e-14, atol=1e-14)
    replay = fine.step_with_increment(state, draws[0])
    np.testing.assert_allclose(
        replay, fine.step_fourier(state, key=keys[0]), rtol=1e-14, atol=1e-14
    )
    # Independent SciPy inverse and the diagonal heat multiplier at the same sample.
    fn = fft.idctn if low == 0 else fft.idstn
    k2 = (np.pi * np.arange(low, low + 8) / 1.7) ** 2
    oracle = fn(
        np.exp(-0.01 * 0.01 * k2) * np.asarray(state) + np.asarray(draws[0]),
        axes=(1,),
        norm="ortho",
    )
    np.testing.assert_allclose(fine.to_physical(replay), oracle, rtol=1e-14, atol=1e-14)

    def loss(value):
        model = bounded.StochasticDiffusion(
            1, 1.7, 8, h, boundary=boundary, sigma=value, noise_spectrum=spectrum
        )
        return jnp.sum(model.sample_increment(key) ** 2)

    np.testing.assert_allclose(
        jax.jit(jax.grad(loss))(sigma), 2 * loss(sigma) / sigma, rtol=1e-13
    )
    estimate = spde.richardson_weak_extrapolation(
        coarse, fine, _field(1, 8, boundary), 2, key, num_samples=4, coupled=True
    )
    np.testing.assert_allclose(
        estimate["mean_coarse"], estimate["mean_fine"], rtol=1e-13, atol=1e-14
    )
    with pytest.raises(ValueError, match="bounded"):
        spde.stochastic_structure_factor(fine, 2, 4)


def test_bounded_boundary_validation_and_dc():
    with pytest.raises(ValueError, match="odd polynomial"):
        bounded.StochasticSwiftHohenberg(1, 1.0, 8, 0.01, boundary="dirichlet")
    with pytest.raises(ValueError, match="outside"):
        bounded.StochasticDiffusion(
            1,
            1.0,
            8,
            0.01,
            boundary="dirichlet",
            noise_spectrum=spde.noise.Modes([(0,)]),
        )
    with pytest.raises(ValueError, match="outside"):
        bounded.StochasticDiffusion(
            1, 1.0, 8, 0.01, noise_spectrum=spde.noise.Modes([(8,)])
        )
    for boundary in BOUNDARIES:
        model = bounded.StochasticDiffusion(
            1, 1.0, 8, 0.01, boundary=boundary, mean_noise=False
        )
        first = float(model.sample_increment(jax.random.key(320235))[0, 0])
        assert (first == 0) == (boundary == "neumann")


@pytest.mark.parametrize(
    ("name", "cls", "_periodic", "options"),
    STEPPERS,
    ids=[case[0] for case in STEPPERS],
)
@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_bounded_deterministic_energy_decay(name, cls, _periodic, options, boundary):
    m, h = 12, 0.001
    model = cls(
        1, 1.0, m, h, boundary=boundary, sigma=0, **params(name, options, boundary)
    )
    path = jax.jit(spde.stochastic_rollout(model, 40, include_init=True))(
        _field(1, m, boundary), jax.random.key(320240)
    )
    energy = {
        "diff": lambda _, u: functionals.quadratic_energy(u, boundary=boundary),
        "ac": functionals.ginzburg_landau,
        "ch": functionals.van_der_waals,
        "sh": functionals.swift_hohenberg,
    }[name]
    values = np.asarray(jax.jit(jax.vmap(lambda u: energy(model, u)))(path))
    increase = max(0.0, float(np.max(np.diff(values))))
    print(
        f"bounded energy {name} {boundary}: "
        f"E0={values[0]:.7g} E1={values[-1]:.7g} max_inc={increase:.4g}"
    )
    assert increase <= 1e-12 * np.max(abs(values))
    assert values[-1] < values[0]


def test_bounded_neumann_cahn_hilliard_mass():
    m = 12
    model = bounded.StochasticCahnHilliard(
        2, 1.0, m, 0.001, diffusivity=0.2, gamma=0.03
    )
    u0 = _field(2, m, "neumann")
    path = jax.jit(spde.stochastic_rollout(model, 200))(u0, jax.random.key(320246))
    error = np.max(abs(np.asarray(path).mean(axis=(1, 2, 3)) - float(u0.mean())))
    print(f"bounded CH mass: max_abs={error:.4g}")
    assert error <= 1e-13
