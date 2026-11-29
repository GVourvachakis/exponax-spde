"""Exact reflection geometry and half-domain OU laws."""

from itertools import product

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _registry import BATCH, chunks

import exponax_spde as spde
from exponax_spde.noise import Modes
from exponax_spde.symmetry import extend, restrict

CASES = (
    (spde.StochasticAllenCahn, ("even", "odd"), 2),
    (spde.StochasticDiffusion, ("even", "odd"), 2),
    (spde.StochasticBurgers, ("odd",), 1),
    (spde.StochasticKuramotoSivashinsky, ("even",), 2),
    (spde.StochasticKuramotoSivashinskyConservative, ("odd",), 1),
    (spde.StochasticCahnHilliard, ("even", "odd"), 2),
    (spde.StochasticSwiftHohenberg, ("even", "odd"), 2),
)


def _reflection(u, axis):
    return np.take(u, (-np.arange(u.shape[axis])) % u.shape[axis], axis=axis)


def _error(u, d, parity):
    sign = 1 if parity == "even" else -1
    return max(np.max(np.abs(u - sign * _reflection(u, -i))) for i in range(1, d + 1))


@pytest.mark.parametrize("parity", ["even", "odd"])
def test_half_grid_extensions(parity):
    half = jnp.arange(20.0).reshape(1, 4, 5)
    full = jax.jit(lambda u: extend(u, parity))(half)
    assert full.shape == (1, 6, 8)
    assert _error(np.asarray(full), 2, parity) == 0
    recovered = np.asarray(restrict(full, parity))
    target = np.array(half)
    if parity == "odd":
        target[:, [0, -1], :] = 0
        target[:, :, [0, -1]] = 0
    np.testing.assert_array_equal(recovered, target)
    with pytest.raises(ValueError, match="parity"):
        restrict(full, "mixed")
    with pytest.raises(ValueError, match="even"):
        restrict(full[..., :-1], parity)


@pytest.mark.parametrize(
    ("cls", "parity", "d"),
    [
        pytest.param(cls, parity, d, id=f"{cls.__name__}-{parity}")
        for cls, parities, d in CASES
        for parity in parities
    ],
)
def test_reflection_trajectory(cls, parity, d):
    n = 12
    options = {}
    if cls is spde.StochasticSwiftHohenberg and parity == "odd":
        options["polynomial_coefficients"] = (0.0, 0.0, 0.0, -1.0)
    model = cls(d, 2 * np.pi, n, 0.001, sigma=0.04, noise_symmetry=parity, **options)
    key = jax.random.key(310004)
    inc = np.asarray(
        ex.ifft(model.sample_increment(key), num_spatial_dims=d, num_points=n)
    )
    nodes = np.linspace(0, np.pi, n // 2 + 1)
    basis = np.cos(nodes) if parity == "even" else np.sin(nodes)
    field = jnp.asarray(0.15 * (basis if d == 1 else np.outer(basis, basis)))[None]
    u0 = extend(field, parity)
    rollout = jax.jit(spde.stochastic_rollout(model, 200))
    path = np.asarray(rollout(u0, key))
    error = _error(path, d, parity)
    inc_error = _error(inc, d, parity)
    print(f"{cls.__name__} {parity}: increment={inc_error:.4g} path={error:.4g}")
    assert inc_error <= 2e-15
    assert error <= 2e-13


@pytest.mark.parametrize(
    ("cls", "parity", "d"),
    [
        (spde.StochasticAdvectionDiffusion, "even", 1),
        (spde.StochasticNavierStokesVorticity, "even", 2),
        (spde.StochasticKolmogorovFlowVorticity, "odd", 2),
        (spde.StochasticBurgers, "even", 1),
        (spde.StochasticKuramotoSivashinsky, "odd", 1),
        (spde.StochasticKuramotoSivashinskyConservative, "even", 1),
        (spde.StochasticSwiftHohenberg, "odd", 2),
        (spde.StochasticDiffusion, "mixed", 1),
    ],
)
def test_unsupported_symmetry(cls, parity, d):
    with pytest.raises(ValueError, match="noise_symmetry"):
        cls(d, 2.0, 8, 0.01, noise_symmetry=parity)
    with pytest.raises(ValueError, match="requires additive"):
        spde.StochasticAllenCahn(
            1, 2.0, 8, 0.01, noise_symmetry="even", noise_type="multiplicative"
        )


def _basis(d, n, parity):
    m = n // 2
    nodes = np.arange(m + 1) / m
    degrees = range(m + 1) if parity == "even" else range(1, m)
    indices = np.asarray(list(product(degrees, repeat=d)))
    cos_or_sin = np.cos if parity == "even" else np.sin
    fields = np.stack(
        [
            np.prod(
                np.meshgrid(
                    *(cos_or_sin(np.pi * k * nodes) for k in mode), indexing="ij"
                ),
                axis=0,
            )
            for mode in indices
        ]
    )
    trapezoid = np.ones_like(nodes)
    trapezoid[[0, -1]] = 0.5
    weights = np.prod(np.meshgrid(*([trapezoid / m] * d), indexing="ij"), axis=0)
    norm2 = np.sum(fields.reshape(len(fields), -1) ** 2 * weights.ravel(), axis=1)
    return indices, fields.reshape(len(fields), -1) * weights.ravel(), norm2


@pytest.mark.parametrize("parity", ["even", "odd"])
@pytest.mark.parametrize("d", [1, 2])
def test_reflected_half_domain_law(d, parity):
    """Endpoint-trapezoid norms of an extension are 2^d times the half norms.

    Projection is orthogonal on the periodic grid. Hence a unit half-domain
    mode has projected modal variance 2^{-d} times h phi1(2hL) at unit sigma.
    A real Gaussian square has CV sqrt(2), giving 3,200 samples for 2.5% RSE.
    """
    n, h, nu = 8, 0.04, 0.03
    model = spde.StochasticDiffusion(
        d,
        2.0,
        n,
        h,
        diffusivity=nu,
        sigma=1.0,
        noise_alpha=0,
        noise_symmetry=parity,
    )
    indices, analysis, norm2 = _basis(d, n, parity)
    projections = jnp.asarray(analysis / np.sqrt(norm2[:, None]))
    linear = -nu * np.pi**2 * np.sum(indices**2, axis=1)
    z = 2 * h * linear
    target = (
        2.0 ** (-d) * h * np.divide(np.expm1(z), z, out=np.ones_like(z), where=z != 0)
    )

    @jax.jit
    def batch(key):
        increments = jax.vmap(model.sample_increment)(jax.random.split(key, BATCH))
        u = ex.ifft(increments, num_spatial_dims=d, num_points=n)
        half = u[(slice(None), 0, *((slice(n // 2 + 1),) * d))]
        return (half.reshape(BATCH, -1) @ projections.T) ** 2

    powers = chunks(batch, 3200, 310100 + d * 2 + int(parity == "odd"))
    mean = powers.mean(axis=0)
    se = powers.std(axis=0, ddof=1) / np.sqrt(len(powers))
    max_z = np.max(abs(mean - target) / se)
    max_rse = np.max(se / mean)
    print(f"half-law {d}D {parity}: max_z={max_z:.4f} max_RSE={max_rse:.5f}")
    for mode in [(1,) * d, (0,) * d, (0,) * (d - 1) + (1,), (n // 2,) * d]:
        row = np.flatnonzero(np.all(indices == mode, axis=1))
        if len(row):
            i = row[0]
            print(
                f"basis {d}D {parity} mode={mode} mean={mean[i]:.7g} "
                f"SE={se[i]:.4g} target={target[i]:.7g} "
                f"raw variance factor={2 ** (-d) / norm2[i]:.3g}"
            )
    assert max_z <= 5 and max_rse <= 0.04
    if d == 2 and parity == "even":
        # (2.1) uses unnormalised cosine products. Convert half-orthonormal powers.
        expected = {(1, 1): 1.0, (0, 1): 0.5, (0, 0): 0.25, (n // 2, n // 2): 0.25}
        for mode, ratio in expected.items():
            i = np.flatnonzero(np.all(indices == mode, axis=1))[0]
            assert 0.25 / norm2[i] == pytest.approx(ratio, abs=2e-15)


def test_modes_orbits_and_heat_coarsening():
    n = 12
    h, nu, sigma = 0.02, 0.05, 0.3
    spectrum = Modes([(1, -2)], weights=[2.0])
    assert spectrum.decay_exponent == np.inf
    mask = np.asarray(spectrum(jnp.zeros((1, n, n // 2 + 1))))
    assert np.count_nonzero(mask) == 2
    np.testing.assert_array_equal(mask[0, [1, n - 1], 2], [2, 2])
    model, coarse = (
        spde.StochasticDiffusion(
            2,
            2.0,
            n,
            step,
            diffusivity=nu,
            sigma=sigma,
            noise_spectrum=spectrum,
            noise_symmetry="even",
        )
        for step in (h, 4 * h)
    )
    key = jax.random.key(310105)
    keys = jax.random.split(key, 4)
    incs = jax.jit(jax.vmap(model.sample_increment))(keys)
    coarsened = model.coarsen_increments(incs)
    x = np.arange(n) * (2.0 / n)
    mode = np.cos(np.pi * x)[:, None] * np.cos(2 * np.pi * x)[None, :]
    physical = np.asarray(ex.ifft(incs[0], num_spatial_dims=2, num_points=n))[0]
    np.testing.assert_allclose(physical, physical[0, 0] * mode, atol=1e-15, rtol=1e-14)

    u = ex.fft(jnp.asarray(mode)[None], num_spatial_dims=2)
    state = u
    for inc in incs:
        state = model.step_with_increment(state, inc)
    coarse_state = coarse.step_with_increment(u, coarsened)
    np.testing.assert_allclose(state, coarse_state, rtol=1e-13, atol=5e-14)
    z = -nu * np.pi**2 * 5
    result = ex.ifft(coarse_state - coarsened, num_spatial_dims=2, num_points=n)
    np.testing.assert_allclose(
        result[0], np.exp(4 * h * z) * mode, rtol=1e-13, atol=1e-14
    )

    def loss(sigma):
        selected = spde.StochasticDiffusion(
            2,
            2.0,
            n,
            h,
            diffusivity=nu,
            sigma=sigma,
            noise_spectrum=spectrum,
            noise_symmetry="even",
        )
        return jnp.sum(jnp.abs(selected.sample_increment(key)) ** 2)

    np.testing.assert_allclose(jax.jit(jax.grad(loss))(sigma), 2 * loss(sigma) / sigma)

    plain = spde.StochasticDiffusion(
        2, 2.0, n, 2 * h, sigma=sigma, noise_spectrum=spectrum
    )
    with pytest.raises(ValueError, match="matching noise_symmetry"):
        spde.richardson_weak_extrapolation(plain, model, result, 1, key, coupled=True)


@pytest.mark.parametrize(
    ("indices", "weights", "message"),
    [
        ([(1.5,)], None, "integer"),
        ([(1,), (-1,)], None, "once"),
        ([(1,), (2,)], [1], "one weight"),
        ([(1,)], [-1], "non-negative"),
    ],
)
def test_modes_invalid_definitions(indices, weights, message):
    with pytest.raises(ValueError, match=message):
        Modes(indices, weights)


def test_modes_grid_bounds():
    with pytest.raises(ValueError, match="out of bounds"):
        spde.StochasticDiffusion(1, 2.0, 8, 0.01, noise_spectrum=Modes([(5,)]))
    with pytest.raises(ValueError, match="dimension"):
        spde.StochasticDiffusion(2, 2.0, 8, 0.01, noise_spectrum=Modes([(2,)]))
