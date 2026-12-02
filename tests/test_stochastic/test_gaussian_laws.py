"""Exact finite-time conserved powers and matched Gaussian equilibria."""

import json
import warnings
from functools import lru_cache

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_wagner_platen_order import BATCH, display

from exponax_spde import (
    NoiseRegularityWarning,
    StochasticBurgers,
    StochasticCahnHilliard,
    StochasticNavierStokesVorticity,
)
from exponax_spde.noise import Conservative, Matern, Modes

L = 2 * np.pi
LEVELS = (3, 4, 5, 6, 7)
EQUILIBRIUM_PATHS = (4544, 4992)


@lru_cache(maxsize=4)
def real_basis(n, d, retained):
    """Build orthonormal cos/sin and single real DC/Nyquist coordinates."""
    volume = L**d
    coords = 2 * np.pi * np.indices((n,) * d) / n
    signed = np.rint(np.fft.fftfreq(n) * n).astype(int)
    modes, forms, fields = [], [], []
    for i in np.ndindex((n,) * d):
        j = tuple(-k % n for k in i)
        k = tuple(int(signed[r]) for r in i)
        if i > j or (
            retained is not None and (not any(k) or max(map(abs, k)) > retained)
        ):
            continue
        phase = np.einsum("i,i...->...", k, coords)
        scale = np.sqrt((1 if i == j else 2) / volume)
        modes.append(k)
        forms.append("cos")
        fields.append(scale * np.cos(phase))
        if i != j:
            modes.append(k)
            forms.append("sin")
            fields.append(scale * np.sin(phase))
    return np.asarray(modes), tuple(forms), np.stack(fields)


def transforms(n, d, fields):
    """Raw forward DFT; the inverse coordinate map uses the cell volume."""
    axes = tuple(range(-d, 0))
    ncoords = len(fields)
    basis = jnp.asarray(fields.reshape(ncoords, -1))

    def pack(y):
        return jnp.fft.rfftn((y @ basis).reshape((n,) * d), axes=axes)[None]

    def unpack(u):
        physical = jnp.fft.irfftn(u, s=(n,) * d, axes=axes)
        return (basis @ physical.reshape(-1)) * (L / n) ** d

    return pack, unpack


@lru_cache(maxsize=4)
def cook_case(d, curvature):
    n = 8
    modes, forms, fields = real_basis(n, d, None)
    pack, unpack = transforms(n, d, fields)
    k2 = np.square(modes).sum(axis=1)
    model = StochasticCahnHilliard(
        d,
        L,
        n,
        1 / 8,
        diffusivity=0.1,
        gamma=0.05,
        first_order_coefficient=curvature,
        third_order_coefficient=0,
        order=1,
        sigma=np.sqrt(0.05),
        noise_spectrum=Conservative(Matern(0)),
    )
    x0 = pack(jnp.zeros(len(modes)).at[0].set(0.31 * np.sqrt(L**d)))

    def path(key):
        def step(u, key):
            y = model.step_with_increment(u, model.sample_increment(key))
            return y, unpack(y)

        _, all_y = jax.lax.scan(step, x0, jax.random.split(key, 4))
        return all_y[jnp.array([1, 3])]

    return jax.jit(jax.vmap(path)), modes, forms, k2


def batches(f, key, count):
    return np.concatenate(
        [
            np.asarray(f(keys))
            for keys in jax.random.split(key, count).reshape(-1, BATCH)
        ]
    )


@pytest.mark.parametrize("d,curvature", [(1, 1.0), (1, -1.0), (2, 1.0), (2, -1.0)])
def test_cook_finite_time_gaussian(d, curvature):
    """Check S=r expm1(2at)/(2a), with the exact rt limit and zero DC."""
    case = (d - 1) * 2 + int(curvature < 0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", NoiseRegularityWarning)
        f, modes, forms, k2 = cook_case(d, curvature)
    texts = [str(w.message) for w in caught if w.category is NoiseRegularityWarning]
    print(
        f"Cook d={d} curvature={curvature:g} NoiseRegularityWarning: {texts or 'none'}"
    )
    pilot = batches(f, jax.random.fold_in(jax.random.key(5121), case), 1024)
    assert np.isfinite(pilot).all()
    paths = 4096
    y = batches(f, jax.random.fold_in(jax.random.key(5122), case), paths)
    np.testing.assert_allclose(y[:, :, 0], 0.31 * np.sqrt(L**d), atol=2e-13, rtol=0)
    a = -0.1 * k2[1:] * (curvature + 0.05 * k2[1:])
    rate = 0.05 * k2[1:]
    for i, t in enumerate((0.25, 0.5)):
        integrated = np.full(a.shape, t)
        np.divide(np.expm1(2 * a * t), 2 * a, out=integrated, where=a != 0)
        expected = rate * integrated
        actual = np.mean(y[:, i, 1:] ** 2, axis=0)
        se = expected * np.sqrt(2 / paths)
        z = (actual - expected) / se
        ratio = actual.sum() / expected.sum()
        aggregate_se = np.linalg.norm(se) / expected.sum()
        print(
            f"Cook d={d} curvature={curvature:g} t={t:g}: ratio={ratio:.9g} "
            f"SE={aggregate_se:.7g} max |z|={np.max(abs(z)):.7g}"
        )
        print(
            json.dumps(
                dict(
                    model="Cook",
                    d=d,
                    curvature=curvature,
                    t=t,
                    modes=modes[1:].tolist(),
                    forms=forms[1:],
                    expected=expected.tolist(),
                    mean=actual.tolist(),
                    se=se.tolist(),
                    z=z.tolist(),
                )
            )
        )
        assert np.max(abs(z)) <= 4 and abs(ratio - 1) <= 3 * aggregate_se
        assert np.max(se / actual) <= 0.04


def target(d, k2):
    if d == 1:
        return np.full_like(k2, 0.125, dtype=float), 0.1 * k2
    return 1 / (1 / k2 + 2), 0.1 * k2 + 0.05


@pytest.mark.parametrize("d", [1, 2])
def test_conservative_galerkin_rates_and_divergence(d):
    """An alias-free retained nonlinear drift conserves its quadratic invariants."""
    n = 16
    modes, _, basis = real_basis(n, d, 4)
    pack, unpack = transforms(n, d, basis)
    derivative = ex.spectral.build_derivative_operator(d, L, n)
    drift = (
        ex.nonlin_fun.ConvectionNonlinearFun(
            d,
            n,
            conservative=True,
            derivative_operator=derivative,
            dealiasing_fraction=2 / 3,
        )
        if d == 1
        else ex.nonlin_fun.VorticityConvection2d(
            d, n, derivative_operator=derivative, dealiasing_fraction=2 / 3
        )
    )

    def retained(y):
        return unpack(drift(pack(y)))

    k2 = np.square(modes).sum(axis=1)
    y = jax.random.normal(jax.random.fold_in(jax.random.key(5120), d), (len(modes),))
    v = np.asarray(jax.jit(retained)(y))
    jac = np.asarray(jax.jit(jax.jacfwd(retained))(y))
    coefficients = np.asarray(y)
    e = coefficients if d == 1 else coefficients / k2

    def scaled_rate(weight):
        return float(abs(weight @ v) / (np.linalg.norm(weight) * np.linalg.norm(v)))

    energy = scaled_rate(e)
    z = scaled_rate(coefficients)
    trace = float(np.trace(jac))
    print(
        f"conservation d={d}: E relative={energy:.7g}, Z relative={z:.7g}, "
        f"divergence={trace:.7g}"
    )
    assert max(energy, z, abs(trace)) <= 1e-12


@lru_cache(maxsize=4)
def equilibrium(d, levels):
    n = 16
    modes, forms, basis = real_basis(n, d, 4)
    pack, unpack = transforms(n, d, basis)
    k2 = np.square(modes).sum(axis=1)
    covariance, damping = target(d, k2)
    cos = np.asarray(forms) == "cos"
    spectrum = Modes(
        [tuple(k) for k in modes[cos]],
        weights=(2 * damping * cos * covariance)[cos],
        reflect=False,
    )
    options = dict(
        diffusivity=0.1,
        order=4,
        dealiasing_fraction=2 / 3,
        sigma=1,
        noise_spectrum=spectrum,
    )
    cls = StochasticBurgers if d == 1 else StochasticNavierStokesVorticity
    if d == 1:
        options.update(conservative=True, mean_noise=False)
    else:
        options["drag"] = -0.05
    models = tuple(cls(d, L, n, 2.0**-j, **options) for j in levels)
    fine = models[-1]

    def path(key):
        start, noise = jax.random.split(key)
        y0 = jax.random.normal(start, (len(k2),)) * jnp.sqrt(covariance)
        num_steps = 2 ** levels[-1]
        kicks = jax.vmap(fine.sample_increment)(jax.random.split(noise, num_steps))
        u0 = pack(y0)
        out = []
        for j, model in zip(levels, models, strict=True):
            group = kicks.reshape(2**j, -1, *u0.shape)
            coarse = (
                jax.vmap(fine.coarsen_increments)(group) if j < levels[-1] else kicks
            )

            def step(u, w, model=model):
                return model.step_with_increment(u, w), None

            u, _ = jax.lax.scan(step, u0, coarse)
            out.append(unpack(u))
        return jnp.stack(out)

    return jax.jit(jax.vmap(path)), modes, forms, k2, covariance


def moment_samples(y, k2, covariance, d):
    square = y**2
    energy = (square if d == 1 else square / k2).sum(axis=-1) / 2
    norms = [(square / covariance).mean(axis=-1), energy]
    if d == 2:
        norms.append(square.sum(axis=-1) / 2)
    return square, np.stack(norms, axis=-1)


@pytest.mark.slow
@pytest.mark.parametrize("d", [1, 2])
def test_matched_gaussian_equilibrium(d):
    """Start from the target invariant law, then quantify numerical bias."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", NoiseRegularityWarning)
        f, modes, forms, k2, covariance = equilibrium(d, LEVELS)
    texts = [str(w.message) for w in caught if w.category is NoiseRegularityWarning]
    print(f"Gaussian d={d} NoiseRegularityWarning: {texts or 'none'}")
    paths = EQUILIBRIUM_PATHS[d - 1]
    y = batches(f, jax.random.fold_in(jax.random.key(5125), d), paths)
    square, moments = moment_samples(y, k2, covariance, d)
    expected_e = (covariance if d == 1 else covariance / k2).sum() / 2
    expected = [1, expected_e]
    if d == 2:
        expected.append(covariance.sum() / 2)
    observed = moments.mean(axis=0)
    se = moments.std(axis=0, ddof=1) / np.sqrt(paths)
    ratios = observed / expected
    ratio_se = se / expected
    turnover = np.sqrt(2 * expected_e / L**d)
    biases = abs(ratios[:-1, 0] - 1)
    slope = np.polyfit(-np.asarray(LEVELS[:-1]) * np.log(2), np.log(biases), 1)[0]
    print(f"Gaussian d={d}, T=1 ({turnover:.7g} eddy turnovers):")
    print(f"aggregate and energy/enstrophy ratios: {display(ratios)}")
    print(f"ratio SEs: {display(ratio_se)}")
    print(f"coarse absolute ratio bias slope {slope:.7g} DIAGNOSTIC")
    mean = square[:, -1].mean(axis=0)
    modal_se = square[:, -1].std(axis=0, ddof=1) / np.sqrt(paths)
    z = (mean - covariance) / modal_se
    print(
        f"max |z|={np.max(abs(z)):.7g}, max observed RSE={np.max(modal_se / mean):.7g}"
    )
    print(
        json.dumps(
            dict(
                model="Gaussian",
                d=d,
                modes=modes.tolist(),
                forms=forms,
                expected=covariance.tolist(),
                mean=mean.tolist(),
                se=modal_se.tolist(),
                z=z.tolist(),
            )
        )
    )
    assert np.max(abs(z)) <= 4 and np.max(modal_se / mean) <= 0.04
    assert np.all(abs(ratios[-1] - 1) <= 3 * ratio_se[-1])
