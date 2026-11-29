"""Round-off, band membership, projected gradients and ETD1 stability."""

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import exponax_spde as spde
from exponax_spde import functionals

NARROW = ((11, 19), (17, 29), (23, 37), (29, 44))
WIDE = tuple(
    zip(
        (10, 15, 16, 17, 18, 19, 20, 21),
        (249, 327, 343, 361, 373, 387, 405, 419),
        strict=True,
    )
)


@pytest.mark.parametrize("n", [7, 8])
@pytest.mark.parametrize("parity", ["even", "odd"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_gather_projection_is_bitwise_flip_roll(n, parity, dtype):
    u = jax.random.normal(jax.random.key(320001), (1, n, n + 1, n + 2), dtype=dtype)
    sign = 1 if parity == "even" else -1

    @jax.jit
    def flip_roll(field):
        for axis in range(1, field.ndim):
            reflected = jnp.roll(jnp.flip(field, axis=axis), 1, axis=axis)
            field = (field + sign * reflected) * 0.5
        return field

    new = jax.jit(lambda field: spde.symmetry.project(field, parity))(u)
    actual, expected = np.asarray(new), np.asarray(flip_roll(u))
    assert actual.tobytes() == expected.tobytes()
    print(f"projection {dtype.__name__} {parity} n={n}: bitwise equal")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_bsw_closed_band_counts(dtype):
    """Fig. 2 counts are closed quarter-annuli, while §2.1 uses open bounds."""
    k = jnp.pi * jnp.arange(128 // 2 + 1, dtype=dtype)
    k_squared = k[:, None] ** 2 + k[None, :] ** 2
    for width, rows in [(1, NARROW), (10, WIDE)]:
        counts = []
        for start, _ in rows:
            lower, upper = (
                (start - 0.5, start + 0.5) if width == 1 else (start, start + 10)
            )
            counts.append(
                int(spde.noise.Band(np.pi * lower, np.pi * upper)(k_squared).sum())
            )
        print(f"Band {k.dtype} width={width}: {counts}")
        assert counts == [expected for _, expected in rows]


@pytest.mark.parametrize("equation", ["AC", "CH", "SH"])
def test_galerkin_energy_gradient_matches_projected_drift(equation):
    n, h, extent = 16, 0.001, 2 * np.pi
    x = np.arange(n) * extent / n
    u = 0.21 + 0.3 * np.cos(x) + 0.14 * np.cos(6 * x)
    v = 0.1 + 0.2 * np.cos(x) + 0.5 * np.cos(6 * x)
    k = np.fft.rfftfreq(n, d=1 / n)
    k2 = k**2
    mask = k <= 3
    pu = np.fft.irfft(mask * np.fft.rfft(u), n=n)
    kwargs = dict(sigma=0, dealiasing_fraction=0.5)
    if equation == "AC":
        model = spde.StochasticAllenCahn(
            1, extent, n, h, diffusivity=0.1, use_taming=False, **kwargs
        )
        energy = functionals.ginzburg_landau
        quadratic, nonlinear, mobility = 0.1 * k2 - 1, pu**3, np.ones_like(k)
    elif equation == "CH":
        model = spde.StochasticCahnHilliard(
            1, extent, n, h, diffusivity=0.2, gamma=0.025, **kwargs
        )
        energy = functionals.van_der_waals
        quadratic, nonlinear, mobility = 0.2 * (0.025 * k2 - 1), 0.2 * pu**3, k2
    else:
        model = spde.StochasticSwiftHohenberg(1, extent, n, h, **kwargs)
        energy = functionals.swift_hohenberg
        quadratic, nonlinear, mobility = (
            (1 - k2) ** 2 - 0.7,
            pu**3 - pu**2,
            np.ones_like(k),
        )

    u_hat = np.fft.rfft(u)
    chemical = quadratic * u_hat + mask * np.fft.rfft(nonlinear)
    expected = extent * np.mean(np.fft.irfft(chemical, n=n) * v)
    eps = 1e-5
    difference = (
        energy(model, jnp.asarray(u + eps * v)[None])
        - energy(model, jnp.asarray(u - eps * v)[None])
    ) / (2 * eps)
    error = abs(float(difference) - expected)
    print(
        f"Galerkin {equation}: directional={float(difference):.12g} "
        f"oracle={expected:.12g} abs_err={error:.4g}"
    )
    np.testing.assert_allclose(difference, expected, atol=5e-9, rtol=1e-7)

    linear = -mobility * quadratic
    z = h * linear
    factor = h * np.divide(np.expm1(z), z, out=np.ones_like(z), where=z != 0)
    target = u_hat - factor * mobility * chemical
    state = model.step_with_increment(
        jnp.asarray(u_hat)[None], jnp.zeros_like(jnp.asarray(u_hat))[None]
    )
    np.testing.assert_allclose(state[0], target, rtol=1e-11, atol=2e-12)


def _frozen_bound(epsilon, u, cutoff):
    j = np.arange(cutoff + 1, dtype=float)
    kappa = np.pi**2 * (j[:, None] ** 2 + j[None, :] ** 2)
    linear = kappa * (1 - epsilon**2 * kappa)
    total = linear - 3 * u**2 * kappa
    with np.errstate(divide="ignore", invalid="ignore"):
        g = -2 * linear / total
        bounds = np.where(g > -1, np.log1p(g) / linear, np.inf)
        bounds = np.where((linear == 0) & (total < 0), -2 / total, bounds)
    bounds[0, 0] = np.inf
    index = np.unravel_index(np.argmin(bounds), bounds.shape)
    return bounds[index], kappa[index]


@pytest.mark.parametrize(
    ("epsilon", "u", "cutoff", "reference"),
    [(0.025, 1, 15, 1.7e-4), (0.005, 1, 255, 6.6e-6), (0.005, 1.2, 255, 3.5e-6)],
)
def test_frozen_cahn_hilliard_etd1_bound(epsilon, u, cutoff, reference):
    h, kappa = _frozen_bound(epsilon, u, cutoff)
    print(
        f"ETD1 eps={epsilon} U={u} cutoff={cutoff}: h={h:.8g} "
        f"kappa={kappa:.7g} gamma*kappa={epsilon**2 * kappa:.6g}"
    )
    np.testing.assert_allclose(h, reference, rtol=0.04)
    linear = kappa * (1 - epsilon**2 * kappa)
    g = np.exp(h * linear) - 3 * u**2 * kappa * np.expm1(h * linear) / linear
    np.testing.assert_allclose(g, -1, atol=2e-14)


@pytest.mark.parametrize(("h", "expected_finite"), [(2e-4, True), (3e-4, False)])
def test_cahn_hilliard_deterministic_stress_steps(h, expected_finite):
    n, end = 64, 0.03
    x = np.arange(n) * 2 / n
    perturbation = 1e-9 * np.outer(np.cos(15 * np.pi * x), np.cos(15 * np.pi * x))
    u0 = jnp.asarray(1 + perturbation)[None]
    model = ex.stepper.reaction.CahnHilliard(
        2, 2.0, n, h, diffusivity=1.0, gamma=0.025**2, order=1, dealiasing_fraction=0.5
    )
    steps = round(end / h)
    run = jax.jit(
        lambda u: jax.lax.fori_loop(0, steps, lambda _, state: model(state), u)
    )
    final = np.asarray(run(u0))
    finite = bool(np.isfinite(final).all())
    print(
        f"stress N={n} h={h} steps={steps}: finite={finite} "
        f"max_abs={np.max(np.abs(final)):.7g}"
    )
    assert finite is expected_finite
    if finite:
        assert np.max(np.abs(final)) <= 3
