"""Independent physical-grid oracles for the norm-tamed Allen–Cahn update."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from exponax import fft

from exponax_spde import StochasticAllenCahn


def stepper(d, n, length, h, **overrides):
    options = dict(diffusivity=0.1, lambda_=1.75, sigma=0.35, dealiasing_fraction=0.5)
    return StochasticAllenCahn(d, length, n, h, order=1, **(options | overrides))


@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("n", [8, 9, 16])
def test_norm_taming_parseval_agrees_with_physical(d, n):
    """Infer the implemented norm from the drift ratio, without private hooks."""
    length, h, reaction = 3.25, 0.125, 1.75
    shape = (n,) * d
    axes = tuple(range(-d, 0))
    rng = np.random.default_rng(np.random.SeedSequence([622200, d, n]))
    phase = 2 * np.pi * np.arange(n) / n
    # Nonzero mean and final-axis high-frequency content, including Nyquist.
    field = 1.2 + 0.35 * np.cos((n // 2) * phase) + 0.15 * rng.normal(size=shape)
    modes = np.meshgrid(
        *([np.fft.fftfreq(n) * n] * (d - 1)), np.fft.rfftfreq(n) * n, indexing="ij"
    )
    symbol = reaction - 0.1 * (2 * np.pi / length) ** 2 * sum(k**2 for k in modes)
    state = np.fft.rfftn(field[None], axes=axes)
    propagated = state * np.exp(h * symbol)
    errors = []
    for mask_fraction in (0.5, None):
        mask = (
            True
            if mask_fraction is None
            else np.logical_and.reduce([np.abs(k) <= n // 4 - 1 for k in modes])
        )
        retained = np.fft.irfftn(state * mask, s=shape, axes=axes)
        cube = np.fft.rfftn(-reaction * retained**3, axes=axes) * mask
        cubic_grid = np.fft.irfftn(cube, s=shape, axes=axes)
        expected = np.sqrt((length / n) ** d * np.sum(cubic_grid**2))
        options = dict(sigma=0.0, dealiasing_fraction=mask_fraction)
        norm = stepper(d, n, length, h, taming="norm", **options)
        plain = stepper(d, n, length, h, use_taming=False, **options)

        @jax.jit
        def advance(x):
            kick = jnp.zeros_like(x)
            return norm.step_with_increment(x, kick), plain.step_with_increment(x, kick)  # noqa: B023

        tamed, untamed = (np.asarray(x) - propagated for x in advance(state))
        # The scalar applied to the cubic is the same at every retained mode.
        ratio = (np.vdot(untamed, tamed) / np.vdot(untamed, untamed)).real
        inferred = (1 / ratio - 1) / h
        errors.append(float(abs(inferred - expected) / expected))
    print(dict(d=d, n=n, masked=errors[0], unmasked=errors[1]))
    assert max(errors) <= 1e-13


@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("n", [8, 16])
def test_norm_tamed_update_against_numpy(d, n):
    """Pre/post project the cubic, use cell volume in its L² norm, then add OU."""
    length, h, reaction, nu = 3.25, 0.125, 1.75, 0.1
    dx = length / n
    shape = (n,) * d
    axes = tuple(range(-d, 0))
    rng = np.random.default_rng(np.random.SeedSequence([622201, d, n]))
    mesh = np.meshgrid(*(np.arange(n) * 2 * np.pi / n for _ in range(d)), indexing="ij")
    u = 0.55 + sum(0.13 * np.cos(x) + 0.18 * np.sin(n // 4 * x) for x in mesh)
    u += 0.02 * rng.normal(size=shape)
    u_hat = np.fft.rfftn(u[None], axes=axes)
    kick = np.fft.rfftn((0.07 * rng.normal(size=(1, *shape))), axes=axes)
    grid = np.meshgrid(
        *([np.fft.fftfreq(n) * n] * (d - 1)), np.fft.rfftfreq(n) * n, indexing="ij"
    )
    retained = np.logical_and.reduce([np.abs(k) <= n // 4 - 1 for k in grid])
    projected = np.fft.irfftn(u_hat * retained, s=shape, axes=axes)
    drift_hat = retained * np.fft.rfftn(-reaction * projected**3, axes=axes)
    drift = np.fft.irfftn(drift_hat, s=shape, axes=axes)
    norm = np.sqrt(dx**d * np.sum(drift**2))
    z = h * (reaction - nu * (2 * np.pi / length) ** 2 * sum(k**2 for k in grid))
    phi1 = np.divide(np.expm1(z), z, out=np.ones_like(z), where=z != 0)
    ref = np.exp(z) * u_hat + h * phi1 * drift_hat / (1 + h * norm) + kick
    norm_tamed = stepper(d, n, length, h, taming="norm")
    result = np.asarray(
        jax.jit(lambda u, dw: norm_tamed.step_with_increment(u, dw))(u_hat, kick)
    )
    rel = np.max(np.abs(result - ref)) / np.max(np.abs(ref))
    print(dict(d=d, n=n, physical_norm=float(norm), relative=float(rel)))
    assert rel <= 1e-13

    linear = stepper(d, n, length, h, lambda_=0.0, taming="norm")
    plain = stepper(d, n, length, h, lambda_=0.0, use_taming=False)
    key = jax.random.fold_in(jax.random.fold_in(jax.random.key(622201), d), n)
    np.testing.assert_array_equal(
        linear.sample_increment(key), plain.sample_increment(key)
    )
    both = jax.jit(
        lambda u, dw: (
            linear.step_with_increment(u, dw),
            plain.step_with_increment(u, dw),
        )
    )
    np.testing.assert_array_equal(*both(u_hat, kick))


def test_norm_tamed_deterministic_order():
    """On the constant mode, compare with the exact cubic ODE at T=1."""
    n, length, u0 = 16, 2 * np.pi, 0.4
    hs = 2.0 ** -np.arange(5, 10)
    u_hat = fft(jnp.full((1, n), u0), num_spatial_dims=1)
    exact = u0 * np.exp(1) / np.sqrt(1 + u0**2 * np.expm1(2))
    errors = []
    for h in hs:
        method = stepper(1, n, length, float(h), lambda_=1.0, sigma=0.0, taming="norm")
        kick = jnp.zeros_like(u_hat)

        @jax.jit
        def run(u):
            return jax.lax.fori_loop(
                0,
                round(1 / h),  # noqa: B023
                lambda _, v: method.step_with_increment(v, kick),  # noqa: B023
                u,
            )

        got = np.fft.irfft(np.asarray(run(u_hat)), n=n)
        errors.append(float(np.max(np.abs(got - exact))))
    order = float(np.polyfit(np.log(hs), np.log(errors), 1)[0])
    print(dict(h=hs.tolist(), error=errors, order=order))
    assert 0.9 <= order <= 1.1


def test_taming_default_remains_pointwise():
    args = 1, 8, 3.25, 0.125
    x = fft(jnp.full((1, 8), 0.7), num_spatial_dims=1)
    default, explicit = stepper(*args), stepper(*args, taming="pointwise")
    kick = jnp.zeros_like(x)
    np.testing.assert_array_equal(
        default.step_with_increment(x, kick), explicit.step_with_increment(x, kick)
    )


@pytest.mark.parametrize(
    "overrides",
    [
        dict(taming="bad"),
        dict(use_taming=False),
        dict(noise_type="multiplicative"),
        dict(noise_symmetry="even"),
        dict(scheme="lie"),
    ],
)
def test_unsupported_norm_taming(overrides):
    with pytest.raises(ValueError, match="taming"):
        stepper(1, 8, 3.25, 0.125, **({"taming": "norm"} | overrides))
    with pytest.raises(ValueError, match="taming"):
        StochasticAllenCahn(1, 3.25, 8, 0.125, taming="norm", order=2)
