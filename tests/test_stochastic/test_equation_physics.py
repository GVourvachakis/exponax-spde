"""Independent laws for diffusion and scalar periodic Burgers."""

import inspect
import warnings

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _registry import BATCH, BURGERS, DIFFUSION, initial
from test_contracts import check_powers, convolution_factor

import exponax_spde as spde

N, EXTENT, END = 12, 1.3, 0.24
SIGMA, ALPHA = 0.35, 0.5


def diffusion_power(steps, stationary=False):
    model = DIFFUSION.stepper(
        N, END / steps, extent=EXTENT, sigma=SIGMA, noise_alpha=ALPHA
    )
    linear = DIFFUSION.linear_symbol(N, EXTENT)
    k = 2 * np.pi * np.fft.rfftfreq(N, d=EXTENT / N)
    rate = SIGMA**2 * (1 + k**2) ** -ALPHA / (EXTENT / N)
    if stationary:
        factors = np.divide(-0.5, linear, out=np.zeros_like(linear), where=linear < 0)
    else:
        factors = convolution_factor(linear, END)
    target = N * rate * factors

    def one(key):
        start_key, solve_key = jax.random.split(key)
        state = jnp.zeros((1, N // 2 + 1), dtype=jnp.complex128)
        if stationary:
            white = jax.random.normal(start_key, (1, N), dtype=jnp.float64)
            state = ex.fft(white) * jnp.sqrt(rate * factors)

        def step(state, key):
            return model.step_fourier(state, key=key), None

        final, _ = jax.lax.scan(step, state, jax.random.split(solve_key, steps))
        power = jnp.abs(final[0]) ** 2
        if stationary:
            return power[1:]
        return power

    batch = jax.jit(lambda key: jax.vmap(one)(jax.random.split(key, BATCH)))
    return batch, target[1:] if stationary else target


def test_diffusion_finite_time_and_spatial_mean_variance():
    """Each mode integrates exp(2Ls) against the noise rate from 0 to T.

    Raw rFFT contributes N. At DC the factor is T and dividing the power
    by N² gives sigma² q_0 T/extent. The analytic target is dt-independent.
    """
    estimates = []
    for id_, steps in ((20, 12), (21, 24)):
        batch, target = diffusion_power(steps)
        mean, se = check_powers(id_, batch, target)
        dc, dc_se = mean[0] / N**2, se[0] / N**2
        expected = SIGMA**2 * END / EXTENT
        print(
            f"Diffusion steps={steps} mean variance={dc:.8g} ±{dc_se:.4g} "
            f"target={expected:.8g}"
        )
        assert abs(dc - expected) <= 5 * dc_se
        estimates.append((mean, se))
    (left, lse), (right, rse) = estimates
    discrepancy = np.max(np.abs(left - right) / np.hypot(lse, rse))
    print(f"Diffusion dt comparison: max discrepancy={discrepancy:.4f} SE")
    assert discrepancy <= 5


def test_diffusion_stationary_negative_modes():
    """Starting at the Gaussian invariant law leaves sigma² q / (-2L) unchanged.

    Only L<0 modes have this law. The initial-field amplitude uses the
    independently derived raw rFFT and cell-volume normalisations.
    """
    check_powers(22, *diffusion_power(12, stationary=True))


def test_burgers_preserves_mean_at_zero_sigma():
    u = initial(N)
    for conservative in (True, False):
        model = BURGERS.stepper(
            N, END / 12, extent=EXTENT, sigma=0, conservative=conservative
        )
        result = model(u, key=jax.random.key(44))
        np.testing.assert_allclose(result.mean(), u.mean(), rtol=0, atol=1e-14)


def burgers_mean_power(conservative):
    steps = 12
    model = BURGERS.stepper(
        N,
        END / steps,
        extent=EXTENT,
        sigma=SIGMA,
        noise_alpha=ALPHA,
        conservative=conservative,
    )
    u_hat = ex.fft(initial(N))

    def one(key):
        def step(state, key):
            return model.step_fourier(state, key=key), None

        final, _ = jax.lax.scan(step, u_hat, jax.random.split(key, steps))
        return ((final[0, 0] - u_hat[0, 0]).real / N) ** 2

    batch = jax.jit(lambda key: jax.vmap(one)(jax.random.split(key, BATCH)))
    return batch, np.asarray(SIGMA**2 * END / EXTENT)


@pytest.mark.parametrize(
    "conservative", [True, False], ids=["conservative", "advective"]
)
def test_burgers_forced_mean_variance(conservative):
    """Viscous Burgers drift has zero DC so the spatial mean is Brownian.

    The full derivative has zero average and the alternative uses the
    zero quadratic form of a skew-adjoint spectral derivative.
    """
    check_powers(23 if conservative else 24, *burgers_mean_power(conservative))


@pytest.mark.parametrize(
    ("d", "alpha", "warn"),
    [(1, 0, False), (2, 0, True), (3, 0.5, True), (3, 0.6, False), (4, 1, True)],
)
def test_diffusion_dimension_and_regularity(d, alpha, warn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", spde.NoiseRegularityWarning)
        stepper = spde.StochasticDiffusion(d, 1.3, 4, 0.01, noise_alpha=alpha)
    records = [w for w in caught if issubclass(w.category, spde.NoiseRegularityWarning)]
    assert bool(records) == warn
    if warn:
        assert str(records[0].message).startswith("Additive diffusion noise")
        assert records[0].filename == __file__
    u = jnp.zeros((1,) + (4,) * d)
    result = stepper(u, key=jax.random.key(42))
    assert result.shape == u.shape
    assert np.isfinite(np.asarray(result)).all()


def test_diffusion_scalar_diffusivity_and_burgers_scope():
    for diffusivity in (0, -1, [0.1], np.eye(2), float("inf"), float("nan")):
        with pytest.raises(ValueError, match="positive scalar"):
            spde.StochasticDiffusion(2, 1.0, 8, 0.01, diffusivity=diffusivity)

    scalar = spde.StochasticDiffusion(
        2, 1.0, 8, 0.01, diffusivity=jnp.asarray(0.1), sigma=0
    )
    reference = ex.stepper.Diffusion(2, 1.0, 8, 0.01, diffusivity=0.1)
    u = jnp.arange(64.0).reshape((1, 8, 8))
    np.testing.assert_array_equal(scalar(u, key=jax.random.key(30)), reference(u))

    with pytest.raises(ValueError, match="1-D only[.].*StochasticVectorBurgers"):
        spde.StochasticBurgers(2, 1.0, 8, 0.01)
    with warnings.catch_warnings():
        warnings.simplefilter("error", spde.NoiseRegularityWarning)
        spde.StochasticBurgers(1, 1.0, 8, 0.01, noise_alpha=0)
        spde.StochasticDiffusion(3, 1.0, 4, 0.01, noise_alpha=0, sigma=0)


@pytest.mark.parametrize(
    ("stepper", "upstream"),
    [
        (spde.StochasticDiffusion, ex.stepper.Diffusion),
        (spde.StochasticBurgers, ex.stepper.Burgers),
        (spde.StochasticKuramotoSivashinsky, ex.stepper.KuramotoSivashinsky),
        (
            spde.StochasticKuramotoSivashinskyConservative,
            ex.stepper.KuramotoSivashinskyConservative,
        ),
    ],
)
def test_constructor_matches_upstream(stepper, upstream):
    params = dict(inspect.signature(stepper).parameters)
    for name in ("sigma", "noise_alpha", "noise_spectrum", "noise_symmetry"):
        assert params.pop(name).kind is inspect.Parameter.KEYWORD_ONLY
    if stepper in (
        spde.StochasticBurgers,
        spde.StochasticKuramotoSivashinskyConservative,
        spde.StochasticKuramotoSivashinsky,
    ):
        scheme = params.pop("scheme")
        assert scheme.kind is inspect.Parameter.KEYWORD_ONLY
        assert scheme.default == "etdrk"
    mean_noise = params.pop("mean_noise")
    assert mean_noise.kind is inspect.Parameter.KEYWORD_ONLY
    assert mean_noise.default is (
        upstream in (ex.stepper.Diffusion, ex.stepper.Burgers)
    )
    reference = inspect.signature(upstream).parameters
    assert list(params) == list(reference)
    for name, param in params.items():
        assert param.kind == reference[name].kind
        assert param.default == (1 if name == "order" else reference[name].default)
