"""Independent Fourier and balance checks for the periodic vorticity steppers."""

import inspect
import warnings

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _registry import BATCH, chunks

import exponax_spde as spde
from exponax_spde.noise import Band, Matern

DOMAIN = 2 * np.pi
SCHEMES = (
    (spde.StochasticNavierStokesVorticity, ex.stepper.NavierStokesVorticity),
    (spde.StochasticKolmogorovFlowVorticity, ex.stepper.KolmogorovFlowVorticity),
)


def _grid(n):
    kx = np.fft.fftfreq(n, d=1 / n)[:, None]
    ky = np.fft.rfftfreq(n, d=1 / n)
    weight = np.full(len(ky), 2.0)
    weight[0] = 1
    if n % 2 == 0:
        weight[-1] = 1
    return kx**2 + ky**2, weight


def _injection_rate(power_rate, norms):
    return np.sum(norms * power_rate, axis=(1, 2))


def _initial(n):
    x = 2 * jnp.pi * jnp.arange(n) / n
    y = x[None, :]
    x = x[:, None]
    return (0.7 * jnp.sin(x) + 0.5 * jnp.cos(2 * y) + 0.4 * jnp.sin(x + y))[None]


@pytest.mark.parametrize(("cls", "upstream"), SCHEMES)
@pytest.mark.parametrize("order", range(1, 5))
def test_vorticity_upstream_bit_parity(cls, upstream, order):
    args = (2, DOMAIN, 16, 0.01)
    params = {"order": order, "drag": -0.23}
    ref = upstream(*args, **params)
    model = cls(*args, **params, sigma=0)
    u = _initial(16) + 0.3
    fourier = ex.fft(u)
    key = jax.random.key(290300)
    assert np.asarray(model(u, key=key)).tobytes() == np.asarray(ref(u)).tobytes()
    assert (
        np.asarray(model.step_fourier(fourier, key=key)).tobytes()
        == np.asarray(ref.step_fourier(fourier)).tobytes()
    )


def test_vorticity_convection_conserves_energy_enstrophy_and_mean():
    n = 16
    k_squared, weights = _grid(n)
    derivative = ex.spectral.build_derivative_operator(2, DOMAIN, n)
    nonlinear = ex.nonlin_fun.VorticityConvection2d(
        2,
        n,
        convection_scale=1.0,
        derivative_operator=derivative,
        dealiasing_fraction=2 / 3,
    )
    fields = jax.random.normal(jax.random.key(290301), (4, 1, n, n))
    omega = np.asarray(jax.vmap(ex.fft)(fields)) * ((k_squared <= 9) & (k_squared > 0))
    convection = np.asarray(jax.jit(jax.vmap(nonlinear))(jnp.asarray(omega)))
    psi = np.divide(-omega, k_squared, out=np.zeros_like(omega), where=k_squared > 0)
    errors = []
    for field in (omega, psi):
        terms = weights * (field.conj() * convection).real
        error = np.max(
            np.abs(terms.sum(axis=(-2, -1))) / np.sum(np.abs(terms), axis=(-2, -1))
        )
        errors.append(error)
    dc = np.max(np.abs(convection[..., 0, 0])) / np.max(np.abs(convection))
    print(f"enstrophy={errors[0]:.6g}, energy={errors[1]:.6g}, DC={dc:.6g}")
    assert max(*errors, dc) <= 80 * np.finfo(np.float64).eps


@pytest.mark.parametrize(("cls", "upstream"), SCHEMES)
@pytest.mark.parametrize("drag", [0.0, -0.23])
def test_vorticity_mean_follows_only_deterministic_drag(cls, upstream, drag):
    n, h, steps = 8, 0.01, 10
    model = cls(2, DOMAIN, n, h, sigma=0.5, drag=drag, noise_spectrum=Band(0, 3))
    initial = _initial(n) + 0.3
    key = jax.random.key(290302)
    np.testing.assert_array_equal(model.sample_increment(key)[0, 0, 0], 0)
    state = jax.jit(spde.stochastic_rollout(model, steps, include_init=False))(
        initial, key
    )
    target = float(initial.mean()) * np.exp(drag * h * np.arange(1, steps + 1))
    np.testing.assert_allclose(
        np.asarray(state).mean(axis=(1, 2, 3)), target, rtol=1e-13
    )


@pytest.mark.parametrize(("cls", "upstream"), SCHEMES)
@pytest.mark.parametrize("use_band", [False, True], ids=["matern", "band"])
def test_vorticity_conditional_one_step_law(cls, upstream, use_band):
    """Each raw Gaussian Fourier coefficient has unnormalised power N².

    The exact OU kick integrates exp(2sL) with L=−ν|k|²+drag. Thus the
    conditional complex second moment is σ²N²q/dx² times this integral.
    The deterministic output is the conditional mean. DC is unforced.
    M=3200 follows the exact worst-case real Gaussian-square CV √2.
    """
    n, h, nu, drag, sigma = 8, 0.025, 0.13, -0.15, 0.4
    args = (2, DOMAIN, n, h)
    params = dict(diffusivity=nu, drag=drag, order=1)
    spectrum = Band(1, 2) if use_band else Matern(1.25, 1.2)
    model = cls(*args, **params, sigma=sigma, noise_spectrum=spectrum)
    ref = upstream(*args, **params)
    states = jnp.stack((ex.fft(jnp.zeros((1, n, n))), ex.fft(_initial(n))))
    label = cls.__name__
    k_squared, _ = _grid(n)
    linear = -nu * k_squared + drag
    q = (
        ((k_squared >= 1) & (k_squared <= 4)).astype(float)
        if use_band
        else (1 + 1.2**2 * k_squared) ** -1.25
    )
    q[0, 0] = 0
    target = (
        sigma**2
        * n**2
        / (DOMAIN / n) ** 2
        * q
        * np.expm1(2 * h * linear)
        / (2 * linear)
    )
    active = q > 0

    @jax.jit
    def batch(key):
        keys = jax.random.split(key, BATCH)
        expected = jax.vmap(ref.step_fourier)(states)
        actual = jax.vmap(
            lambda k: jax.vmap(lambda u: model.step_fourier(u, key=k))(states)
        )(keys)
        return (actual - expected)[:, :, 0]

    seed = 290320 + 2 * int(use_band) + int(cls is SCHEMES[1][0])
    kicks = chunks(batch, 3200, seed)
    np.testing.assert_allclose(kicks[:, :, ~active], 0, atol=8e-14)
    for name, values in zip(
        ("zero", "nonzero"), kicks.transpose(1, 0, 2, 3), strict=True
    ):
        z = values[:, active]
        power = abs(z) ** 2
        mean = power.mean(axis=0)
        se = power.std(axis=0, ddof=1) / np.sqrt(len(values))
        power_error = np.max(np.abs(mean - target[active]) / se)
        rse = np.max(se / mean)
        components = np.stack((z.real, z.imag), axis=-1)
        se_mean = components.std(axis=0, ddof=1) / np.sqrt(len(values))
        nontrivial = se_mean > 1e-14
        component_mean = components.mean(axis=0)
        np.testing.assert_allclose(component_mean[~nontrivial], 0, atol=8e-14)
        mean_error = np.max(np.abs(component_mean[nontrivial]) / se_mean[nontrivial])
        print(
            f"{label} {type(spectrum).__name__} {name}: "
            f"k²=1 power={mean[0]:.8g} ± {se[0]:.4g}"
            f" target={target[active][0]:.8g}; "
            f"max power={power_error:.4f} SE, mean={mean_error:.4f} SE, RSE={rse:.5f}"
        )
        assert power_error <= 5 and mean_error <= 5 and rse <= 0.04


@pytest.mark.parametrize(("cls", "upstream"), SCHEMES)
def test_vorticity_signatures_warnings_and_validation(cls, upstream):
    expected = dict(inspect.signature(upstream).parameters)
    actual = dict(inspect.signature(cls).parameters)
    assert set(actual) - set(expected) == {
        "sigma",
        "noise_alpha",
        "noise_spectrum",
        "noise_symmetry",
        "scheme",
    }
    assert actual["order"].default == 1
    assert actual["scheme"].default == "etdrk"
    assert actual["scheme"].kind is inspect.Parameter.KEYWORD_ONLY
    for name, param in expected.items():
        assert actual[name].kind is param.kind
        if name != "order":
            assert actual[name].default == param.default
    for name in ("sigma", "noise_alpha", "noise_spectrum", "noise_symmetry"):
        assert actual[name].kind is inspect.Parameter.KEYWORD_ONLY
    args = (2, DOMAIN, 8, 0.01)
    with pytest.warns(spde.NoiseRegularityWarning, match="decay exponent <= 0"):
        cls(*args, noise_spectrum=Matern(0))
    with warnings.catch_warnings():
        warnings.simplefilter("error", spde.NoiseRegularityWarning)
        cls(*args, noise_spectrum=Band(0, 2))
        cls(*args, sigma=0, noise_alpha=0)
    with pytest.warns(spde.NoiseRegularityWarning, match="decay exponent <= 2"):
        cls(*args, diffusivity=0, noise_spectrum=Matern(1))
    with warnings.catch_warnings():
        warnings.simplefilter("error", spde.NoiseRegularityWarning)
        cls(*args, diffusivity=0, noise_spectrum=Matern(1.25))
        cls(*args, diffusivity=0.01, noise_spectrum=Matern(1))
    with pytest.raises(ValueError, match="2-D"):
        cls(1, DOMAIN, 8, 0.01)
    with pytest.raises(ValueError, match="sigma"):
        cls(*args, sigma=-1)
    with pytest.raises(ValueError, match="diffusivity"):
        cls(*args, diffusivity=-1)
    with pytest.raises(ValueError, match="noise_alpha.*default"):
        cls(*args, noise_alpha=2, noise_spectrum=Band(0, 2))


N, T, FINEST = 16, 0.25, 128
FACTORS = (16, 8, 4, 2, 1)
NU, DRAG, SIGMA = 0.08, -0.23, 0.35
# Frozen from independent 1,024-path pilots using a 95% upper CV bound.
PATHS = (64, 64, 64)
SEEDS = (290410, 290411, 290412)
BOOTSTRAPS = (290420, 290421, 290422)


def _batch_trial(index):
    budget = index == 2
    cls, upstream = SCHEMES[index % 2]
    if budget:
        cls, upstream = SCHEMES[0]
    dt = T / FINEST
    params = dict(diffusivity=NU, drag=DRAG, order=1)
    if cls is SCHEMES[1][0]:
        params.update(injection_mode=2, injection_scale=0.5)
    models = tuple(
        cls(2, DOMAIN, N, dt * factor, sigma=SIGMA, noise_alpha=1.5, **params)
        for factor in FACTORS
    )
    drifts = tuple(upstream(2, DOMAIN, N, dt * factor, **params) for factor in FACTORS)
    fine = models[-1]
    draw = jax.vmap(fine.sample_increment)
    merge = jax.vmap(lambda a, b: fine.coarsen_increments(jnp.stack((a, b))))
    advance = tuple(jax.vmap(model.step_with_increment) for model in models)
    start = jnp.broadcast_to(ex.fft(_initial(N)), (BATCH, 1, N, N // 2 + 1))
    k_squared, weights = _grid(N)
    inv_k = np.divide(1, k_squared, out=np.zeros_like(k_squared), where=k_squared > 0)
    norms = (
        np.stack((np.broadcast_to(weights, k_squared.shape), weights * inv_k)) / N**4
    )
    rate = NU * k_squared - DRAG
    q = (1 + k_squared) ** -1.5
    q[0, 0] = 0
    power_rate = SIGMA**2 * N**4 / DOMAIN**2 * q

    def norm(u, factors):
        return jnp.einsum("bxy,kxy->bk", abs(u[:, 0]) ** 2, factors)

    def budget_row(state, next_state, drift, h):
        damped = jax.vmap(drift.step_fourier)(state)
        injection = power_rate * (-np.expm1(-2 * h * rate) / (2 * rate))
        integrated = 2 * h * norm(state, norms * rate) - h * _injection_rate(
            power_rate, norms
        )
        corrected = (
            norm(damped, norms)
            - norm(state, norms)
            + _injection_rate(injection, norms)
            + integrated
        )
        raw = norm(next_state, norms) - norm(state, norms) + integrated
        return jnp.stack((corrected, raw), axis=-1)

    @jax.jit
    def batch(key):
        def fine_tick(carry, tick):
            key, states, partial, budgets = carry
            key, sub = jax.random.split(key)
            increment = draw(jax.random.split(sub, BATCH))
            next_states, next_partial, next_budgets = [], [], []
            for factor, do_step, drift, state, acc, total in zip(
                FACTORS, advance, drifts, states, partial, budgets, strict=True
            ):
                gathered = merge(acc, increment)

                def update(operands, do_step=do_step, drift=drift, h=dt * factor):
                    current, accumulated, balance = operands
                    result = do_step(current, accumulated)
                    if budget:
                        balance = balance + budget_row(current, result, drift, h)
                    return result, jnp.zeros_like(accumulated), balance

                u, remaining, balance = jax.lax.cond(
                    (tick + 1) % factor == 0,
                    update,
                    lambda args: args,
                    (state, gathered, total),
                )
                next_states.append(u)
                next_partial.append(remaining)
                next_budgets.append(balance)
            return (
                key,
                tuple(next_states),
                tuple(next_partial),
                tuple(next_budgets),
            ), None

        init = (
            key,
            (start,) * len(FACTORS),
            (jnp.zeros_like(start),) * len(FACTORS),
            (jnp.zeros((BATCH, 2, 2)),) * len(FACTORS),
        )
        (_, terminal, _, balances), _ = jax.lax.scan(
            fine_tick, init, jnp.arange(FINEST)
        )
        if budget:
            return jnp.stack(balances, axis=1)
        return jnp.stack(
            [
                norm(a - b, norms)[:, 0]
                for a, b in zip(terminal[:-1], terminal[1:], strict=True)
            ],
            axis=1,
        )

    return batch


def _fit(samples, log_steps, seed, *, squared):
    weights = (log_steps - log_steps.mean()) / np.sum(
        (log_steps - log_steps.mean()) ** 2
    )
    factor = 0.5 if squared else 1.0

    def slopes(mean):
        return factor * np.einsum("i,...ij->...j", weights, np.log(np.abs(mean)))

    rng = np.random.default_rng(seed)
    resamples = []
    for _ in range(20):
        indices = rng.integers(len(samples), size=(100, len(samples)))
        resamples.extend(slopes(samples[indices].mean(axis=1)))
    return slopes(samples.mean(axis=0)), np.quantile(resamples, (0.025, 0.975), axis=0)


@pytest.mark.slow
@pytest.mark.parametrize("index", [0, 1], ids=["navier-stokes", "kolmogorov"])
def test_vorticity_coupled_strong_order(index):
    """Successive level pairs share exactly coarsened fine OU increments.

    Estimate RMS from squared, Parseval-weighted terminal errors, with the
    delta-method RSE. ETDRK1 uses first-order drift on this fixed grid.
    """
    samples = chunks(_batch_trial(index), PATHS[index], SEEDS[index])
    mean = samples.mean(axis=0)
    se = samples.std(axis=0, ddof=1) / (2 * np.sqrt(mean * len(samples)))
    slope, bounds = _fit(
        samples[..., None], np.log(FACTORS[:-1]), BOOTSTRAPS[index], squared=True
    )
    lower, upper = bounds[:, 0]
    rse = np.max(se / np.sqrt(mean))
    print(
        f"strong {SCHEMES[index][0].__name__}: M={len(samples)}, "
        f"RMS={np.sqrt(mean).tolist()}, SE={se.tolist()}, slope={slope[0]:.5f}, "
        f"paired 95%=[{lower:.5f}, {upper:.5f}], RSE={rse:.5f}"
    )
    assert 0.8 <= lower <= upper <= 1.2 and rse <= 0.04


@pytest.mark.slow
def test_navier_stokes_enstrophy_and_energy_budget_diagnostic():
    """Ito balance, with left-step quadrature and a zero-mean control variate.

    Weight the raw rFFT squares by Parseval multiplicities/N⁴, and divide
    each nonzero mode by |k|² for kinetic energy. Dissipation is
    2 Σ (ν|k|² − drag) E|ω|² in either norm. The noise injection rate is
    σ² Σ q̃, with q̃ carrying the same norm weights and Fourier units N⁴/ℓ².
    The gate uses E[‖ω_next‖² | ω] = ‖D(ω)‖² + E‖O‖², with modal kick
    power q̃∫exp(2sL)ds. This tests the deterministic part of the Itô
    budget. The conditional law tests check the noise amplitude.
    The coupled martingale term is nearly identical across time levels,
    so the raw residual plateaus when that term dominates.
    """
    full = chunks(_batch_trial(2), PATHS[2], SEEDS[2])
    samples, raw = full[..., 0], full[..., 1]
    mean = samples.mean(axis=0)
    se = samples.std(axis=0, ddof=1) / np.sqrt(len(samples))
    slope, bounds = _fit(samples, np.log(FACTORS), BOOTSTRAPS[2], squared=False)
    rse = np.max(se / np.abs(mean))
    for i, name in enumerate(("enstrophy", "energy")):
        lower, upper = bounds[:, i]
        print(
            f"DIAGNOSTIC {name}: M={len(samples)}, residual={mean[:, i].tolist()} "
            f"SE={se[:, i].tolist()}, raw={raw.mean(axis=0)[:, i].tolist()}, "
            f"slope={slope[i]:.5f}, paired 95%=[{lower:.5f}, {upper:.5f}], "
            f"RSE={rse:.5f}"
        )
    assert np.min(bounds[0]) >= 0.8 and rse <= 0.04
