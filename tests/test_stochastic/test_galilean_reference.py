"""Galilean reference for mean-only Brownian forcing on a periodic grid."""

from functools import lru_cache
from math import hypot, sqrt
from statistics import NormalDist

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_independent_order import independent_level_order
from test_wagner_platen_order import HS, LEVELS, display, statistics

from exponax_spde import (
    StochasticBurgers,
    StochasticKuramotoSivashinsky,
    StochasticKuramotoSivashinskyConservative,
)
from exponax_spde.noise import Modes

N = 64
L = 2 * np.pi
B = 1.0
S = 0.5
SIGMA = S * sqrt(L)
BATCH = 64
FINE = 7
EQUATIONS = ("burgers", "ks-flux")
PATHS = (1408, 1024)
BANDS = {1: (0.85, 1.15), 4: (0.9, 1.1)}


def stepper(equation, level, order, sigma=SIGMA, *, scheme="etdrk"):
    common = dict(
        order=order,
        dealiasing_fraction=0.5,
        sigma=sigma,
        noise_spectrum=Modes([(0,)]),
        mean_noise=True,
    )
    if equation != "ks-height":
        common["scheme"] = scheme
    if equation == "burgers":
        return StochasticBurgers(
            1, L, N, 2.0**-level, diffusivity=0.1, convection_scale=B, **common
        )
    if equation == "ks-height":
        return StochasticKuramotoSivashinsky(
            1,
            L,
            N,
            2.0**-level,
            second_order_scale=0.1,
            fourth_order_scale=0.1,
            gradient_norm_scale=B,
            **common,
        )
    return StochasticKuramotoSivashinskyConservative(
        1,
        L,
        N,
        2.0**-level,
        second_order_scale=0.1,
        fourth_order_scale=0.1,
        convection_scale=B,
        **common,
    )


def initial():
    x = jnp.arange(N) * (L / N)
    return ex.fft((0.5 * jnp.sin(x) + 0.125 * jnp.cos(2 * x))[None]).at[0, 0].set(0)


def l2_squared(delta):
    # The raw rFFT has inverse factor 1/N and weights 1 on DC and Nyquist.
    weights = jnp.full(N // 2 + 1, 2).at[0].set(1).at[-1].set(1)
    return (L / N**2) * jnp.sum(weights * jnp.abs(delta[..., 0, :]) ** 2, axis=-1)


@lru_cache(maxsize=24)
def zero_noise(equation, level, order=4):
    drift = stepper(equation, level, order, sigma=0).step_fourier
    return jax.jit(
        lambda u: jax.lax.fori_loop(
            0, 2**level, lambda _, x: drift(x, key=jax.random.key(0)), u
        )
    )(initial())


def predicted(equation):
    reference = zero_noise(equation, 13)
    wave = jnp.arange(N // 2 + 1) * (2 * jnp.pi / L)
    return abs(B) * S * sqrt(float(l2_squared(1j * wave * reference)) / 3)


def brownian_pairs(key, fine):
    h = 2.0**-fine
    a, b = jax.random.normal(key, (2, 2**fine), dtype=jnp.float64)
    return sqrt(h) * a, h**1.5 * (a / 2 + b / (2 * sqrt(3)))


def coarsen(dw, integral, fine, level):
    r = 2 ** (fine - level)
    pieces = dw.reshape(-1, r)
    weights = 2.0**-fine * jnp.arange(r - 1, -1, -1)
    return pieces.sum(axis=-1), (integral.reshape(-1, r) + pieces * weights).sum(
        axis=-1
    )


def path_terminal(equation, level, order, dw):
    model = stepper(equation, level, order)
    start = initial()
    # Only the raw DC coefficient is forced: FFT of a constant s*dw is N*s*dw.
    zero = jnp.zeros_like(start)

    def advance(state, kick):
        return model.step_with_increment(state, zero.at[0, 0].set(N * S * kick)), None

    return jax.lax.scan(advance, start, dw)[0]


def exact_terminal(equation, dw, integral, fine, reference):
    if equation == "ks-height":
        return reference.at[0, 0].add(N * S * jnp.sum(dw))
    # Coarsening to the single interval also sums W(t_i)*h_f + I_i in order.
    total_dw, total_integral = coarsen(dw, integral, fine, 0)
    wave = jnp.arange(N // 2 + 1) * (2 * jnp.pi / L)
    phase = jnp.exp(-1j * wave * B * S * total_integral[0])
    return (reference * phase).at[0, 0].add(N * S * total_dw[0])


@lru_cache(maxsize=12)
def batch_error(equation, levels, orders):
    reference = zero_noise(equation, 13)

    def one_path(key):
        dw, integral = brownian_pairs(key, FINE)
        exact = exact_terminal(equation, dw, integral, FINE, reference)
        return jnp.asarray(
            [
                [
                    l2_squared(
                        path_terminal(
                            equation,
                            level,
                            order,
                            coarsen(dw, integral, FINE, level)[0],
                        )
                        - exact
                    )
                    for order in orders
                ]
                for level in levels
            ]
        )

    return jax.jit(jax.vmap(one_path))


def samples(equation, levels, orders, key, paths):
    simulate = batch_error(equation, levels, orders)
    batches = [
        np.asarray(simulate(keys))
        for keys in jax.random.split(key, paths).reshape(-1, BATCH)
    ]
    return np.concatenate(batches).transpose(1, 2, 0)


def paired_statistics(squared):
    rng = np.random.default_rng(4512)
    logs = np.log(HS)
    x = logs - logs.mean()
    slope_weights = x / (x @ x)
    fits, adjacent, rms = [], [], []
    for _ in range(40):
        picks = rng.integers(squared.shape[-1], size=(100, squared.shape[-1]))
        values = np.sqrt(squared[:, picks].mean(axis=-1))
        log_rms = np.log(values)
        fits.extend(slope_weights @ log_rms)
        adjacent.extend((np.diff(log_rms, axis=0) / np.diff(logs)[:, None]).T)
        rms.extend(values.T)
    return np.asarray(fits), np.asarray(adjacent), np.asarray(rms)


def test_height_ks_uniform_noise_changes_only_mean():
    fine = 5
    dw, integral = brownian_pairs(jax.random.key(4501), fine)
    reference = zero_noise("ks-height", fine)
    expected = exact_terminal("ks-height", dw, integral, fine, reference)
    actual = jax.jit(lambda dw: path_terminal("ks-height", fine, 4, dw))(dw)
    np.testing.assert_allclose(
        np.asarray(actual), np.asarray(expected), rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("equation", EQUATIONS)
def test_galilean_path_reference_at_tiny_step(equation):
    fine = 12
    dw, integral = brownian_pairs(jax.random.key(4502), fine)
    expected = exact_terminal(equation, dw, integral, fine, zero_noise(equation, 13))
    actual = jax.jit(lambda dw: path_terminal(equation, fine, 4, dw))(dw)
    # Bound this path's phase error by its exact missing shift times ||v_x||.
    phase_bound = sqrt(3) * predicted(equation) * abs(float(integral.sum()))
    discrepancy = sqrt(float(l2_squared(actual - expected)))
    assert discrepancy <= phase_bound + 1e-9


@pytest.mark.parametrize("conservative", [False, True])
@pytest.mark.parametrize("single_channel", [False, True])
@pytest.mark.parametrize("fraction", [0.5, 2 / 3])
def test_masked_convection_translates_uniform_background(
    conservative, single_channel, fraction
):
    derivative = ex.spectral.build_derivative_operator(1, L, N)
    convection = ex.nonlin_fun.ConvectionNonlinearFun(
        1,
        N,
        derivative_operator=derivative,
        dealiasing_fraction=fraction,
        scale=B,
        single_channel=single_channel,
        conservative=conservative,
    )
    state = initial()
    uniform = 0.37
    result = convection(state.at[0, 0].add(N * uniform))
    expected = convection(state) - B * uniform * derivative * state
    np.testing.assert_allclose(
        np.asarray(result), np.asarray(expected), rtol=0, atol=1e-12
    )


def verdict(p, interval, band):
    if not band[0] <= p <= band[1]:
        return "FAIL"
    if not band[0] <= interval[0] <= interval[1] <= band[1]:
        return "INCONCLUSIVE"
    return "PASS"


@pytest.mark.slow
@pytest.mark.parametrize("index", range(len(EQUATIONS)), ids=EQUATIONS)
def test_galilean_coupled_and_independent_orders(index):
    """Measure the missing Brownian phase on the Fourier Galerkin trajectory.

    The raw DC kick is N*s*dW and s=sigma/sqrt(L) at unit spectral weight.
    In L², Parseval for the unnormalised DFT gives L/N² times the weighted
    squared coefficients. The exact translation adds the within-step
    integrated Brownian motion. Its missed shift has variance
    (b*s)²*(T/h)*h³/3, hence leading RMS h*|b*s|*sqrt(T/3)*||v_x(T)||.
    """
    equation = EQUATIONS[index]
    paths = PATHS[index]
    orders = (1, 2, 3, 4)
    reference = zero_noise(equation, 13)
    ref_error = sqrt(float(l2_squared(zero_noise(equation, 12) - reference)))
    constant = predicted(equation)
    print(
        f"{equation} M={paths}; predicted slope constant {constant:.8g}; "
        f"reference refinement {ref_error:.8g}"
    )
    deterministic = [
        sqrt(float(l2_squared(zero_noise(equation, level) - reference)))
        for level in LEVELS
    ]
    print(f"{equation} ETDRK4 sigma=0 RMS [{display(deterministic)}]")
    assert deterministic[0] <= 0.1 * constant * HS[0]
    key = jax.random.fold_in(jax.random.key(4520), index)
    squared = samples(equation, LEVELS, orders, key, paths)
    failed = []
    paired = {}
    predicted_rms = constant * HS
    for order, square in zip(orders, squared.transpose(1, 0, 2), strict=True):
        rms, rse = statistics(square)
        fits, adjacent, resampled_rms = paired_statistics(square)
        fitted = np.polyfit(np.log(HS), np.log(rms), 1)[0]
        ci = np.quantile(fits, [0.005, 0.995])
        local = np.diff(np.log(rms)) / np.diff(np.log(HS))
        local_ci = np.quantile(adjacent, [0.005, 0.995], axis=0).T
        ratio, ratio_ci = (
            rms / predicted_rms,
            np.quantile(resampled_rms / predicted_rms, [0.005, 0.995], axis=0).T,
        )
        status = (
            "DIAGNOSTIC" if order not in BANDS else verdict(fitted, ci, BANDS[order])
        )
        if order in BANDS:
            if status != "PASS" or np.max(rse) > 0.04:
                failed.append(
                    f"ETDRK{order} paired {status}, max RSE {np.max(rse):.6g}"
                )
            paired[order] = fitted, fits.std(ddof=1)
        if order == 4:
            for level, value, bounds in zip(
                LEVELS[2:], ratio[2:], ratio_ci[2:], strict=True
            ):
                ratio_status = verdict(value, bounds, (0.85, 1.15))
                if ratio_status != "PASS":
                    failed.append(f"ETDRK4 ratio j={level} {ratio_status}")
        print(
            f"{equation} ETDRK{order} {status} paired p={fitted:.8g} 99% CI "
            f"[{display(ci)}]; RMS [{display(rms)}]; RSE [{display(rse)}]; "
            f"local [{display(local)}] 99% CI [{display(local_ci)}]; "
            f"ratio [{display(ratio)}] 99% CI [{display(ratio_ci)}]"
        )
    if failed:
        pytest.fail("; ".join(failed))

    key = jax.random.fold_in(jax.random.key(4530), index)
    for position, order in enumerate(BANDS):
        independent = []

        def sample(level_key, level, position=position, collected=independent):
            error = samples(equation, (level,), tuple(BANDS), level_key, paths)[
                0, position
            ]
            collected.append(error)
            return error

        result, max_rse = independent_level_order(
            HS, LEVELS, key, sample, 1.0, BANDS[order]
        )
        paired_order, paired_se = paired[order]
        half = NormalDist().inv_cdf(0.995) * result.fitted_se
        z = abs(result.fitted - paired_order) / hypot(result.fitted_se, paired_se)
        rms, rse = statistics(np.stack(independent))
        print(
            f"{equation} ETDRK{order} {result.status} independent "
            f"p={result.fitted:.8g} "
            f"99% CI [{result.fitted - half:.8g},{result.fitted + half:.8g}]; "
            f"z={z:.8g}; maxRSE={max_rse:.8g}; "
            f"RMS [{display(rms)}]; RSE [{display(rse)}]"
        )
        if result.status != "PASS" or max_rse > 0.04 or z > 3:
            failed.append(
                f"ETDRK{order} independent {result.status}, "
                f"max RSE {max_rse:.6g}, z {z:.6g}"
            )
    if failed:
        pytest.fail("; ".join(failed))
