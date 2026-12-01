"""Finite-grid stochastic Taylor refinements on frozen coupled paths."""

from functools import lru_cache
from math import hypot
from statistics import NormalDist

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import test_galilean_reference as galilean
from test_independent_order import independent_level_order
from test_wagner_platen_order import (
    BATCH,
    HS,
    LEVELS,
    bootstrap_slopes,
    collect,
    display,
    statistics,
)

from exponax_spde import StochasticAllenCahn, StochasticBurgers

CASES = (
    ("A64", 64, 0.05, 4, ("taylor2", "taylor4", "etdrk2", "ewp_ou")),
    ("B64", 64, 2, 1.5, ("taylor2", "taylor4", "etdrk2", "ewp_ou")),
    ("burgers", galilean.N, 0.1, 0, ("taylor4", "etdrk4")),
    ("ks-flux", galilean.N, 0.1, 0, ("taylor4", "etdrk4")),
)
# Frozen in the sizing record before production.
PATHS = (1344, 1024, 8000, 5824)
# Full-precision slopes and SEs from the shared test on production seed 4620.
PAIRED_ESTIMATES = {
    (0, "taylor2"): (1.4919790080921347, 0.0078094687880698802),
    (0, "taylor4"): (1.4930600062897927, 0.0077785337058380874),
    (0, "etdrk2"): (0.99726103462687055, 0.0059819012634845176),
    (1, "taylor2"): (1.5486773538993179, 0.0083975685054403816),
    (1, "taylor4"): (1.5373960210593529, 0.0091292250910782573),
    (1, "etdrk2"): (1.0007310778101428, 0.0070948262581697402),
    (2, "taylor4"): (2.0101272743034522, 0.003876538647012766),
    (3, "taylor4"): (2.0001358128809801, 0.0049929479653899895),
}


def band(index, method):
    if index < 2:
        if method.startswith("taylor"):
            return 1.3, 1.7
        if method == "etdrk2":
            return 0.85, 1.15
    elif method == "taylor4":
        return 1.8, 2.2
    return None


@lru_cache(maxsize=12)
def build_galilean(equation, levels, methods):
    start = galilean.initial()
    zero = jnp.zeros_like(start)
    reference = galilean.zero_noise(equation, 13)
    models = {
        (level, method): galilean.stepper(
            equation,
            level,
            4,
            scheme="etdrk_taylor" if method == "taylor4" else "etdrk",
        )
        for level in levels
        for method in methods
    }
    build = (
        type(models[levels[0], "taylor4"].sample_increment(jax.random.key(0)))
        if "taylor4" in methods
        else None
    )

    def one_path(key):
        dw, integral = galilean.brownian_pairs(key, galilean.FINE)
        exact = galilean.exact_terminal(
            equation, dw, integral, galilean.FINE, reference
        )

        def one_level(level):
            kick, time_integral = galilean.coarsen(dw, integral, galilean.FINE, level)
            amplitude = galilean.N * galilean.S
            leaves = jax.vmap(lambda value: zero.at[0, 0].set(amplitude * value))
            convolution, integral_hat = leaves(kick), leaves(time_integral)

            def terminal(method):
                advance = models[level, method].step_with_increment
                increment = (
                    build(convolution, integral_hat, convolution)
                    if method == "taylor4"
                    else convolution
                )
                return jax.lax.scan(
                    lambda state, draw: (advance(state, draw), None), start, increment
                )[0]

            return jnp.asarray(
                [galilean.l2_squared(terminal(method) - exact) for method in methods]
            )

        return jnp.asarray([one_level(level) for level in levels])

    return jax.jit(jax.vmap(one_path))


def sample_case(index, levels, key, paths, methods=None):
    name, n, nu, alpha, all_methods = CASES[index]
    methods = all_methods if methods is None else methods
    if index < 2:
        return collect(
            (name, n, nu, alpha, methods), levels, key, paths, measure_refinement=False
        )[0]
    simulate = build_galilean(name, levels, methods)
    return np.concatenate(
        [
            np.asarray(simulate(keys))
            for keys in jax.random.split(key, paths).reshape(-1, BATCH)
        ]
    ).transpose(1, 2, 0)


def curve(name, method, squares, band=None):
    rms, rse = statistics(squares)
    slope = np.polyfit(np.log(HS), np.log(rms), 1)[0]
    fit, adjacent = bootstrap_slopes(squares, seed=4622)
    ci = np.quantile(fit, [0.005, 0.995])
    local_ci = np.quantile(adjacent, [0.005, 0.995], axis=0).T
    local = np.diff(np.log(rms)) / np.diff(np.log(HS))
    status = "DIAGNOSTIC" if band is None else galilean.verdict(slope, ci, band)
    if status == "PASS" and max(rse) > 0.04:
        status = "INCONCLUSIVE"
    print(
        f"{name} {method} {status} paired p={slope:.17g} 99% CI [{display(ci)}]; "
        f"paired SE {fit.std(ddof=1):.17g}; RMS [{display(rms)}]; "
        f"RSE [{display(rse)}]; "
        f"local [{display(local)}] 99% intervals [{display(local_ci)}]"
    )
    return rms, status


def deterministic_errors(index, key):
    case = CASES[index]
    if index < 2:
        squares, _, _ = collect(case, LEVELS, key, BATCH, sigma=0)
        return np.sqrt(squares.mean(axis=-1)).T
    name = case[0]
    reference = galilean.zero_noise(name, 13)
    error = [
        np.sqrt(galilean.l2_squared(galilean.zero_noise(name, level) - reference))
        for level in LEVELS
    ]
    return (error, error)


@pytest.mark.slow
@pytest.mark.parametrize("index", range(len(CASES)), ids=[case[0] for case in CASES])
def test_taylor_paired_order(index):
    """Use one Brownian path for all levels, with exact joint coarsening."""
    name, _, _, _, methods = CASES[index]
    key = jax.random.fold_in(jax.random.key(4620), index)
    squares = sample_case(index, LEVELS, key, PATHS[index])
    print(f"{name} M={PATHS[index]}; h=2^-3,…,2^-7")
    if index >= 2:
        predicted = galilean.predicted(name) * HS
        print(f"{name} uncorrected Galilean prediction [{display(predicted)}]")
    else:
        predicted = statistics(squares[:, -1])[0]
    failures = []
    for method, errors in zip(methods, squares.transpose(1, 0, 2), strict=True):
        rms, status = curve(name, method, errors, band(index, method))
        print(
            f"{name} {method} relative to reference RMS curve "
            f"[{display(rms / predicted)}]"
        )
        if status in ("FAIL", "INCONCLUSIVE"):
            failures.append(f"{method} {status}")
    if failures:
        for method, errors in zip(
            methods, deterministic_errors(index, key), strict=True
        ):
            print(f"{name} {method} sigma=0 RMS [{display(errors)}]")
        pytest.fail("; ".join(failures))


@pytest.mark.slow
@pytest.mark.parametrize(
    ("index", "method"),
    PAIRED_ESTIMATES,
    ids=[f"{CASES[index][0]}-{method}" for index, method in PAIRED_ESTIMATES],
)
def test_taylor_independent_order(index, method):
    """Check independent Brownian paths across levels and couple within a level."""
    name = CASES[index][0]
    key = jax.random.fold_in(jax.random.key(4630), index)
    collected = []

    def sample(level_key, level):
        values = sample_case(index, (level,), level_key, PATHS[index], (method,))[0, 0]
        collected.append(values)
        return values

    expected = 1 if method == "etdrk2" else (1.5 if index < 2 else 2)
    result, max_rse = independent_level_order(
        HS, LEVELS, key, sample, expected, band(index, method)
    )
    paired, paired_se = PAIRED_ESTIMATES[index, method]
    half = NormalDist().inv_cdf(0.995) * result.fitted_se
    z = abs(result.fitted - paired) / hypot(result.fitted_se, paired_se)
    rms, rse = statistics(np.stack(collected))
    local = np.diff(np.log(rms)) / np.diff(np.log(HS))
    print(
        f"{name} {method} {result.status} independent p={result.fitted:.9g} "
        f"99% CI [{result.fitted - half:.9g},{result.fitted + half:.9g}]; "
        f"z={z:.9g}; maxRSE={max_rse:.9g}; RSE [{display(rse)}]; "
        f"RMS [{display(rms)}]; local [{display(local)}]"
    )
    if result.status != "PASS" or max_rse > 0.04 or z > 3:
        methods = CASES[index][-1]
        errors = deterministic_errors(index, key)[methods.index(method)]
        print(f"{name} {method} sigma=0 RMS [{display(errors)}]")
        pytest.fail(result.message)


RESOLUTIONS = [
    (f"{r}{n}", n, nu, alpha, ("ewp_ou", "taylor4"))
    for r, nu, alpha in (("A", 0.05, 4), ("B", 2, 1.5))
    for n in (64, 128, 256, 512)
]


@pytest.mark.slow
@pytest.mark.parametrize(
    "index", range(len(RESOLUTIONS)), ids=[c[0] for c in RESOLUTIONS]
)
def test_taylor_spatial_resolution_diagnostic(index):
    case = RESOLUTIONS[index]
    key = jax.random.fold_in(jax.random.key(4640), index)
    squares, _, _ = collect(case, LEVELS, key, 1024, measure_refinement=False)
    for method, values in zip(case[-1], squares.transpose(1, 0, 2), strict=True):
        curve(case[0], method, values)


def smooth_model(case, _method, level, sigma):
    name, n, nu, alpha, _ = case
    equation = StochasticAllenCahn if name == "allen-cahn" else StochasticBurgers
    options = (
        {"lambda_": 0.7, "use_taming": False}
        if name == "allen-cahn"
        else {"convection_scale": 1}
    )
    return equation(
        1,
        2 * np.pi,
        n,
        2.0**-level,
        diffusivity=nu,
        noise_alpha=alpha,
        sigma=sigma,
        order=4,
        scheme="etdrk_taylor",
        dealiasing_fraction=0.5,
        **options,
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("name", "nu", "sigma", "index"),
    [
        ("allen-cahn", 0.05, 0.25, 0),
        ("burgers", 0.1, 0.5, 1),
    ],
)
def test_taylor_smooth_noise_diagnostic(name, nu, sigma, index):
    key = jax.random.fold_in(jax.random.key(4650), index)
    case = (name, 64, nu, 4, ("taylor4",))
    squares, _, _ = collect(
        case,
        LEVELS,
        key,
        1024,
        sigma=sigma,
        factory=smooth_model,
        reference="taylor4",
        mixed_initial=True,
        measure_refinement=False,
    )
    curve(name, "taylor4", squares[:, 0])
