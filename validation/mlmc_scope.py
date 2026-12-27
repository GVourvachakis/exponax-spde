"""Problems outside the gates of #169, each with an exactly known answer."""

import argparse
import itertools
import json
import subprocess
import sys
import traceback
import types
import warnings
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.stats import binom, norm

import exponax_spde as spde
from exponax_spde import _mlmc as driver
from exponax_spde.noise import Matern, Modes
from validation.mlmc_gates import (
    M3_TARGETS,
    fixed_initial,
    linear_exact,
    linear_modes,
    linear_single,
    m4,
    make_fixture,
    prior_driver,
    squared_field,
    study_key,
)

LENGTH = 2 * np.pi
N = 32
H0 = 0.25
T = 1.0
ROOT_KEY = 298146227
PREVIOUS = "0dc80684f1c5814f21af8415477e1dc463175e9a"
REPETITIONS = 400
RATE_LIMIT = 0.25

# Uniform noise S dW on two nonlinear equations, seen at one grid point.
# A dealiasing fraction of 1/2 keeps modes 0 to 7 of 32 points in the product.
S = 0.5
UNIFORM = S * np.sqrt(LENGTH)
KEPT = np.arange(N // 4)
GRID = np.arange(N) * LENGTH / N
START = 0.5 * np.sin(GRID) + 0.125 * np.cos(2 * GRID)
# Multiplicative noise on a diffusing field.
NU, SIGMA, ALPHA = 0.1, 1.2, 2.0
# Exceedance of a level by a linear field.
PROBABILITY = 0.01
# Probabilities and targets at which 2,048 pilots see two events or none.
RARE = ((1e-3, 3e-4), (1e-4, 5e-5))

TARGETS = {
    "burgers": 0.004,
    "kdv": 0.004,
    "euler": 0.02,
    "milstein": 0.02,
    "event": 0.003,
    "curvature": 1.72,
}


def burgers(h, sigma=UNIFORM, order=1):
    return spde.StochasticBurgers(
        1,
        LENGTH,
        N,
        h,
        diffusivity=0.1,
        convection_scale=1.0,
        sigma=sigma,
        order=order,
        dealiasing_fraction=0.5,
        noise_spectrum=Modes([(0,)]),
        mean_noise=True,
    )


def kdv(h, sigma=UNIFORM, order=2):
    return spde.StochasticKortewegDeVries(
        1,
        LENGTH,
        N,
        h,
        convection_scale=1.0,
        dispersivity=0.1,
        diffusivity=0.02,
        sigma=sigma,
        order=order,
        dealiasing_fraction=0.5,
        noise_spectrum=Modes([(0,)]),
        mean_noise=True,
    )


def multiplicative(h, use_milstein):
    return spde.StochasticAllenCahn(
        1,
        LENGTH,
        N,
        h,
        lambda_=0,
        diffusivity=NU,
        sigma=SIGMA,
        noise_type="multiplicative",
        noise_spectrum=Matern(ALPHA),
        mean_noise=True,
        use_taming=False,
        use_milstein=use_milstein,
    )


def euler(h):
    return multiplicative(h, False)


def milstein(h):
    return multiplicative(h, True)


def linear(h, points, alpha):
    return spde.StochasticReactionDiffusion(
        1,
        LENGTH,
        points,
        h,
        reaction=lambda u: -u,
        diffusivity=1.0,
        first_order_coefficient=0.0,
        sigma=1.0,
        noise_alpha=alpha,
        mean_noise=True,
        order=1,
        dealiasing_fraction=None,
    )


def smooth_linear(h):
    return linear(h, N, 1.0)


def rough_linear(h):
    return linear(h, N, 0.0)


def squared_point(u):
    return u[0, 0] ** 2


def squared_curvature(u):
    n = u.shape[-1]
    k = jnp.arange(n // 2 + 1)
    return jnp.mean(jnp.fft.irfft(-(k**2) * jnp.fft.rfft(u), n=n) ** 2)


def event_level(probability=PROBABILITY):
    modes = linear_modes(N, 1, 1, False)
    return np.sqrt(linear_exact(modes, 1)) * norm.isf(probability)


def exceedance(u):
    return jnp.where(u[0, 0] > event_level(), 1.0, 0.0)


def roughness(n, nu, alpha, order):
    """Modes of the spatial mean of the squared derivative of the given order."""
    decay, power, weight, initial = linear_modes(n, nu, alpha, False)
    k = np.sqrt(-decay / nu)
    weight = weight * k ** (2 * order)
    if order % 2:
        weight[-1] = 0
    return decay, power, weight, initial


ZERO = fixed_initial(jnp.zeros((1, N)))
FIXTURES = {
    "burgers": (burgers, fixed_initial(jnp.asarray(START)[None]), squared_point),
    "kdv": (kdv, fixed_initial(jnp.asarray(START)[None]), squared_point),
    "euler": (euler, fixed_initial(jnp.ones((1, N))), squared_field),
    "milstein": (milstein, fixed_initial(jnp.ones((1, N))), squared_field),
    "event": (smooth_linear, ZERO, exceedance),
    "curvature": (rough_linear, ZERO, squared_curvature),
}


def noise_free(symbol):
    """Integrate the Galerkin equation without the package. Return modes 0 to 7."""
    k = KEPT
    start = np.fft.rfft(START)[: k.size] / N

    def full(half):
        spectrum = np.zeros(N // 2 + 1, dtype=complex)
        spectrum[: k.size] = half
        return np.fft.irfft(spectrum * N, n=N)

    def slope(t, y):
        turn = np.exp(t * symbol(k))
        half = turn * (y[: k.size] + 1j * y[k.size :])
        flux = np.fft.rfft(full(half) ** 2)[: k.size] / N
        change = -0.5j * k * flux / turn
        return np.concatenate((change.real, change.imag))

    initial = np.concatenate((start.real, start.imag))
    result = solve_ivp(slope, (0, T), initial, method="DOP853", rtol=1e-12, atol=1e-14)
    y = result.y[:, -1]
    return np.exp(T * symbol(k)) * (y[: k.size] + 1j * y[k.size :])


def shifted_square(half):
    """Mean of (v(-S I) + S W)^2 with var W = 1, var I = 1/3 and cov(W, I) = 1/2."""
    k = np.arange(-(half.size - 1), half.size)
    v = np.concatenate((half[:0:-1].conj(), half))
    square = v @ np.exp(-((k[:, None] + k) ** 2) * S**2 / 6) @ v
    cross = np.sum(v * (-1j * k * S / 2) * np.exp(-(k**2) * S**2 / 6))
    return float(np.real(square + 2 * S * cross) + S**2)


def shifted_quadrature(half):
    z, weight = np.polynomial.legendre.leggauss(600)
    z, weight = 9 * z, 9 * weight * norm.pdf(9 * z)
    w = z[:, None]
    shift = -S * (w / 2 + z / np.sqrt(12))
    k = np.arange(half.size)
    twice = np.where(k == 0, 1, 2) * half
    values = np.real(np.exp(1j * np.multiply.outer(shift, k)) @ twice)
    return float(weight @ (values + S * w) ** 2 @ weight)


def package_modes(factory):
    """The noise-free solution from the package's own fourth-order step."""
    steps = 2**11
    stepper = factory(T / steps, 0.0, 4)
    start = jnp.fft.rfft(jnp.asarray(START))[None]

    def advance(i, state):
        return stepper.step_fourier(state, key=jax.random.key(0))

    state = jax.lax.fori_loop(0, steps, advance, start)
    return np.asarray(state)[0, : KEPT.size] / N


def covariance_step(h, use_milstein):
    """Exact map of the translation-invariant covariance under one step."""
    k = np.fft.fftfreq(N, 1 / N)
    q = np.real(np.fft.ifft((1 + k**2) ** -ALPHA)) * N / LENGTH
    kick = SIGMA**2 * h * q
    growth = 1 + kick + (0.5 * kick**2 if use_milstein else 0)
    heat = np.exp(-2 * NU * k**2 * h)
    return lambda r: np.real(np.fft.ifft(heat * np.fft.fft(growth * r)))


def multiplicative_means(use_milstein, levels):
    means = []
    for level in levels:
        h = H0 / 2**level
        step, r = covariance_step(h, use_milstein), np.ones(N)
        for _ in range(round(T / h)):
            r = step(r)
        means.append(r[0])
    return np.asarray(means)


def multiplicative_exact():
    """Solve R'(t, r) = 2 nu R'' + sigma^2 q(r) R at r = 0 with R(0, r) = 1."""
    k = np.fft.fftfreq(N, 1 / N)
    q = np.real(np.fft.ifft((1 + k**2) ** -ALPHA)) * N / LENGTH
    symbol = -(k**2)[:, None] * np.fft.fft(np.eye(N), axis=0)
    laplacian = np.real(np.fft.ifft(symbol, axis=0))
    generator = 2 * NU * laplacian + SIGMA**2 * np.diag(q)
    return float((expm(T * generator) @ np.ones(N))[0])


def extrapolated(means):
    """Remove the powers h, h^2, ... from values at steps that halve."""
    table = np.asarray(means, dtype=np.longdouble)
    for order in range(1, table.size):
        table = (2**order * table[1:] - table[:-1]) / (2**order - 1)
    return float(table[-1])


def references():
    symbols = {
        "burgers": lambda k: -0.1 * k**2,
        "kdv": lambda k: -0.02 * k**2 + 0.1j * k**3,
    }
    exact, second = {}, {}
    for name, symbol in symbols.items():
        exact[name] = shifted_square(noise_free(symbol))
        second[name] = shifted_quadrature(package_modes(FIXTURES[name][0]))
    exact["euler"] = exact["milstein"] = multiplicative_exact()
    for name in ("euler", "milstein"):
        means = multiplicative_means(name == "milstein", range(3, 9))
        second[name] = extrapolated(means)
    exact["event"] = PROBABILITY
    modes = linear_modes(N, 1, 1, False)
    means = [linear_single(modes, 1, H0 / 2**level)[0] for level in range(4, 11)]
    second["event"] = float(norm.sf(event_level() / np.sqrt(extrapolated(means))))
    modes = roughness(N, 1, 0, 2)
    exact["curvature"] = linear_exact(modes, 1)
    means = [linear_single(modes, 1, H0 / 2**level)[0] for level in range(8, 16)]
    second["curvature"] = extrapolated(means)
    return exact, second


def s0():
    exact, second = references()
    gaps = {name: abs(second[name] / exact[name] - 1) for name in exact}
    return {"exact": exact, "second_method": second, "relative_gap": gaps}, all(
        gap <= 1e-9 for gap in gaps.values()
    )


def bias_check(order, alpha, n, h0, nu, level):
    """Exact bias over its estimate, fitted rate, and fastest decay per finest step."""
    modes = roughness(n, nu, alpha, order)
    steps = h0 / 2.0 ** np.arange(level - 3, level + 1)
    means = [linear_single(modes, 1, h)[0] for h in steps]
    last = np.diff(means)
    bias = abs(linear_exact(modes, 1) - means[-1])
    estimate, *_ = driver._weak_tail(last, np.zeros(3), 1)
    return float(bias / estimate), driver._rate(abs(last)), -steps[-1] * modes[0].min()


def s1():
    """Compare the exact bias with its estimate for derivatives of rising order."""
    noises, steps, diffusivities = (0, 0.5, 1), (0.25, 0.125), (0.1, 1)
    table, accepted, every = {}, [], []
    for order, alpha in itertools.product((0, 1, 2), noises):
        panel = itertools.product((32, 64, 128), steps, diffusivities, range(3, 10))
        rows = [bias_check(order, alpha, *case) for case in panel]
        kept = [ratio for ratio, rate, _ in rows if rate >= RATE_LIMIT]
        table[f"derivative {order}, alpha {alpha}"] = {
            "levels": len(rows),
            "refused": len(rows) - len(kept),
            "worst_ratio": max(ratio for ratio, *_ in rows),
            "worst_accepted": max(kept),
        }
        accepted += kept
        every += [ratio for ratio, *_ in rows]
    panel = itertools.product(
        range(5), noises, (32, 64, 128, 256), steps, diffusivities, range(3, 13)
    )
    resolved = [row for row in itertools.starmap(bias_check, panel) if row[2] <= 2]
    record = {
        "levels": len(every),
        "above_one": sum(ratio > 1 for ratio in every),
        "worst_ratio": max(every),
        "refused": len(every) - len(accepted),
        "accepted_above_one": sum(ratio > 1 for ratio in accepted),
        "worst_accepted": max(accepted),
        "resolved_levels": len(resolved),
        "resolved_refused": sum(rate < RATE_LIMIT for _, rate, _ in resolved),
        "resolved_worst_ratio": max(ratio for ratio, *_ in resolved),
        "table": table,
    }
    return record, (
        record["worst_accepted"] <= 1.1 and record["resolved_worst_ratio"] <= 1
    )


def previous_driver():
    """Load the driver as merged with #297."""
    path = f"{PREVIOUS}:exponax_spde/_mlmc.py"
    source = subprocess.check_output(["git", "show", path], text=True)
    module = types.ModuleType("exponax_spde._mlmc_previous")
    exec(compile(source, path, "exec"), module.__dict__)
    return module


def s2(runs=64):
    """Repeat the first runs of gate M3 of #169 with both drivers."""
    old, rows, passed = previous_driver(), {}, True
    may_grow = {"standard_error", "level_variances"}
    for i, target in enumerate(M3_TARGETS):
        calls, same, equal, growth = make_fixture(i), 0, 0, []
        for run in range(runs):
            key = study_key(3, i, run)
            kwargs = dict(t_final=T, h0=H0, target_rmse=target, key=key)
            new, before = driver.mlmc(*calls, **kwargs), old.mlmc(*calls, **kwargs)
            fields = [name for name in new._fields if name not in may_grow]
            same += all(getattr(new, name) == getattr(before, name) for name in fields)
            equal += tuple(new) == tuple(before)
            growth.append(new.standard_error / before.standard_error)
        rows["ABC"[i]] = {
            "same_estimate": same,
            "all_fields_equal": equal,
            "standard_error_ratio": [min(growth), max(growth)],
        }
        passed &= same == runs and all(1 <= ratio <= 1.05 for ratio in growth)
    return {"runs": runs, "fixtures": rows}, passed


def contract():
    """Repeat gate M4 of #169 without its check of the keys, which a test covers."""
    record, _ = m4(prior_driver())
    del record["separate_keys"]
    return record, contract_verdict(record)


def contract_verdict(record):
    """Apply every condition of M4 except the one on the keys."""
    required = {
        "finest_level": "finest_level must be",
        "allocation": "max_paths",
        "unresolved": "weak-tail budget unresolved",
    }
    rows = record["configurations"]
    return bool(
        record["replay"]
        and record["exact_step"]
        and len(record["parity"]) == 3
        and not any(row["unequal"] for row in record["parity"])
        and all(text in record["errors"][name] for name, text in required.items())
        and len(rows) == 35
        and all(row["finite"] and row["consistency"] <= 1 for row in rows)
    )


def binomial_floor(runs, probability=0.95, level=1e-3):
    """Smallest count whose lower tail exceeds the level at coverage 95%."""
    return int(binom.ppf(level, runs, probability))


def call(module, *args, **kwargs):
    """Return the result or exception, and whether `mlmc` warned."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result, error = module.mlmc(*args, **kwargs), None
        except Exception as exception:
            result, error = None, exception
    return result, error, any("MLMC" in str(entry.message) for entry in caught)


def documented_rejection(error, prefix):
    """Recognise only the documented ValueError for this condition."""
    return isinstance(error, ValueError) and str(error).startswith(prefix)


def sample(module, name, exact, runs, root_key, gate):
    """Return the statistics of repeated calls, also if few or none finish."""
    target = TARGETS[name]
    root = jax.random.fold_in(jax.random.key(root_key), gate)
    root = jax.random.fold_in(root, list(FIXTURES).index(name))
    options = dict(t_final=T, h0=H0, target_rmse=target)
    row = {"problem": name, "exact": exact, "target": target, "finished": 0}
    row |= {"refused": 0, "failures": [], "warned": 0, "covered": 0}
    errors, budget, work = [], [], []
    for run in range(runs):
        key = jax.random.fold_in(root, run)
        result, error, warned = call(module, *FIXTURES[name], key=key, **options)
        if result is None:
            if documented_rejection(error, "MLMC weak-tail budget unresolved"):
                row["refused"] += 1
            else:
                row["failures"].append(f"{type(error).__name__}: {error}")
            continue
        if not np.isfinite(result.standard_error):
            row["failures"].append("Non-finite standard error")
            continue
        low, high = result.interval()
        row["finished"] += 1
        row["warned"] += warned
        row["covered"] += int(low <= exact <= high)
        errors.append((result.estimate - exact) / target)
        budget.append(result.standard_error / (target / 2))
        cost = float(np.dot(result.counts, result.level_costs))
        work.append((result.finest_level, result.pilot_cost, cost))
    if row["finished"] < 2:
        return row
    squares, work = np.asarray(errors) ** 2, np.mean(work, axis=0)
    return row | {
        "error": float(squares.mean()),
        "error_se": float(squares.std(ddof=1) / np.sqrt(len(squares))),
        "mean_error": float(np.mean(errors)),
        "covered_needed": binomial_floor(row["finished"]),
        "largest_se_over_budget": max(budget),
        "finest_level": float(work[0]),
        "pilot_cost": float(work[1]),
        "estimate_cost": float(work[2]),
    }


def sample_verdict(row, runs):
    """Fail if fewer than two calls finish or any ends with an unexpected error."""
    return bool(
        row["finished"] >= 2
        and not row["failures"]
        and row["finished"] + row["refused"] == runs
        and row["refused"] <= 0.05 * runs
        and row["error"] + 3 * row["error_se"] <= 1
        and row["covered"] >= row["covered_needed"]
        and row["largest_se_over_budget"] <= 1.1
    )


def s3(names, runs, root_key):
    rows, passed = [], True
    exact, _ = references()
    for name in names:
        row = sample(driver, name, exact[name], runs, root_key, 3)
        row["passed"] = sample_verdict(row, runs)
        passed &= row["passed"]
        print(json.dumps(row), file=sys.stderr, flush=True)
        rows.append(row)
    return {"problems": rows}, passed


def rare_events(module, runs, root_key, gate):
    """Count calls that say nothing although the pilots see too few events."""
    root, rows = jax.random.fold_in(jax.random.key(root_key), gate), []
    for i, (probability, target) in enumerate(RARE):
        level = event_level(probability)

        def rare(u, level=level):
            return jnp.where(u[0, 0] > level, 1.0, 0.0)

        row = {"probability": probability, "target": target}
        row |= {"refused": 0, "over_limit": 0, "warned": 0, "silent": 0}
        row["failures"] = []
        options = dict(t_final=T, h0=H0, target_rmse=target, finest_level=3)
        for run in range(runs):
            key = jax.random.fold_in(jax.random.fold_in(root, i), run)
            result, error, warned = call(
                module, smooth_linear, ZERO, rare, key=key, **options
            )
            if result is not None:
                row["warned" if warned else "silent"] += 1
            elif documented_rejection(error, "MLMC weak-tail budget unresolved"):
                row["refused"] += 1
            elif documented_rejection(error, "MLMC allocation exceeds max_paths"):
                row["over_limit"] += 1
            else:
                row["failures"].append(f"{type(error).__name__}: {error}")
        rows.append(row)
    return rows


def s4(runs, root_key):
    rows = rare_events(driver, runs, root_key, 6)
    return {"events": rows}, rare_verdict(rows, runs)


def rare_verdict(rows, runs):
    """Fail unless every call ended with a documented error or with a warning."""
    ends = [row["refused"] + row["over_limit"] + row["warned"] for row in rows]
    return runs > 0 and len(rows) == len(RARE) and all(n == runs for n in ends)


def control(names, runs, root_key):
    """The driver of #297 on the same problems."""
    old, (exact, _) = previous_driver(), references()
    rows = [sample(old, name, exact[name], runs, root_key, 4) for name in names]
    return {"problems": rows, "events": rare_events(old, runs, root_key, 7)}, True


def chaos(root_key, paths=512):
    """Variance of the corrections over that of the payoff on a chaotic equation."""
    extent, points = 16 * np.pi, 64
    x = jnp.arange(points) * extent / points

    def factory(h):
        return spde.StochasticKuramotoSivashinskyConservative(
            1, extent, points, h, sigma=0.1, order=2
        )

    initial = fixed_initial((jnp.cos(x / 8) * (1 + jnp.sin(x / 8)))[None])
    table = {}
    for terminal in (5, 20, 60):
        ratios = []
        for level in range(1, 6):
            h = H0 / 2**level
            steps = round(terminal / h)
            kernel = driver._kernel(factory, initial, squared_field, h, steps, True)
            key = jax.random.fold_in(jax.random.key(root_key), 5)
            key = jax.random.fold_in(jax.random.fold_in(key, terminal), level)
            pilot = driver._pilot(kernel, key, paths, 128)
            ratios.append(pilot.correction[1] / pilot.fine[1])
        table[f"time {terminal}"] = ratios
    return {"variance_ratios": table}, True


PLAIN = {"s0": s0, "s1": s1, "s2": s2, "contract": contract}
SAMPLED = {"s3": s3, "control": control}


def decide(args):
    """Run one gate and return its record and whether it passed."""
    if args.gate in PLAIN:
        return PLAIN[args.gate]()
    if args.gate == "chaos":
        record, passed = chaos(args.root_key)
        return record | {"root_key": args.root_key}, passed
    if args.gate == "s4":
        record, passed = s4(args.runs, args.root_key)
    else:
        problems = args.problem or tuple(FIXTURES)
        record, passed = SAMPLED[args.gate](problems, args.runs, args.root_key)
    # Only a complete run with the registered count and key decides a gate.
    registered = (
        args.gate in ("s3", "s4")
        and (args.runs, args.root_key) == (REPETITIONS, ROOT_KEY)
        and not args.problem
    )
    settings = dict(runs=args.runs, root_key=args.root_key, registered=registered)
    return record | settings, passed


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gate", choices=(*PLAIN, *SAMPLED, "s4", "chaos"))
    parser.add_argument("--problem", choices=tuple(FIXTURES), action="append")
    parser.add_argument("--runs", type=int, default=REPETITIONS)
    parser.add_argument("--root-key", type=int, default=ROOT_KEY)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(arguments)
    if args.runs < 1:
        parser.error("--runs must be positive")
    if not jax.config.x64_enabled:
        raise RuntimeError("The registered values require JAX_ENABLE_X64=1.")
    start = perf_counter()
    try:
        record, passed = decide(args)
    except Exception as error:
        traceback.print_exc()
        record, passed = {"error": f"{type(error).__name__}: {error}"}, False
    record.update(verdict="PASS" if passed else "FAIL", seconds=perf_counter() - start)
    text = json.dumps(record, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
