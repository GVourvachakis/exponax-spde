"""Independent Fourier–Galerkin work–precision pilot with directional forcing.

Use JAX_ENABLE_X64=1. On CPU, expose eight logical devices for independent
paths. Each checkpoint contains only a frame boundary or terminal statistics.
"""

import csv
import json
import subprocess
from argparse import ArgumentParser
from decimal import Decimal, localcontext
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np

from exponax_spde import StochasticNavierStokesVorticity
from exponax_spde.noise import Modes

N, L, NU, ALPHA, EPS = 64, 2 * np.pi, 0.001, 0.1, 1.0
FRAME, PATHS, BATCH = 0.5, 64, 8
SPIN, STABILITY, BUDGET, REPEATS = 100, 20, 200, 7
SPIN_M, EM_M, FINE_M = 8, 12, 13
SEEDS = {"spin": 4801, "strong": 4802, "stability": 4803, "budget": 4804}
DIRECTIONS = ((6, 0), (7, 0), (5, 5), (8, 8))
METHODS = {
    "ETDRK1": ("etdrk", 1),
    "ETDRK2": ("etdrk", 2),
    "Taylor2": ("etdrk_taylor", 2),
    "Taylor4": ("etdrk_taylor", 4),
}
REFERENCE = ("Taylor4", FINE_M)
BASELINE = ("EM", EM_M)
LEVELS = tuple(range(2, 10))
STAGES = ("spin", "strong", "stability", "timing", "budgets")
PREREG = "ce86b4062a50157f1d323a3569131d53b668ed08094a55d0bf4c09ff2ff1bd6b"
ARCHIVED_DRIVER = "68f08d7aa8d8ff0e52c39b23c8d4dee9164faa5d16eb0a9cd303545e07dda3fe"


def step_size(level):
    return FRAME / 2**level


def stepper(level, scheme="etdrk_taylor", order=4):
    return StochasticNavierStokesVorticity(
        2,
        L,
        N,
        step_size(level),
        diffusivity=NU,
        drag=-ALPHA,
        order=order,
        scheme=scheme,
        dealiasing_fraction=2 / 3,
        sigma=EPS,
        noise_spectrum=Modes(DIRECTIONS, [L**2 / 2] * len(DIRECTIONS), reflect=False),
    )


@lru_cache
def geometry():
    derivative = ex.spectral.build_derivative_operator(2, L, N)
    nonlinear = ex.nonlin_fun.VorticityConvection2d(
        2,
        N,
        derivative_operator=derivative,
        dealiasing_fraction=2 / 3,
    )
    radius2 = -jnp.sum(derivative**2, axis=0).real
    linear = -ALPHA - NU * radius2
    return nonlinear, radius2, linear


def expand(compact):
    x, y = jnp.asarray(DIRECTIONS).T
    hat = jnp.zeros((1, N, N // 2 + 1), dtype=compact.dtype)
    return hat.at[0, x, y].set(compact).at[0, -x[:2], 0].set(compact[:2].conj())


def ou_coefficients(level):
    # Orthogonal projection onto 1 and sqrt(3)(2s-1) on [0,1].
    rows = []
    with localcontext() as ctx:
        ctx.prec = 70
        for x, y in DIRECTIONS:
            h = Decimal(step_size(level))
            z = -(Decimal(str(ALPHA)) + Decimal(str(NU)) * (x * x + y * y)) * h
            a = (z.exp() - 1) / z
            b = Decimal(3).sqrt() * (2 * (z.exp() * (z - 1) + 1) / z**2 - a)
            residual = ((2 * z).exp() - 1) / (2 * z) - a * a - b * b
            rows.append((float(a), float(b), float(residual.sqrt())))
    return jnp.asarray(rows).T


def many_paths(function):
    if jax.local_device_count() == BATCH:
        return jax.pmap(function)
    return jax.jit(jax.vmap(function))


@lru_cache
def fine_draw(level):
    a, b, residual = ou_coefficients(level)
    h = step_size(level)
    scale = EPS * N**2 / 2 * np.sqrt(h)

    def one(key):
        normals = jax.random.normal(key, (2**level, len(DIRECTIONS), 3, 2), a.dtype)
        x, y, z = (normals[..., 0] + 1j * normals[..., 1]).transpose(2, 0, 1)
        return scale * jnp.stack(
            (x, h * (x + y / jnp.sqrt(3.0)) / 2, a * x + b * y + residual * z), axis=1
        )

    return many_paths(one)


def frame_keys(seed, offset, frame):
    root = jax.random.key(seed, impl="threefry2x32")
    return jax.vmap(lambda i: jax.random.fold_in(jax.random.fold_in(root, i), frame))(
        jnp.arange(offset, offset + BATCH)
    )


@lru_cache
def compact_coarsener(fine_level, level):
    ratio = 2 ** (fine_level - level)
    tau = step_size(fine_level) * jnp.arange(ratio - 1, -1, -1)[:, None]
    symbol = -ALPHA - NU * jnp.sum(jnp.asarray(DIRECTIONS) ** 2, axis=1)
    weights = jnp.exp(tau * symbol)

    def one(fine):
        grouped = fine.reshape(-1, ratio, 3, len(DIRECTIONS))
        w, integral, ou = grouped.transpose(2, 0, 1, 3)
        return jnp.stack(
            (w.sum(1), (integral + tau * w).sum(1), (ou * weights).sum(1)), axis=1
        )

    return many_paths(one)


def euler(omega, w, h):
    nonlinear, _, symbol = geometry()
    return omega + h * (symbol * omega + nonlinear(omega)) + w


@lru_cache
def frame_solver(method, level):
    if method == "EM":

        def advance(omega, kick):
            return euler(omega, expand(kick[0]), step_size(level)), None
    else:
        scheme, order = METHODS[method]
        solver = stepper(level, scheme, order)
        if scheme == "etdrk":

            def advance(omega, kick):
                return solver.step_with_increment(omega, expand(kick[2])), None
        else:
            template = jax.tree.structure(solver.sample_increment(jax.random.key(0)))

            def advance(omega, kick):
                triple = jax.tree.unflatten(
                    template, tuple(expand(leaf) for leaf in kick)
                )
                return solver.step_with_increment(omega, triple), None

    def frame(omega, kicks):
        return jax.lax.scan(advance, omega, kicks)[0]

    return many_paths(frame)


@lru_cache
def measures():
    nonlinear, radius2, _ = geometry()
    multiplicity = jnp.full((N // 2 + 1,), 2).at[0].set(1)
    if N % 2 == 0:
        multiplicity = multiplicity.at[-1].set(1)
    enstrophy_weight = multiplicity / (2 * N**4)
    keep = nonlinear.dealiasing_mask[0]
    shells = jnp.floor(jnp.sqrt(radius2) + 0.5).astype(jnp.int32)
    shell_count = int(jnp.max(jnp.where(keep, shells, 0))) + 1
    inverse = jnp.where(radius2 == 0, 0, 1 / jnp.where(radius2 == 0, 1, radius2))

    def one(omega):
        power = enstrophy_weight * abs(omega[0]) ** 2
        ezp = jnp.stack(((inverse * power).sum(), power.sum(), (radius2 * power).sum()))
        radial = jax.ops.segment_sum(
            jnp.where(keep, power, 0).ravel(), shells.ravel(), shell_count
        )
        field = ex.ifft(omega, num_spatial_dims=2, num_points=N)
        peak = jnp.max(jnp.abs(field))
        return ezp, radial, jnp.where(jnp.isfinite(omega).all(), peak, jnp.inf)

    def squared_error(omega, ref):
        return (2 * L**2 * enstrophy_weight * abs(omega[0] - ref[0]) ** 2).sum()

    return many_paths(one), many_paths(squared_error)


def check_formulae():
    """Check the public coarsener, direct OU moments, and an independent EM step."""
    nonlinear, radius2, _ = geometry()
    radius2 = np.asarray(radius2)
    kx = np.fft.fftfreq(N, 1 / N)[:, None]
    ky = np.fft.rfftfreq(N, 1 / N)[None, :]
    cutoff = int((2 / 3) * (N // 2) - 1)
    keep = (abs(kx) <= cutoff) & (abs(ky) <= cutoff)
    np.testing.assert_array_equal(np.asarray(nonlinear.dealiasing_mask[0]), keep)
    rng = np.random.default_rng(4800)
    state = np.fft.rfft2(rng.normal(size=(1, N, N))) * keep
    stream = -state / np.where(radius2, radius2, 1)
    velocity_x, velocity_y = (
        np.fft.irfft2(1j * ky * stream, s=(N, N), axes=(-2, -1)),
        np.fft.irfft2(-1j * kx * stream, s=(N, N), axes=(-2, -1)),
    )
    dx, dy = (np.fft.irfft2(1j * k * state, s=(N, N), axes=(-2, -1)) for k in (kx, ky))
    kick = expand(jnp.asarray(rng.normal(size=4) + 1j * rng.normal(size=4)))
    h = step_size(EM_M)
    oracle = (
        state
        + h
        * (
            (-NU * radius2 - ALPHA) * state
            - keep * np.fft.rfft2(velocity_x * dx + velocity_y * dy)
        )
        + np.asarray(kick)
    )
    observed = np.asarray(jax.jit(euler)(jnp.asarray(state), kick, h))
    assert np.max(abs(oracle - observed)) / np.max(abs(oracle)) <= 1e-13

    a, b, residual = np.asarray(ou_coefficients(FINE_M))
    z = step_size(FINE_M) * (-ALPHA - NU * np.sum(np.asarray(DIRECTIONS) ** 2, axis=1))
    np.testing.assert_allclose(a, np.expm1(z) / z, rtol=2e-15)
    np.testing.assert_allclose(
        a * a + b * b + residual * residual, np.expm1(2 * z) / (2 * z), rtol=2e-15
    )
    quadrature, weights = np.polynomial.legendre.leggauss(24)
    t = (quadrature[:, None] + 1) / 2
    exact_integral_ou = (weights[:, None] * t * np.exp(z * t)).sum(0) / 2
    np.testing.assert_allclose(
        a / 2 + b / (2 * np.sqrt(3)), exact_integral_ou, rtol=2e-15
    )
    model = stepper(FINE_M)
    tree = jax.tree.structure(model.sample_increment(jax.random.key(0)))
    compact = fine_draw(FINE_M)(frame_keys(4800, 0, 0))
    for level in (12, 9, 6):
        ratio = 2 ** (FINE_M - level)
        first = compact[0, :ratio]
        expanded = jax.vmap(jax.vmap(expand))(first)
        supplied = jax.tree.unflatten(tree, tuple(expanded.transpose(1, 0, 2, 3, 4)))
        expected = model.coarsen_increments(supplied)
        actual = jax.vmap(expand)(compact_coarsener(FINE_M, level)(compact)[0, 0])
        np.testing.assert_allclose(
            np.asarray(actual),
            np.stack(jax.tree.leaves(expected)),
            atol=1e-12,
            rtol=1e-13,
        )
    print(
        "EM NumPy replay, directional OU covariance, public coarsening and mask match.",
        flush=True,
    )


def checkpoint(path, **values):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **values)
    temporary.replace(path)


def spinup(root, *, run=True):
    path = root / "spin.npz"
    state = np.zeros((PATHS, 1, N, N // 2 + 1), dtype=np.complex128)
    series = np.zeros((SPIN + 1, 3))
    start = 0
    if path.exists():
        with np.load(path) as saved:
            start, state, series = int(saved["frame"]), saved["state"], saved["series"]
    if not run and start != SPIN:
        raise ValueError("The selected stage needs a completed spin checkpoint.")
    if start == SPIN:
        return state, series
    frame = frame_solver("Taylor4", SPIN_M)
    stats, _ = measures()
    for i in range(start, SPIN):
        summaries, maxima = [], []
        for offset in range(0, PATHS, BATCH):
            chunk = slice(offset, offset + BATCH)
            kicks = fine_draw(SPIN_M)(frame_keys(SEEDS["spin"], offset, i))
            next_state = frame(state[chunk], kicks)
            ezp, _, peak = jax.device_get(stats(next_state))
            state[chunk] = np.asarray(next_state)
            summaries.append(ezp[:, :2])
            maxima.append(peak.max())
        series[i + 1, :2] = np.concatenate(summaries).mean(0)
        series[i + 1, 2] = max(maxima)
        assert np.isfinite(series[i + 1]).all(), "Spin-up failed."
        checkpoint(path, frame=i + 1, state=state, series=series)
        if (i + 1) % 10 == 0:
            print(
                f"spin-up {i + 1}/{SPIN}; E, Z, max = {series[i + 1].tolist()}",
                flush=True,
            )
    return state, series


def one_frame(root, states, *, run=True):
    configs = [*((method, level) for method in METHODS for level in LEVELS), BASELINE]
    _, squared = measures()
    chunks = []
    for offset in range(0, PATHS, BATCH):
        path = root / f"strong-{offset}.npz"
        if not path.exists():
            if not run:
                raise ValueError(f"Timing requires the strong checkpoint {path.name}.")
            initial = states[offset : offset + BATCH]
            fine = fine_draw(FINE_M)(frame_keys(SEEDS["strong"], offset, 0))
            ref = frame_solver(*REFERENCE)(initial, fine)
            errors = []
            for method, level in configs:
                kicks = compact_coarsener(FINE_M, level)(fine)
                terminal = frame_solver(method, level)(initial, kicks)
                errors.append(np.asarray(squared(terminal, ref)))
            checkpoint(path, errors=np.asarray(errors))
            print(f"one-frame errors {offset + BATCH}/{PATHS}", flush=True)
        with np.load(path) as data:
            chunks.append(data["errors"])
    return dict(zip(configs, np.concatenate(chunks, axis=1), strict=True))


def stability(root, states, spin_peak, initial_peak, *, run=True):
    result = {}
    largest = {}
    stats, _ = measures()
    for method in (*METHODS, "EM"):
        for level in LEVELS if method != "EM" else (EM_M,):
            path = root / f"stability-{method}-{level}.npz"
            start, state, peak = 0, states.copy(), initial_peak
            if path.exists():
                with np.load(path) as old:
                    start, state, peak = (
                        int(old["frame"]),
                        old["state"],
                        float(old["peak"]),
                    )
            if (
                not run
                and start < STABILITY
                and np.isfinite(peak)
                and peak < 10 * spin_peak
            ):
                raise ValueError(f"The selected stage needs a completed {path.name}.")
            validate = (
                frame_solver(method, level) if run and start < STABILITY else None
            )
            for i in range(start, STABILITY):
                if not np.isfinite(peak) or peak >= 10 * spin_peak:
                    break
                for offset in range(0, PATHS, BATCH):
                    take = slice(offset, offset + BATCH)
                    fine = fine_draw(FINE_M)(frame_keys(SEEDS["stability"], offset, i))
                    kicks = compact_coarsener(FINE_M, level)(fine)
                    next_state = validate(state[take], kicks)
                    _, _, maximum = stats(next_state)
                    state[take] = np.asarray(next_state)
                    largest_step = float(jnp.max(maximum))
                    peak = (
                        max(peak, largest_step) if np.isfinite(largest_step) else np.inf
                    )
                start = i + 1
                checkpoint(path, frame=start, state=state, peak=peak)
            stable = np.isfinite(peak) and peak < 10 * spin_peak and start == STABILITY
            result[method, level] = start, peak, int(stable)
            print(
                f"stability {method}/{level}: frame {start}, "
                f"max={peak:.6g}, stable={stable}",
                flush=True,
            )
            if stable:
                largest[method] = level
                break
    return result, largest


def timings(root, states, errors, largest):
    path = root / "timings.npz"
    configs = [
        cfg
        for cfg, values in errors.items()
        if cfg[0] in largest and cfg[1] >= largest[cfg[0]] and np.isfinite(values).all()
    ]
    if not path.exists():
        fine = fine_draw(FINE_M)(frame_keys(SEEDS["strong"], 0, 0))
        kicks = {
            m: jax.block_until_ready(compact_coarsener(FINE_M, m)(fine))
            for m in sorted(set(m for _, m in configs))
        }
        initial = states[:BATCH].astype(jnp.result_type(1j))

        def run(index):
            return jax.block_until_ready(
                frame_solver(*configs[index])(initial, kicks[configs[index][1]])
            )

        for index in range(len(configs)):
            run(index)
        seconds = np.zeros((len(configs), REPEATS))
        for rep in range(REPEATS):
            for index in np.roll(np.arange(len(configs)), -rep):
                before = perf_counter()
                run(index)
                seconds[index, rep] = perf_counter() - before
            print(f"timing repetition {rep + 1}/{REPEATS}", flush=True)
        checkpoint(path, seconds=seconds)
    with np.load(path) as data:
        return dict(zip(configs, data["seconds"], strict=True))


def equal_rms_configs(errors):
    """Select the coarsest measured level with RMS no greater than EM."""

    def rms(values):
        return np.sqrt(values.mean()) if np.isfinite(values).all() else np.inf

    target = rms(errors[BASELINE])
    if not np.isfinite(target):
        return ()
    selected = []
    for name in METHODS:
        eligible = [
            level
            for (method, level), values in errors.items()
            if method == name and rms(values) <= target
        ]
        if eligible:
            selected.append((name, min(eligible)))
    return tuple(selected)


def budget_configs(largest, plan, matched=(), statistics_reference=FINE_M):
    if plan == "trimmed":
        if "Taylor4" not in largest:
            raise ValueError("The trimmed plan needs a passing Taylor4 screen.")
        original = {BASELINE, ("Taylor4", largest["Taylor4"])}
    else:
        original = set(largest.items()) | {(name, EM_M) for name in (*METHODS, "EM")}
    if statistics_reference is not None:
        original.add(("Taylor4", statistics_reference))
    return sorted(original) + sorted(set(matched) - original)


def budgets(
    root, states, largest, plan="full", matched=(), statistics_reference=FINE_M
):
    configs = budget_configs(largest, plan, matched, statistics_reference)

    paths = min(PATHS, 8)
    stats, _ = measures()
    results = {}
    for method, level in configs:
        path = root / f"budget-{method}-{level}.npz"
        start, state, series, spectra = 0, states[:paths].copy(), [], []
        if path.exists():
            with np.load(path) as old:
                start, state = int(old["frame"]), old["state"]
                series, spectra = list(old["series"]), list(old["spectra"])
        if start and not np.isfinite(series[-1]).all():
            results[method, level] = np.asarray(series), np.asarray(spectra)
            continue
        for i in range(start, BUDGET):
            values, shells = [], []
            for offset in range(0, paths, BATCH):
                take = slice(offset, offset + BATCH)
                fine = fine_draw(FINE_M)(frame_keys(SEEDS["budget"], offset, i))
                kicks = (
                    fine if level == FINE_M else compact_coarsener(FINE_M, level)(fine)
                )
                next_state = frame_solver(method, level)(state[take], kicks)
                value, shell, _ = jax.device_get(stats(next_state))
                state[take] = np.asarray(next_state)
                values.append(value)
                shells.append(shell)
            series.append(np.concatenate(values))
            spectra.append(np.concatenate(shells))
            checkpoint(
                path,
                frame=i + 1,
                state=np.asarray(state),
                series=series,
                spectra=spectra,
            )
            if (i + 1) % 20 == 0:
                print(f"budget {method}/{level}: {i + 1}/{BUDGET}", flush=True)
            if not np.isfinite(series[-1]).all():
                print(
                    f"budget {method}/{level}: first nonfinite frame {i + 1}",
                    flush=True,
                )
                break
        results[method, level] = np.asarray(series), np.asarray(spectra)
    return results


FIELDS = (
    "section",
    "method",
    "m",
    "h",
    "paths",
    "time",
    "shell",
    "metric",
    "value",
    "se",
    "rse",
    "q1",
    "q3",
    "reference_ratio",
    "reference_ratio_se",
)


def batch_means(values):
    return values.reshape(10, 20, *values.shape[1:]).mean(axis=1)


def batch_se(blocks):
    return blocks.std(axis=(0, 1), ddof=1) / np.sqrt(np.prod(blocks.shape[:2]))


def write_summary(
    path,
    spin,
    errors,
    stable,
    largest,
    seconds,
    stationary,
    matched=(),
    statistics_reference=FINE_M,
):
    rows = []

    def add(section, method, level, paths, metric, value, **details):
        rows.append(
            dict(
                section=section,
                method=method,
                m=level,
                h=step_size(level),
                paths=paths,
                metric=metric,
                value=value,
                **details,
            )
        )

    for i, values in enumerate(spin):
        for metric, value in zip(
            ("energy", "enstrophy", "max_vorticity"), values, strict=True
        ):
            add("spin-up", "Taylor4", SPIN_M, PATHS, metric, value, time=i * FRAME)
    for (name, level), values in errors.items():
        finite = np.isfinite(values)
        if finite.all():
            rms = np.sqrt(values.mean())
            se = values.std(ddof=1) / (2 * rms * np.sqrt(PATHS))
            add("strong", name, level, PATHS, "rms_L2", rms, se=se, rse=se / rms)
        else:
            add("strong", name, level, PATHS, "finite_paths", finite.sum())
    for (name, level), (frames, peak, passed) in stable.items():
        add("stability", name, level, PATHS, "max_vorticity", peak, time=frames * FRAME)
        add("stability", name, level, PATHS, "stable", passed, time=frames * FRAME)
    for name, level in largest.items():
        add("stability", name, level, PATHS, "largest_stable_h", step_size(level))
    for (name, level), elapsed in seconds.items():
        q1, median, q3 = np.quantile(elapsed, (0.25, 0.5, 0.75))
        add("timing", name, level, BATCH, "seconds_per_frame", median, q1=q1, q3=q3)
    if stationary and statistics_reference is not None:
        reference = stationary["Taylor4", statistics_reference][1]
        ref = reference.mean(axis=(0, 1))
        ref_blocks = batch_means(reference) if len(reference) == BUDGET else None
    input_e = EPS**2 / 2 * sum(1 / (x * x + y * y) for x, y in DIRECTIONS)
    input_z = EPS**2 * len(DIRECTIONS) / 2
    for (name, level), (series, spectrum) in stationary.items():
        paths = series.shape[1]
        add("budget", name, level, paths, "completed_time", len(series) * FRAME)
        if len(series) != BUDGET or not np.isfinite(series).all():
            continue
        e, z, p = series.transpose(2, 0, 1)
        for metric, values in (
            ("energy", e),
            ("enstrophy", z),
            ("palinstrophy", p),
            ("energy_residual", 2 * ALPHA * e + 2 * NU * z - input_e),
            ("enstrophy_residual", 2 * ALPHA * z + 2 * NU * p - input_z),
        ):
            block = batch_means(values)
            add(
                "budget",
                name,
                level,
                paths,
                metric,
                values.mean(),
                se=block.std(ddof=1) / np.sqrt(block.size),
            )
        blocks = batch_means(spectrum)
        uncertainty = batch_se(blocks)
        for j, value in enumerate(spectrum.mean(axis=(0, 1))):
            if statistics_reference is None:
                add(
                    "spectrum",
                    name,
                    level,
                    paths,
                    "enstrophy",
                    value,
                    shell=j,
                    se=uncertainty[j],
                )
            elif ref_blocks is not None and np.isfinite(ref[j]) and ref[j] > 0:
                ratio = value / ref[j]
                # The same forcing keys pair the corresponding blocks.
                ratio_se = (
                    batch_se(blocks[..., j] - ratio * ref_blocks[..., j]) / ref[j]
                )
                add(
                    "spectrum",
                    name,
                    level,
                    paths,
                    "enstrophy",
                    value,
                    shell=j,
                    se=uncertainty[j],
                    reference_ratio=ratio,
                    reference_ratio_se=ratio_se,
                )
    if stationary:
        em_series, em_spectrum = stationary[BASELINE]
        if len(em_series) == BUDGET and np.isfinite(em_series).all():
            em_mean = em_spectrum.mean(axis=(0, 1))
            em_blocks = batch_means(em_spectrum)
            comparisons = stationary if statistics_reference is None else matched
            for name, level in comparisons:
                series, spectrum = stationary[name, level]
                if len(series) < BUDGET or not np.isfinite(series).all():
                    continue
                mean = spectrum.mean(axis=(0, 1))
                blocks = batch_means(spectrum)
                for j in np.flatnonzero(em_mean[1:] > 0) + 1:
                    ratio = mean[j] / em_mean[j]
                    se = (
                        batch_se(blocks[..., j] - ratio * em_blocks[..., j])
                        / em_mean[j]
                    )
                    add(
                        "spectrum",
                        name,
                        level,
                        series.shape[1],
                        "ratio_to_em",
                        ratio,
                        shell=j,
                        se=se,
                    )
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def probe():
    configs = [
        *((method, level) for method in METHODS for level in LEVELS),
        BASELINE,
        REFERENCE,
        *((name, EM_M) for name in METHODS),
    ]
    shape = (BATCH, 1, N, N // 2 + 1)
    state = jnp.zeros(shape, dtype=jnp.result_type(1j))
    cost = {}
    for method, level in configs:
        kick = jnp.zeros((BATCH, 2**level, 3, len(DIRECTIONS)), dtype=state.dtype)
        frame = frame_solver(method, level)
        jax.block_until_ready(frame(state, kick))
        before = perf_counter()
        jax.block_until_ready(frame(state, kick))
        cost[method, level] = perf_counter() - before
    cases = configs[: len(METHODS) * len(LEVELS) + 1]
    per_frame = PATHS / BATCH
    all_times = sum(cost[case] for case in cases)
    screened = {name: max(cost[name, level] for level in LEVELS) for name in METHODS}
    full_budget = sum(screened.values()) + sum(cost[name, EM_M] for name in METHODS)
    budget_batch = BUDGET * min(PATHS, 8) / BATCH
    # Until strong errors exist, reserve at most one qualifying level per method.
    matched_budget = budget_batch * sum(screened.values())
    stages = {
        "spin": SPIN * per_frame * cost["Taylor4", SPIN_M],
        "strong": per_frame * (all_times + cost[REFERENCE]),
        "stability": STABILITY * per_frame * all_times,
        "timing": (REPEATS + 1) * all_times,
        "budgets": budget_batch * (full_budget + cost[BASELINE] + cost[REFERENCE])
        + matched_budget,
    }
    trimmed = (
        budget_batch * (screened["Taylor4"] + cost[BASELINE] + cost[REFERENCE])
        + matched_budget
    )
    print(
        json.dumps(
            {
                "N": N,
                "paths": PATHS,
                "batch": BATCH,
                "frame_seconds": {
                    f"{name}/{level}": seconds
                    for (name, level), seconds in cost.items()
                },
                "projected_seconds": stages,
                "projected_total_seconds": sum(stages.values()),
                "equal_rms_budget_upper_seconds": matched_budget,
                "projected_trimmed_seconds": sum(stages.values())
                - stages["budgets"]
                + trimmed,
                "scope": "Replay projection excluding compilation, draws and I/O.",
            },
            indent=2,
        ),
        flush=True,
    )


def main():
    global N, PATHS, BATCH
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument(
        "--summary", type=Path, default=Path("validation/stocbench_pilot.csv")
    )
    parser.add_argument("--n", type=int, default=N)
    parser.add_argument("--paths", type=int, default=PATHS)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    parser.add_argument("--budget-plan", choices=("full", "trimmed"), default="full")
    parser.add_argument(
        "--statistics-reference-level",
        default=FINE_M,
        type=lambda value: None if value == "none" else int(value),
        help="Taylor4 level for budget spectra, or none for EM-only comparisons.",
    )
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    N, PATHS, BATCH = args.n, args.paths, args.batch
    statistics_reference = args.statistics_reference_level
    if statistics_reference is not None and not 0 <= statistics_reference <= FINE_M:
        parser.error(f"Statistics reference level must be in [0,{FINE_M}] or none.")
    if N < 28 or not 1 <= BATCH <= PATHS or PATHS % BATCH:
        parser.error("Require n >= 28 and batch to divide the positive path count.")
    selected = tuple(stage for stage in STAGES if stage in args.stages)
    if (args.probe or "budgets" in selected) and min(PATHS, 8) % BATCH:
        parser.error("For budgets and probe, batch must divide min(paths, 8).")
    if not jax.config.x64_enabled and selected != ("timing",):
        parser.error("Use JAX_ENABLE_X64=1 outside the timing-only pass.")
    if args.probe:
        probe()
        return
    root = args.checkpoint_dir
    root.mkdir(exist_ok=True, parents=True)
    metadata = {
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "preregistration_sha256": PREREG,
        "library_tree": subprocess.check_output(
            ["git", "rev-parse", "HEAD:exponax_spde"], text=True
        ).strip(),
        "jax": version("jax"),
        "jaxlib": version("jaxlib"),
        "exponax": version("exponax"),
        "devices": [str(device) for device in jax.local_devices()],
        "dtype": "float64" if jax.config.x64_enabled else "float32",
        "N": N,
        "paths": PATHS,
        "batch": BATCH,
        "stages": list(selected),
    }
    manifest = root / "metadata.json"
    if manifest.exists():
        before = json.loads(manifest.read_text())
        before.pop("stages", None)
        comparable = {key: value for key, value in metadata.items() if key != "stages"}
        if (N, PATHS, BATCH) == (64, 64, 8) and before.get(
            "script_sha256"
        ) == ARCHIVED_DRIVER:
            before.update(
                script_sha256=metadata["script_sha256"], paths=PATHS, batch=BATCH
            )
        v2_driver = "f543f5885bc27d8c54daee441ed77721a9c39ee62f16594afa7f63b177ff834f"
        if before.get("script_sha256") == v2_driver:
            if (N, PATHS, BATCH) == (64, 64, 8):
                before["script_sha256"] = comparable["script_sha256"]
            elif (
                (N, PATHS, BATCH) == (256, 64, 8)
                and selected == ("budgets",)
                and (
                    statistics_reference is None
                    or (
                        args.budget_plan == "trimmed" and statistics_reference in (8, 9)
                    )
                )
                and before.get("devices") == ["cuda:0"]
                and before.get("library_tree")
                == "2b0c4f6a5a07eb82cabbdad901dac151d6221d57"
                and comparable["devices"] == [f"cpu:{i}" for i in range(8)]
            ):
                changed = subprocess.check_output(
                    [
                        "git",
                        "diff",
                        "--name-only",
                        "36eecf9",
                        "HEAD",
                        "--",
                        "exponax_spde",
                    ],
                    text=True,
                ).splitlines()
                allowed = {
                    "exponax_spde/__init__.py",
                    "exponax_spde/_warnings.py",
                    "exponax_spde/stepper/_allen_cahn.py",
                    "exponax_spde/stepper/_multiplicative_ewp.py",
                }
                if set(changed) <= allowed:
                    before.update(
                        script_sha256=comparable["script_sha256"],
                        devices=comparable["devices"],
                        library_tree=comparable["library_tree"],
                    )
        if before != comparable:
            raise ValueError(f"Checkpoint configuration changed: {manifest}")
    elif jax.config.x64_enabled:
        check_formulae()
    manifest.write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)
    states, spin = spinup(root, run="spin" in selected)
    errors = (
        one_frame(root, states, run="strong" in selected)
        if {"strong", "timing", "budgets"}.intersection(selected)
        else {}
    )
    stable, largest = (
        stability(
            root, states, spin[:, 2].max(), spin[-1, 2], run="stability" in selected
        )
        if {"stability", "timing", "budgets"}.intersection(selected)
        else ({}, {})
    )
    seconds = timings(root, states, errors, largest) if "timing" in selected else {}
    matched = equal_rms_configs(errors) if errors else ()
    if errors:
        print(f"Equal-RMS budget points: {matched}", flush=True)
    stationary = (
        budgets(root, states, largest, args.budget_plan, matched, statistics_reference)
        if "budgets" in selected
        else {}
    )
    write_summary(
        args.summary,
        spin if "spin" in selected else (),
        errors if "strong" in selected else {},
        stable if "stability" in selected else {},
        largest if "stability" in selected else {},
        seconds,
        stationary,
        matched,
        statistics_reference,
    )


if __name__ == "__main__":
    main()
