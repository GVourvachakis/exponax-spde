"""Paired jet and quadratic-balance diagnostics from the #133 registration."""

import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import beta as beta_distribution

from exponax_spde import StochasticQuasiGeostrophic
from exponax_spde.noise import Modes

N = 33
LENGTH = 2 * np.pi
H = 1 / 64
RATES = np.array([0.02, 0.08, 0.32])
DRAG = 0.1
DIFFUSIVITY = 1e-4
BURN_STEPS = 20 * 64
WINDOW_STEPS = 20 * 64
STRIDE = 16
PILOT_PATHS = 1024
MAX_PATHS = 4096
BATCH = 32
RESAMPLES = 2000
CONTINUOUS = (0, 2, 3)


def _kernel():
    band = [
        (x, y)
        for x in range(-7, 8)
        for y in range(8)
        if 25 <= x * x + y * y <= 49 and (y > 0 or x > 0)
    ]
    inverse_modes = np.array([1 / (x * x + y * y) for x, y in band])
    # Each signed pair supplies two unit real coordinates.
    sigma_squared = RATES / inverse_modes.sum()
    enstrophy_rates = sigma_squared * len(band)
    amplitudes = jnp.asarray(np.sqrt(sigma_squared)[:, None, None, None])
    solver = StochasticQuasiGeostrophic(
        2,
        LENGTH,
        N,
        H,
        beta=8,
        deformation_parameter=0,
        linear_drag=DRAG,
        diffusivity=DIFFUSIVITY,
        dealiasing_fraction=0.5,
        sigma=1.0,
        noise_spectrum=Modes(band, reflect=False),
    )
    x = np.fft.fftfreq(N, 1 / N)[:, None]
    y = np.fft.rfftfreq(N, 1 / N)[None, :]
    square = x**2 + y**2
    inverse = jnp.asarray(
        np.divide(1, square, out=np.zeros_like(square), where=square != 0)
    )
    multiplicity = jnp.asarray(np.where(y == 0, 1, 2))
    decays = 2 * (DRAG + DIFFUSIVITY * jnp.asarray(square))
    normalisation = 0.5 * LENGTH**2 / N**4
    injection = jnp.asarray(np.stack((RATES, enstrophy_rates), axis=1))
    initial = jnp.zeros((3, 1, N, N // 2 + 1), dtype=jnp.complex128)
    propagate = jax.vmap(solver.step_with_increment)

    def measures(q):
        z = normalisation * multiplicity * jnp.abs(q[:, 0]) ** 2
        e = inverse * z
        total = jnp.stack((e.sum((1, 2)), z.sum((1, 2))), axis=1)
        loss = jnp.stack(((e * decays).sum((1, 2)), (z * decays).sum((1, 2))), axis=1)
        zonal = e[:, 0, :]
        return total, loss, zonal

    def path(key):
        def step(n, q):
            kick = solver.sample_increment(jax.random.fold_in(key, n))
            return propagate(q, amplitudes * kick)

        q = jax.lax.fori_loop(0, BURN_STEPS, step, initial)
        start, first_loss, zonal = measures(q)
        fraction = zonal.sum(1) / start[:, 0]

        def advance(i, carry):
            state, prior_loss, integrated, ratio, spectra, _ = carry
            state = step(BURN_STEPS + i, state)
            total, loss, zonal = measures(state)
            integrated = integrated + (0.5 * H) * (prior_loss + loss)
            save = (i + 1) % STRIDE == 0
            ratio = ratio + jnp.where(save, zonal.sum(1) / total[:, 0], 0)
            spectra = spectra + jnp.where(save, zonal, 0)
            return state, loss, integrated, ratio, spectra, total

        _, _, integrated, fraction, spectra, final = jax.lax.fori_loop(
            0,
            WINDOW_STEPS,
            advance,
            (q, first_loss, jnp.zeros_like(first_loss), fraction, zonal, start),
        )
        residual = (final - start + integrated) / (H * WINDOW_STEPS) - injection
        dominant_index = 1 + jnp.argmax(spectra[:, 1:], axis=1)
        return jnp.column_stack(
            (fraction / (1 + WINDOW_STEPS // STRIDE), dominant_index, residual)
        )

    return jax.jit(jax.vmap(path)), sigma_squared, enstrophy_rates


def _collect(kernel, root, size, deadline, checkpoint):
    key = jax.random.key(root)
    batches = []
    for start in range(0, size, BATCH):
        if time.process_time() >= deadline:
            break
        indices = jnp.arange(start, start + BATCH)
        keys = jax.vmap(lambda i: jax.random.fold_in(key, i))(indices)
        result = np.asarray(kernel(keys))
        if not np.isfinite(result).all():
            raise AssertionError(f"Nonfinite diagnostic path in batch {start}.")
        batches.append(result)
        np.save(checkpoint, np.concatenate(batches), allow_pickle=False)
        print(
            f"root={root}, paths={start + BATCH}, cpu={time.process_time():.2f}",
            flush=True,
        )
    return np.concatenate(batches) if batches else np.empty((0, 3, 4))


def _plan(pilot):
    rng = np.random.default_rng(133122202)
    ratios = pilot[:, :, 0]
    cvs = []
    for _ in range(RESAMPLES):
        resample = ratios[rng.integers(len(ratios), size=len(ratios))]
        cvs.append(resample.std(axis=0, ddof=1) / resample.mean(axis=0))
    upper = np.quantile(cvs, 0.95, axis=0)
    probabilities = (ratios >= 0.5).mean(axis=0)
    constant = np.any((probabilities == 0) | (probabilities == 1))
    flag_cvs = [np.sqrt((1 - p) / p) if p > 0 else None for p in probabilities]
    needed = [
        int(np.ceil((cv / 0.025) ** 2))
        for cv in (*upper, *[cv for cv in flag_cvs if cv is not None])
    ]
    size = int(min(MAX_PATHS, BATCH * max(1, int(np.ceil(max(needed) / BATCH)))))
    if constant:
        size = MAX_PATHS
    return dict(
        upper_cv_95=upper.tolist(),
        flag_probabilities=probabilities.tolist(),
        flag_cvs=flag_cvs,
        unconstrained_required=max(needed),
        constant_pilot_flag=bool(constant),
        planned_paths=size,
    )


def _describe(values):
    rng = np.random.default_rng(133122204)
    n = len(values)
    observed = values[:, :, CONTINUOUS]
    means = observed.mean(axis=0)
    se = observed.std(axis=0, ddof=1) / np.sqrt(n)
    draws = np.array(
        [observed[rng.integers(n, size=n)].mean(axis=0) for _ in range(RESAMPLES)]
    )
    counts = (values[:, :, 0] >= 0.5).sum(axis=0)
    probabilities = counts / n
    lower = [
        float(beta_distribution.ppf(0.005, k, n - k + 1)) if k else 0 for k in counts
    ]
    upper = [
        float(beta_distribution.ppf(0.995, k + 1, n - k)) if k < n else 1
        for k in counts
    ]
    differences = [
        dict(
            rates=[float(RATES[i]), float(RATES[j])],
            differences=(means[j] - means[i]).tolist(),
            intervals=np.quantile(
                draws[:, j] - draws[:, i], [0.005, 0.995], axis=0
            ).T.tolist(),
        )
        for i, j in combinations(range(len(RATES)), 2)
    ]
    return dict(
        observable_order=["zonal fraction", "energy residual", "enstrophy residual"],
        means=means.tolist(),
        se=se.tolist(),
        intervals=np.quantile(draws, [0.005, 0.995], axis=0)
        .transpose(1, 2, 0)
        .tolist(),
        zonal_rse=(se[:, 0] / means[:, 0]).tolist(),
        flag_counts=counts.tolist(),
        flag_probabilities=probabilities.tolist(),
        flag_intervals=list(map(list, zip(lower, upper, strict=True))),
        flag_rse=[
            float(np.sqrt(p * (1 - p) / n) / p) if p else None for p in probabilities
        ],
        jet_index_histograms=[
            np.bincount(index.astype(int), minlength=N // 2 + 1).tolist()
            for index in values[:, :, 1].T
        ],
        paired_differences=differences,
    )


def main(output):
    """Run the registered pilot and evaluation with a four-CPU-hour ceiling."""
    if not jax.config.jax_enable_x64:
        raise RuntimeError("The registered jet diagnostics require float64.")
    output.mkdir(parents=True, exist_ok=True)
    begin = time.process_time()
    deadline = begin + 4 * 3600
    kernel, sigma_squared, enstrophy_rates = _kernel()
    pilot = _collect(kernel, 133122201, PILOT_PATHS, deadline, output / "jet-pilot.npy")
    record = dict(
        pilot_paths=len(pilot),
        rates=RATES.tolist(),
        forcing_variances=sigma_squared.tolist(),
        enstrophy_rates=enstrophy_rates.tolist(),
    )
    if len(pilot) == PILOT_PATHS:
        record.update(_plan(pilot))
        print(f"Pilot sizing: {record}", flush=True)
        values = _collect(
            kernel,
            133122203,
            record["planned_paths"],
            deadline,
            output / "jet-evaluation.npy",
        )
        record["evaluation_paths"] = len(values)
        if len(values) >= 2:
            record.update(_describe(values))
    record["cpu_seconds"] = time.process_time() - begin
    (output / "jets.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
