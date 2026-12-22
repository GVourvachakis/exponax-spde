"""Frozen #132 reference, coupling and descriptive fixed-grid studies."""

import argparse
import json
import time
from math import factorial
from pathlib import Path

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

import exponax_spde as spde
from exponax_spde.noise import Modes

N = 33
LENGTH = 2 * np.pi
DISPERSIVITY = 0.25
CONVECTION = 1.5
MEAN_AMPLITUDE = 0.2
TIME = 0.25
LEVELS = (32, 64, 128, 256)
FINE = 512
BATCH = 128
BOOTSTRAPS = 2000
KEPT = 7
DAMPING = ((0.0, 0.0), (1 / 32, 1 / 512))
ACTIVE = (0, 2, 4)


def stock(h, *, convection=CONVECTION, damping=DAMPING[0], dispersivity=DISPERSIVITY):
    diffusivity, hyper_diffusivity = damping
    return ex.stepper.KortewegDeVries(
        1,
        LENGTH,
        N,
        h,
        convection_scale=convection,
        dispersivity=dispersivity,
        diffusivity=diffusivity,
        hyper_diffusivity=hyper_diffusivity,
        advect_over_diffuse=False,
        diffuse_over_diffuse=False,
        single_channel=True,
        conservative=True,
        order=4,
        dealiasing_fraction=0.5,
        num_circle_points=16,
        circle_radius=1.0,
    )


def model(
    h,
    *,
    convection=CONVECTION,
    damping=DAMPING[0],
    sigma=0.6,
    active=ACTIVE,
    mean_noise=True,
    dispersivity=DISPERSIVITY,
):
    diffusivity, hyper_diffusivity = damping
    return spde.StochasticKortewegDeVries(
        1,
        LENGTH,
        N,
        h,
        convection_scale=convection,
        dispersivity=dispersivity,
        diffusivity=diffusivity,
        hyper_diffusivity=hyper_diffusivity,
        order=4,
        dealiasing_fraction=0.5,
        num_circle_points=16,
        circle_radius=1.0,
        sigma=sigma,
        noise_alpha=1.0,
        noise_spectrum=Modes([(k,) for k in active]),
        mean_noise=mean_noise,
    )


def symbol(damping):
    k = np.arange(N // 2 + 1) * (2 * np.pi / LENGTH)
    nu, zeta = damping
    return -nu * k**2 - zeta * k**4 + 1j * DISPERSIVITY * k**3


def initial():
    x = jnp.arange(N) * (LENGTH / N)
    raw = jnp.fft.rfft((0.3 * jnp.sin(x) + 0.15 * jnp.cos(2 * x))[None])
    return raw.at[:, 0].set(0).at[:, KEPT + 1 :].set(0)


def l2_squared(raw):
    values = jnp.fft.irfft(raw, n=N)
    return (LENGTH / N) * jnp.sum(values**2, axis=(-2, -1))


def _corrected_terminal(denominator):
    stepper = model(1 / denominator, sigma=0)

    def advance(_, state):
        return stepper.step_with_increment(state, jnp.zeros_like(state))

    return jax.jit(lambda u: jax.lax.fori_loop(0, denominator // 4, advance, u))(
        initial()
    )


def _signed_initial():
    # Fourier series coefficients of U0 on the full retained signed band.
    coefficients = np.zeros(2 * KEPT + 1, dtype=complex)
    coefficients[KEPT - 1] = 0.15j
    coefficients[KEPT + 1] = -0.15j
    coefficients[[KEPT - 2, KEPT + 2]] = 0.075
    return coefficients


def _raw_positive(coefficients):
    raw = np.zeros((1, N // 2 + 1), dtype=complex)
    raw[0, : KEPT + 1] = N * coefficients[KEPT:]
    return raw


def _signed_flux(u, k):
    product = np.convolve(u, u)[KEPT : 3 * KEPT + 1]
    return -0.5j * CONVECTION * k * product


def independent_etdrk4_step(h):
    """Integrate each complex phi weight independently and apply signed convolution."""
    k = np.arange(-KEPT, KEPT + 1)
    z = h * 1j * DISPERSIVITY * k**3
    nodes, weights = np.polynomial.legendre.leggauss(32)
    fraction, weights = (1 + nodes) / 2, weights / 2

    def phi(argument, order):
        integrand = np.exp(argument[:, None] * (1 - fraction))
        return integrand @ (weights * fraction ** (order - 1) / factorial(order - 1))

    state = _signed_initial()
    half_linear, linear = np.exp(z / 2), np.exp(z)
    stage_weight = h * phi(z / 2, 1) / 2
    f0 = _signed_flux(state, k)
    left = half_linear * state + stage_weight * f0
    f1 = _signed_flux(left, k)
    f2 = _signed_flux(half_linear * state + stage_weight * f1, k)
    f3 = _signed_flux(half_linear * left + stage_weight * (2 * f2 - f0), k)
    a, b, c = (phi(z, order) for order in (1, 2, 3))
    return _raw_positive(
        linear * state
        + h
        * ((a - 3 * b + 4 * c) * f0 + 2 * (b - 2 * c) * (f1 + f2) + (4 * c - b) * f3)
    )


def _independent_terminal():
    k = np.arange(-KEPT, KEPT + 1)

    def rhs(_, u):
        return 1j * DISPERSIVITY * k**3 * u + _signed_flux(u, k)

    result = solve_ivp(
        rhs, (0, TIME), _signed_initial(), method="DOP853", rtol=3e-13, atol=1e-15
    )
    if not result.success:
        raise RuntimeError(result.message)
    return _raw_positive(result.y[:, -1])


def deterministic_reference():
    """Check both registered deterministic tolerances without drawing any keys."""
    coarse, fine = (_corrected_terminal(denominator) for denominator in (4096, 8192))
    differences = np.sqrt(
        np.asarray(
            [l2_squared(fine - coarse), l2_squared(fine - _independent_terminal())]
        )
    )
    if not np.all(differences <= 2e-10):
        raise AssertionError(
            f"K3 deterministic reference L2 errors: {differences.tolist()}, "
            "bound=2e-10."
        )
    return fine, differences


def brownian_pairs(key, denominator):
    h = 1 / denominator
    keys = jax.vmap(lambda i: jax.random.fold_in(key, i))(jnp.arange(denominator // 4))
    z1, z2 = jax.vmap(lambda sub: jax.random.normal(sub, (2,), dtype=jnp.float64))(
        keys
    ).T
    return np.sqrt(h) * z1, h**1.5 * (z1 / 2 + z2 / np.sqrt(12))


def _group_pairs(dw, integral, denominator):
    ratio = FINE // denominator
    fine = dw.reshape(-1, ratio)
    weights = jnp.arange(ratio - 1, -1, -1) / FINE
    return fine.sum(axis=1), (integral.reshape(-1, ratio) + fine * weights).sum(axis=1)


def mean_stepper(denominator, *, mean_noise=True):
    return model(
        1 / denominator,
        sigma=MEAN_AMPLITUDE * np.sqrt(LENGTH),
        active=(0,),
        mean_noise=mean_noise,
    )


def uniform_path(stepper, dw, *, record_mean=False):
    start = initial()
    zero = jnp.zeros_like(start)

    def advance(u, change):
        kick = zero.at[0, 0].set(N * MEAN_AMPLITUDE * change)
        result = stepper.step_with_increment(u, kick)
        return result, result[0, 0] if record_mean else None

    return jax.lax.scan(advance, start, dw)


def shifts(dw, integral, denominator):
    previous = jnp.concatenate((jnp.zeros(1, dtype=dw.dtype), jnp.cumsum(dw)[:-1]))
    scale = CONVECTION * MEAN_AMPLITUDE
    left = scale * previous.sum() / denominator
    return left, scale * integral.sum()


def translated(centered, shift, mean):
    k = jnp.arange(N // 2 + 1) * (2 * np.pi / LENGTH)
    return (centered * jnp.exp(-1j * k * shift)).at[0, 0].set(N * mean)


def derivative_norm(centered):
    k = jnp.arange(N // 2 + 1) * (2 * np.pi / LENGTH)
    return jnp.sqrt(l2_squared(1j * k * centered))


def _refinement_kernel(centered):
    methods = tuple(mean_stepper(n) for n in LEVELS)

    def path(key):
        dw, integral = brownian_pairs(key, FINE)
        left, missing = shifts(dw, integral, FINE)
        reference = translated(centered, left + missing, MEAN_AMPLITUDE * dw.sum())
        errors = []
        for n, stepper in zip(LEVELS, methods, strict=True):
            coarse, _ = _group_pairs(dw, integral, n)
            terminal, _ = uniform_path(stepper, coarse)
            errors.append(l2_squared(terminal - reference))
        return jnp.stack(errors)

    return jax.jit(jax.vmap(path))


def _trace_kernel():
    options = dict(active=(2, 4), mean_noise=False)
    finest = model(1 / FINE, **options)
    methods = tuple(model(1 / n, **options) for n in LEVELS)
    weights = jnp.exp(jnp.asarray(symbol(DAMPING[0])) / FINE)

    def path(key):
        start = initial()
        zero = jnp.zeros_like(start)

        def advance(states, step_index):
            fine_kick = finest.sample_increment(jax.random.fold_in(key, step_index))
            updated = []
            for n, method, (u, pending) in zip(LEVELS, methods, states, strict=True):
                kick = weights * pending + fine_kick
                updated.append(
                    jax.lax.cond(
                        (step_index + 1) % (FINE // n) == 0,
                        lambda state, stepper=method: (
                            stepper.step_with_increment(*state),
                            zero,
                        ),
                        lambda state: state,
                        (u, kick),
                    )
                )
            return tuple(updated), None

        terminals, _ = jax.lax.scan(
            advance, ((start, zero),) * len(methods), jnp.arange(FINE // 4)
        )
        return jnp.stack([l2_squared(u) for u, _ in terminals])

    return jax.jit(jax.vmap(path))


def _sample(kernel, root, size, deadline):
    base = jax.random.key(root)
    batches = []
    for start in range(0, size, BATCH):
        if time.process_time() >= deadline:
            break
        indices = jnp.arange(start, min(start + BATCH, size))
        keys = jax.vmap(lambda i: jax.random.fold_in(base, i))(indices)
        observations = np.asarray(kernel(keys))
        if not np.isfinite(observations).all():
            raise AssertionError(
                f"Non-finite diagnostic values at root {root}, batch {start}."
            )
        batches.append(observations)
    return np.concatenate(batches) if batches else np.empty((0, len(LEVELS)))


def _upper_cv(samples, bootstrap_seed):
    rng = np.random.default_rng(bootstrap_seed)
    coefficients = np.empty((BOOTSTRAPS, len(LEVELS)))
    for i in range(BOOTSTRAPS):
        draw = samples[rng.integers(len(samples), size=len(samples))]
        coefficients[i] = draw.std(axis=0, ddof=1) / draw.mean(axis=0)
    return np.quantile(coefficients, 0.95, axis=0, method="higher")


def _evaluate(samples, bootstrap_seed, *, rms):
    means = samples.mean(axis=0)
    errors = samples.std(axis=0, ddof=1) / np.sqrt(len(samples))
    steps = 1 / np.asarray(LEVELS, dtype=float)
    log_h = np.log(steps[1:])
    centred = log_h - log_h.mean()
    slope_weights = centred / (centred @ centred)
    rng = np.random.default_rng(bootstrap_seed)
    draws = np.empty((BOOTSTRAPS, len(LEVELS) - 1))
    for i in range(BOOTSTRAPS):
        paired = samples[rng.integers(len(samples), size=len(samples))].mean(axis=0)
        draws[i] = np.log(paired[1:]) / 2 if rms else np.diff(paired)
    if rms:
        estimates = np.sqrt(means)
        return {
            "estimates": estimates.tolist(),
            "se": (errors / (2 * estimates)).tolist(),
            "rse": (errors / (2 * means)).tolist(),
            "slope": float(np.log(estimates[1:]) @ slope_weights),
            "slope_interval_99": np.quantile(
                draws @ slope_weights, [0.005, 0.995]
            ).tolist(),
        }
    target = float(l2_squared(initial())) + TIME * 4 * 0.36
    return {
        "target": target,
        "estimates": means.tolist(),
        "se": errors.tolist(),
        "rse": (errors / means).tolist(),
        "residuals": (means - target).tolist(),
        "differences": np.diff(means).tolist(),
        "difference_intervals_99": np.quantile(
            draws, [0.005, 0.995], axis=0
        ).T.tolist(),
    }


def main(output):
    if not jax.config.jax_enable_x64:
        raise RuntimeError("The registered studies require float64.")
    output.mkdir(parents=True, exist_ok=True)
    cpu_start = time.process_time()
    deadline = cpu_start + 4 * 3600
    centered, reference_differences = deterministic_reference()
    summary = {"reference_differences": reference_differences.tolist()}
    for label, factory, pilot, evaluation in (
        ("D1", lambda: _refinement_kernel(centered), 132121201, 132121203),
        ("D2", _trace_kernel, 132121211, 132121213),
    ):
        kernel = factory()
        pilot_data = _sample(kernel, pilot, 1024, deadline)
        np.save(output / f"{label}-pilot.npy", pilot_data, allow_pickle=False)
        record = {"pilot_paths": len(pilot_data)}
        summary[label] = record
        if len(pilot_data) == 1024:
            cv = _upper_cv(pilot_data, pilot + 1)
            rms = label == "D1"
            target = np.ceil((cv * (0.5 if rms else 1.0) / 0.025) ** 2).astype(int)
            count = min(8192, BATCH * max(1, (int(target.max()) + BATCH - 1) // BATCH))
            record.update(
                pilot_means=pilot_data.mean(axis=0).tolist(),
                pilot_cv95=cv.tolist(),
                planned_paths=target.tolist(),
                requested=count,
            )
            data = _sample(kernel, evaluation, count, deadline)
            np.save(output / f"{label}-evaluation.npy", data, allow_pickle=False)
            record["evaluation_paths"] = len(data)
            if len(data) > 1:
                record.update(_evaluate(data, evaluation + 1, rms=rms))
                record["unresolved"] = bool(
                    len(data) < count
                    or target.max() > 8192
                    or max(record["rse"]) > 0.04
                )
                if rms:
                    record["predicted_rms_per_step"] = float(
                        abs(CONVECTION)
                        * MEAN_AMPLITUDE
                        * np.sqrt(TIME / 3)
                        * derivative_norm(centered)
                    )
            else:
                record["unresolved"] = True
        else:
            record["unresolved"] = True
        summary["cpu_seconds"] = time.process_time() - cpu_start
        (output / "kdv-diagnostics.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        print(f"{label}: {record}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
