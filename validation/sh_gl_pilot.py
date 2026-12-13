"""Run only the registered #190b 64-path sizing pilot and discretisation controls."""

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from validation._sh_gl_coupling import (
    EPSILONS,
    H,
    complex_series,
    extract_modes,
    fixture,
    jax_normals,
)

PATHS = 64
BATCH = 8
STATISTIC_MODES = np.array([0, 1, -1])
CONTROLS = ("double-sh-grid", "half-time-step", "double-gl-grid")


def first_state(setup):
    x = 4 * np.pi * np.arange(setup.swift_points) / setup.swift_points / setup.epsilon
    slow_x = 4 * np.pi * np.arange(setup.amplitude_points) / setup.amplitude_points
    u0 = (
        2
        * setup.epsilon
        * ((0.4 + 0.2 * np.exp(0.5j * setup.epsilon * x)) * np.exp(1j * x)).real
    )
    a0 = 0.4 + 0.2 * np.exp(0.5j * slow_x)
    sh = np.fft.rfft(u0)[None, :]
    gl = np.fft.rfft(np.stack((a0.real, a0.imag)))
    return jnp.asarray(sh), jnp.asarray(gl)


def path_statistics(epsilon_index, control=None):
    """Reuse the same finest Gaussian inputs for every paired control."""
    epsilon = EPSILONS[epsilon_index]
    base = fixture(epsilon)
    refine = epsilon_index == len(EPSILONS) - 1
    half_step = control == "half-time-step"
    setup = replace(
        base,
        swift_points=base.swift_points * (2 if control == "double-sh-grid" else 1),
        amplitude_points=base.amplitude_points
        * (2 if control == "double-gl-grid" else 1),
        duration=H / (2 if half_step else 1),
    )
    sh, gl = setup.steppers()
    kick = setup.kicks(H / (2 if refine else 1))
    max_grid = (
        base.swift_points * (2 if refine else 1),
        base.amplitude_points * (2 if refine else 1),
    )
    key = jax.random.fold_in(jax.random.key(104190201), epsilon_index)
    shifted = setup.carrier + jnp.arange(
        -setup.amplitude_points // 2, setup.amplitude_points // 2
    )
    shifted %= setup.swift_points

    def error(state):
        swift = jnp.fft.irfft(state[0][0], n=setup.swift_points) / epsilon
        gl_modes = complex_series(state[1], setup.amplitude_points)
        on_grid = (
            jnp.zeros(setup.swift_points, dtype=gl_modes.dtype)
            .at[shifted]
            .set(gl_modes)
        )
        envelope = 2 * setup.swift_points * jnp.fft.ifft(on_grid).real
        square = (swift - envelope) ** 2
        return jnp.stack((jnp.max(square), jnp.mean(square)))

    def advance(state, kicks):
        return sh.step_with_increment(state[0], kicks[0]), gl.step_with_increment(
            state[1], kicks[1]
        )

    if refine and not half_step:
        fine_sh, fine_gl = replace(setup, duration=H / 2).steppers()
    initial = first_state(setup)
    error_initial = error(initial)

    def simulate(path):
        path_key = jax.random.fold_in(key, path)

        def step(carry, index):
            state, maximum = carry
            step_key = jax.random.fold_in(path_key, index)
            if refine:
                key_first, key_second = jax.random.split(step_key)
                first = kick(jax_normals(key_first, base.carrier, *max_grid))
                second = kick(jax_normals(key_second, base.carrier, *max_grid))
                if half_step:
                    midpoint = advance(state, first)
                    state = advance(midpoint, second)
                    maximum = jnp.maximum(maximum, error(midpoint))
                else:
                    sh_total = fine_sh.coarsen_increments(
                        jnp.stack((first[0], second[0]))
                    )
                    gl_total = fine_gl.coarsen_increments(
                        jnp.stack((first[1], second[1]))
                    )
                    state = advance(state, (sh_total, gl_total))
            else:
                state = advance(
                    state, kick(jax_normals(step_key, base.carrier, *max_grid))
                )
            return (state, jnp.maximum(maximum, error(state))), None

        (state, maxima), _ = jax.lax.scan(
            step, (initial, error_initial), jnp.arange(round(1 / H))
        )
        swift, amplitude = extract_modes(*state, setup, selection=STATISTIC_MODES)
        return maxima, abs(swift) ** 2, abs(amplitude) ** 2

    batch = jax.jit(jax.vmap(simulate))
    result = [
        batch(jnp.arange(begin, begin + BATCH)) for begin in range(0, PATHS, BATCH)
    ]
    return tuple(
        np.concatenate([np.asarray(item[j]) for item in result]) for j in range(3)
    )


def summarize(index, data, controls):
    maxima, swift, amplitude = data
    assert np.isfinite(maxima).all()
    assert np.isfinite(swift).all() and np.isfinite(amplitude).all()
    rms = np.sqrt(maxima.mean(axis=0))
    rng = np.random.default_rng(np.random.SeedSequence([104190202, index]))
    resample = rng.integers(0, PATHS, (2000, PATHS))
    sample = maxima[resample, 0]
    cv_upper = np.quantile(sample.std(axis=1, ddof=1) / sample.mean(axis=1), 0.95)
    rse = maxima[:, 0].std(ddof=1) / maxima[:, 0].mean() / (2 * math.sqrt(PATHS))
    need = max(64, 64 * math.ceil((cv_upper / 0.08) ** 2 / 64))
    paired = {}
    for name, controlled in controls.items():
        assert np.isfinite(controlled[0]).all()
        refined = controlled[0][:, 0]
        relative = np.sqrt(refined.mean()) / rms[0] - 1
        changes = np.sqrt(refined[resample].mean(axis=1) / sample.mean(axis=1)) - 1
        paired[name] = dict(
            s2=np.sqrt(refined.mean()),
            change=relative,
            descriptive_99_percent_interval=np.quantile(
                changes, [0.005, 0.995]
            ).tolist(),
        )
    return dict(
        epsilon=EPSILONS[index],
        paths=PATHS,
        s2=rms[0],
        r2=rms[1],
        pilot_s2_rse=rse,
        s2_cv_upper=cv_upper,
        provisional_paths=min(need, 4096),
        uncapped_paths=need,
        modal_swift=swift.mean(axis=0).tolist(),
        modal_amplitude=amplitude.mean(axis=0).tolist(),
        controls=paired,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not jax.config.x64_enabled:
        parser.error("Use JAX_ENABLE_X64=1 for the registered float64 pilot.")
    results = []
    for index in range(len(EPSILONS)):
        data = path_statistics(index)
        controls = {}
        if index == len(EPSILONS) - 1:
            controls = {name: path_statistics(index, name) for name in CONTROLS}
        result = summarize(index, data, controls)
        print(json.dumps(result), flush=True)
        results.append(result)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
