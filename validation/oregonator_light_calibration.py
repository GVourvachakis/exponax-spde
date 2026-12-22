"""Run only the deterministic constant-light calibration registered for #221."""

import json

import jax
import jax.numpy as jnp
import numpy as np

from exponax_spde import StochasticOregonator

N, LENGTH, DT, T = 1024, 48, 1 / 800, 10
PROBES = (384, 512)


def measure(mean):
    """Sample the two probes at every step and interpolate first crossings."""
    stepper = StochasticOregonator(
        1,
        LENGTH,
        N,
        DT,
        epsilon=0.05,
        f=2.5,
        q=0.002,
        phi=mean,
        diffusivity=(1, 0),
        sigma=(0, 0),
        order=2,
        dealiasing_fraction=0.5,
    )
    x = jnp.arange(N) * LENGTH / N
    distance = (x - 12 + LENGTH / 2) % LENGTH - LENGTH / 2
    equilibrium = stepper.equilibrium[0]
    initial = jnp.stack(
        (
            equilibrium + 0.9 * jnp.exp(-(distance**2) / (2 * 0.8**2)),
            jnp.full((N,), equilibrium),
        )
    )
    key = jax.random.key(0)
    indices = jnp.array(PROBES)

    def advance(u, _):
        result = stepper.step(u, key=key)
        return result, (result[0, indices], jnp.isfinite(result).all())

    _, (probes, valid) = jax.lax.scan(advance, initial, None, length=round(T / DT))
    if not np.all(valid):
        return {
            "mean": mean,
            "outcome": "pole",
            "first_nonfinite_step": int(np.where(~np.asarray(valid))[0][0]) + 1,
        }
    values = np.concatenate((np.asarray(initial[0, indices])[None], np.asarray(probes)))
    times = []
    for series in values.T:
        crossing = np.flatnonzero((series[:-1] < 0.2) & (series[1:] >= 0.2))
        if crossing.size:
            i = crossing[0]
            times.append(
                float(DT * (i + (0.2 - series[i]) / (series[i + 1] - series[i])))
            )
        else:
            times.append(None)
    success = None not in times and times[0] < times[1]
    return {
        "mean": mean,
        "outcome": "success" if success else "failure",
        "crossing_times": times,
    }


def calibrate():
    """Find the smallest tested failing mean without changing the registered bracket."""
    low, high = 0.028, 0.040
    samples = [measure(low), measure(high)]
    result = {"literature_saddle_node": 0.03401, "samples": samples}
    if [row["outcome"] for row in samples] != ["success", "failure"]:
        return result | {
            "status": "unresolved",
            "reason": "registered bracket failed",
            "bracket": [low, high],
        }

    while high - low > 1e-5:
        middle = (low + high) / 2
        row = measure(middle)
        samples.append(row)
        if row["outcome"] == "pole":
            return result | {
                "status": "unresolved",
                "reason": "non-finite trajectory",
                "bracket": [low, high],
            }
        if row["outcome"] == "success":
            low = middle
        else:
            high = middle

    means = [round(high * factor, 5) for factor in (0.94, 0.98, 1.02, 1.06)]
    controls = [measure(mean) for mean in means]
    result.update(
        bracket=[low, high],
        threshold=high,
        levels=means,
        constant_light_controls=controls,
    )
    outcomes = [
        row["outcome"]
        for row in sorted([*samples, *controls], key=lambda row: row["mean"])
    ]
    if "pole" in outcomes or outcomes != sorted(outcomes, reverse=True):
        return result | {
            "status": "unresolved",
            "reason": "non-finite or nonmonotone controls",
        }
    return result | {"status": "resolved"}


if __name__ == "__main__":
    if not jax.config.jax_enable_x64:
        raise RuntimeError("The registered calibration requires float64.")
    print(json.dumps(calibrate(), indent=2))
