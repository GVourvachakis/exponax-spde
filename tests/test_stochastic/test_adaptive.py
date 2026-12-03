"""Check dyadic controller replay and non-anticipation on both noise laws."""

import json

import jax
import numpy as np
import pytest

from validation._adaptive import END, OUTPUT_TICKS, J, adaptive, fixed


@pytest.mark.parametrize("noise_type", ["additive", "multiplicative"])
def test_adaptive_forced_replay(noise_type):
    """The selected stepper consumes exactly the fixed-grid noise block."""
    key = jax.random.key(541001)
    for level in (0, J):
        run = jax.jit(adaptive(noise_type, False, force=level))
        actual = run(key, key, END + 1, -1)
        _, expected, finite = jax.jit(fixed(noise_type, False, 2 ** (J - level), 1))(
            key
        )
        err = np.max(abs(np.asarray(expected) - np.asarray(actual.outputs)))
        print(
            json.dumps(
                dict(
                    level=level, max_abs=float(err), ticks=actual.output_times.tolist()
                )
            )
        )
        assert finite and err <= 1e-12
        np.testing.assert_array_equal(actual.output_times, np.arange(5) * OUTPUT_TICKS)


@pytest.mark.parametrize("noise_type", ["additive", "multiplicative"])
def test_adaptive_predictable_and_aligned(noise_type):
    """Replace the entire unseen suffix without changing the boundary decision."""
    key, alternate = jax.random.key(541001), jax.random.key(541002)
    watch = 2 * OUTPUT_TICKS
    run = jax.jit(adaptive(noise_type, True))
    original = run(key, key, watch, watch)
    changed = run(key, alternate, watch, watch)
    after = np.max(
        abs(np.asarray(original.after_decision) - np.asarray(changed.after_decision))
    )
    print(
        json.dumps(
            dict(
                tick=watch,
                level=int(original.decision),
                changed_level=int(changed.decision),
                state_change=float(after),
                ticks=original.output_times.tolist(),
                steps=int(original.steps),
                backstops=int(original.backstops),
            )
        )
    )
    assert original.decision >= 0 and original.decision == changed.decision
    assert np.isfinite(after) and after > 0
    np.testing.assert_array_equal(original.outputs[:3], changed.outputs[:3])
    for result in (original, changed):
        np.testing.assert_array_equal(result.output_times, np.arange(5) * OUTPUT_TICKS)
        assert result.tick == END
