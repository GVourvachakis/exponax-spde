"""Check the gathered ETD map and replay against public fixed and switch paths."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from validation._adaptive import END, H_MAX, OUTPUT_TICKS, N, adaptive, initial, stepper
from validation._adaptive_gather import apply, coefficients, drift_and_choice, gathered


@pytest.mark.slow
@pytest.mark.parametrize("stiff", [False, True], ids=("ordinary", "stiff"))
@pytest.mark.parametrize("noise", ["additive", "multiplicative"])
def test_gather_switch_replay(noise, stiff):
    """Use the archived phase-one keys, widths and requested Fourier outputs."""
    seed = jax.random.fold_in(jax.random.key(541010), int(noise == "multiplicative"))
    seed = jax.random.fold_in(seed, int(stiff))
    keys = jax.vmap(lambda i: jax.random.fold_in(seed, i))(jnp.arange(128)).reshape(
        8, 16
    )
    old = jax.jit(jax.vmap(adaptive(noise, stiff, refinement=4)))
    new = jax.jit(jax.vmap(gathered(noise, stiff, refinement=4)))
    delta = 0.0
    state_scale = 0.0
    eps = 0.0
    bitwise = True
    identical_decisions = True

    def compare(a, b):
        nonlocal delta, state_scale, eps, bitwise, identical_decisions
        for name, x, y in zip(a._fields, a, b, strict=True):
            x, y = np.asarray(x), np.asarray(y)
            if name in ("state", "outputs", "after_decision"):
                assert np.all(np.isfinite(x)) and np.all(np.isfinite(y)), name
                delta = max(delta, float(np.max(np.abs(x - y))))
                state_scale = max(
                    state_scale, float(np.max(np.abs(x))), float(np.max(np.abs(y)))
                )
                eps = max(eps, float(np.finfo(x.real.dtype).eps))
                bitwise &= x.tobytes() == y.tobytes()
            else:
                identical_decisions &= np.array_equal(x, y)

    for batch in keys:
        cutover = np.full(16, END + 1)
        watch = np.full(16, -1)
        compare(old(batch, batch, cutover, watch), new(batch, batch, cutover, watch)[0])
    k0, k1 = jax.random.key(541001), jax.random.key(541002)
    watch = 2 * OUTPUT_TICKS
    compare(
        jax.jit(adaptive(noise, stiff))(k0, k1, watch, watch),
        jax.jit(gathered(noise, stiff))(k0, k1, watch, watch)[0],
    )
    # The archived Fourier states span different scales. Allow round-off
    # proportional to the largest state and keep all width decisions exact.
    roundoff = eps * state_scale
    print(
        json.dumps(
            dict(
                max_abs=delta,
                state_scale=state_scale,
                scaled_epsilons=delta / roundoff if roundoff else 0.0,
                bound=8 * roundoff,
                bitwise=bitwise,
                identical_decisions=identical_decisions,
            )
        )
    )
    assert identical_decisions and delta <= 8 * roundoff


@pytest.mark.parametrize("noise", ["additive", "multiplicative"])
@pytest.mark.parametrize("backstop", [False, True])
def test_gather_one_step(noise, backstop):
    """Independently apply exp(hA) and h phi1(hA) with a supplied increment."""
    level = 5 if backstop else 2
    dt = H_MAX / 2**level
    model = stepper(noise, True, dt, tamed=backstop)
    u_hat = initial(True)
    kick = model.sample_increment(jax.random.key(551001))
    table = coefficients(True, 1, N)
    _, _, physical, cubic = drift_and_choice(u_hat, 0, 0, 1, N, True)
    got = apply(u_hat, kick, level, backstop, physical, cubic, table, noise, 1, N)
    projected = np.fft.irfft(np.asarray(u_hat) * (np.arange(N // 2 + 1) < N / 4))
    f = -2 * projected**3
    if backstop:
        f /= 1 + dt * abs(f)
    f = np.fft.rfft(f) * (np.arange(N // 2 + 1) < N / 4)
    symbol = 2 - 0.1 * np.arange(N // 2 + 1) ** 2
    exact = np.exp(dt * symbol) * np.asarray(u_hat) + np.expm1(dt * symbol) / symbol * f
    if noise == "additive":
        exact += np.asarray(kick)
    else:
        exact += np.exp(dt * symbol) * np.fft.rfft(
            0.35 * np.fft.irfft(np.asarray(u_hat)) * np.fft.irfft(np.asarray(kick))
        )
    error = float(np.max(abs(np.asarray(got) - exact)) / np.max(abs(exact)))
    public = np.asarray(model.step_with_increment(u_hat, kick))
    public_error = float(np.max(abs(np.asarray(got) - public)) / np.max(abs(public)))
    print(json.dumps(dict(numpy_relative=error, public_relative=public_error)))
    assert error <= 1e-12
    assert public_error <= 1e-12
