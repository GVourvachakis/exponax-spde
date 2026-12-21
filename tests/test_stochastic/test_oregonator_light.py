"""Registered finite-grid Oregonator light checks (issue #221)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from test_block_linear import normwise, requires_x64
from test_oregonator import _analytic_jacobian, _fixed_point, _reaction

import exponax_spde as spde

N, MEAN, DT, TAU = 16, 0.002, 1 / 128, 1 / 4
MODES = (0.01, 0.02, 0.01)
Q, EPSILON, F = 0.002, 0.1, 3.0
STEPS = 32


def _stepper(mean=MEAN, dt=DT, d=1):
    return spde.StochasticOregonator(
        d,
        2 * np.pi,
        N,
        dt,
        phi=mean,
        epsilon=EPSILON,
        f=F,
        q=Q,
        diffusivity=(1, 1),
        order=2,
        dealiasing_fraction=0.5,
        sigma=(0, 0),
    )


def _initial(stepper, *, uniform=False):
    first = jnp.full((N,), 0.0002)
    if not uniform:
        first *= jnp.cos(2 * jnp.pi * jnp.arange(N) / N)
    return stepper.equilibrium[0] + jnp.stack((first, jnp.full((N,), -0.0001)))


def _process(variances=MODES):
    return spde.OregonatorLightProcess(correlation_time=TAU, mode_variances=variances)


def _fields(process, z, mean):
    return jax.lax.map(lambda state: process.field(state, mean=mean, num_points=N), z)


def _chemistry_history(stepper, initial, key, fields=None):
    stream = jax.random.fold_in(key, 2)

    def advance(u, n):
        subkey = jax.random.fold_in(stream, n)
        if fields is None:
            result = stepper.step(u, key=subkey)
        else:
            result = stepper.step_with_light(u, fields[n], key=subkey)
        return result, result

    return jax.lax.scan(advance, initial, jnp.arange(STEPS))[1]


def _assert_light_replay(seed):
    stepper, process = _stepper(), _process()
    key, u0 = jax.random.key(seed), _initial(stepper)
    rollout = jax.jit(spde.oregonator_light_rollout(stepper, process, STEPS))
    u, z = rollout(u0, None, key)
    repeated, repeated_z = rollout(u0, None, key)
    fields = _fields(process, z[:-1], stepper.phi)
    replayed_fields = _fields(process, repeated_z[:-1], stepper.phi)
    assert np.isfinite(u).all() and np.isfinite(fields).all()
    assert np.all(np.asarray(fields) > 0)  # L4 on the recorded L1 fields.
    np.testing.assert_array_equal(u, repeated)
    np.testing.assert_array_equal(fields, replayed_fields)
    # Replay through single-step calls with the recorded physical inputs.
    replay_step = jax.jit(
        lambda u, field, key: stepper.step_with_light(u, field, key=key)
    )
    stream = jax.random.fold_in(key, 2)
    replay = [u0]
    for n, field in enumerate(fields):
        replay.append(replay_step(replay[-1], field, jax.random.fold_in(stream, n)))
    np.testing.assert_array_equal(u, jnp.stack(replay))
    print("L1: bitwise helper repeat and supplied-light replay, 32 steps")


@requires_x64
def test_light_replay():
    """L1. Replay each left-point field with the original chemistry key."""
    _assert_light_replay(221160101)


@requires_x64
def test_light_replay_floor_followup():
    """Fresh replay gate for the separately compiled light reconstruction."""
    _assert_light_replay(221190101)


def _assert_constant_light_limit(mean, variances, seed):
    stepper, process = _stepper(mean), _process(variances)
    key, u0 = jax.random.key(seed), _initial(stepper)
    u, z = jax.jit(spde.oregonator_light_rollout(stepper, process, STEPS))(
        u0, None, key
    )
    fields = _fields(process, z[:-1], stepper.phi)
    np.testing.assert_array_equal(fields, np.full((STEPS, N), mean))
    existing = _chemistry_history(stepper, u0, key)
    assert np.isfinite(existing).all()
    np.testing.assert_array_equal(u[1:], existing)
    if mean == 0:
        print("L2: exact zero field and bitwise fallback, 32 steps")
    else:
        supplied = _chemistry_history(stepper, u0, key, fields)
        error = max(
            normwise(a, b, 1e-12) for a, b in zip(supplied, existing, strict=True)
        )
        print(
            "L3: exact constant field and bitwise fallback, 32 steps; "
            f"supplied normwise={error:.12g}"
        )


@pytest.mark.parametrize(
    ("mean", "variances", "seed"), [(0, MODES, 221160102), (MEAN, (0, 0, 0), 221160103)]
)
@requires_x64
def test_constant_light_limits(mean, variances, seed):
    """L2–L3. Trace-time fallback agrees bitwise, supplied field to round-off."""
    _assert_constant_light_limit(mean, variances, seed)


@pytest.mark.parametrize(
    ("mean", "variances", "seed"), [(0, MODES, 221190102), (MEAN, (0, 0, 0), 221190103)]
)
@requires_x64
def test_constant_light_limits_floor_followup(mean, variances, seed):
    """Fresh checks that the two-scan rollout retains the constant limits."""
    _assert_constant_light_limit(mean, variances, seed)


@requires_x64
def test_light_replay_bounded_staging():
    """L1 with the round-120 key after bounding physical field staging."""
    _assert_light_replay(221200101)


@requires_x64
def test_light_single_step_replay_fresh_key():
    """Confirm supplied-field single-step replay on the fresh addendum key."""
    _assert_light_replay(221200111)


@pytest.mark.parametrize(
    ("mean", "variances", "seed"),
    [(0, MODES, 221200102), (MEAN, (0, 0, 0), 221200103)],
)
@requires_x64
def test_constant_light_limits_bounded_staging(mean, variances, seed):
    """L2–L3 with the round-120 keys after bounding field staging."""
    _assert_constant_light_limit(mean, variances, seed)


@requires_x64
def test_rollout_bounded_light_memory():
    """Keep temporaries bounded even when the dense output retains 8,000 states."""
    solver = spde.StochasticOregonator(
        1, 48, 1024, 1 / 800, phi=0.03, diffusivity=(1, 0), sigma=(0, 0)
    )
    state = jnp.full((2, 1024), solver.equilibrium[0])
    process = _process()
    temps = []
    for steps in (64, 8000):
        for stride in (1, steps):
            rollout = spde.oregonator_light_rollout(
                solver, process, steps, stride=stride
            )
            compiled = (
                jax.jit(rollout).lower(state, jnp.zeros(5), jax.random.key(0)).compile()
            )
            temps.append(compiled.memory_analysis().temp_size_in_bytes)
    print(f"Bounded staging bytes (64 dense/final, 8000 dense/final): {temps}")
    assert max(temps) <= 2 * 1024**2
    assert max(np.asarray(temps[2:]) - temps[:2]) <= 128 * 1024


@requires_x64
def test_light_representable_vertices():
    """L4. All vertices of the registered five-coordinate cube are representable."""
    bits = (np.arange(32)[:, None] >> np.arange(5)) & 1
    fields = np.asarray(
        _fields(_process(), jnp.asarray(12 * bits - 6, dtype=float), MEAN)
    )
    assert np.isfinite(fields).all() and np.all(fields > 0)
    print(
        f"L4: finite positive cube light; min={fields.min():.12g}, "
        f"max={fields.max():.12g}; L1/L5 check sampled fields"
    )


def _numpy_fields(z):
    theta = 2 * np.pi * np.arange(N) / N
    basis = np.stack(
        (np.ones(N), np.cos(theta), np.sin(theta), np.cos(2 * theta), np.sin(2 * theta))
    )
    weights = np.sqrt([MODES[0], MODES[1], MODES[1], MODES[2], MODES[2]])
    return MEAN * np.exp((z * weights) @ basis - sum(MODES) / 2)


@requires_x64
def test_light_ou_transition():
    """L5 deterministic control. Expand the OU recursion as a weighted normal sum."""
    process = _process()
    a = np.exp(-DT / TAU)
    scale = np.sqrt(1 - np.exp(-2 * DT / TAU))
    root = jax.random.key(221160106)

    @jax.jit
    def path(key):
        z = process.stationary_state(key=jax.random.fold_in(key, 0))
        stream = jax.random.fold_in(key, 1)

        def step(z, n):
            z = process.advance(z, DT, key=jax.random.fold_in(stream, n))
            return z, z

        _, history = jax.lax.scan(step, z, jnp.arange(STEPS))
        return jnp.concatenate((z[None], history))

    def normal_stream(key):
        stream = jax.random.fold_in(key, 1)
        return jax.vmap(
            lambda n: jax.random.normal(jax.random.fold_in(stream, n), (5,))
        )(jnp.arange(STEPS))

    z_error, field_error = 0.0, 0.0
    for i in range(8):
        key = jax.random.fold_in(root, i)
        z0 = np.asarray(jax.random.normal(jax.random.fold_in(key, 0), (5,)))
        raw = np.asarray(normal_stream(key))
        reference = np.stack(
            [
                a**n * z0 + scale * (a ** np.arange(n - 1, -1, -1) @ raw[:n])
                for n in range(STEPS + 1)
            ]
        )
        history = path(key)
        z_error = max(z_error, normwise(history, reference, 1e-12))
        field_error = max(
            field_error,
            normwise(_fields(process, history, MEAN), _numpy_fields(reference), 1e-12),
        )
    print(
        "L5 OU transition: eight paths, all 33 levels; "
        f"coordinate normwise={z_error:.12g}, light normwise={field_error:.12g}"
    )


@pytest.mark.slow
@requires_x64
def test_light_moments():
    """L5. E exp(G-s²/2)=1, and the product expectation is exp(C_ij)."""
    process = _process()
    root = jax.random.key(221160105)
    size, chunk = 163_840, 2048

    def path(i):
        key = jax.random.fold_in(root, i)
        z0 = process.stationary_state(key=jax.random.fold_in(key, 0))
        stream = jax.random.fold_in(key, 1)

        def step(z, n):
            z = process.advance(z, DT, key=jax.random.fold_in(stream, n))
            return z, z

        _, history = jax.lax.scan(step, z0, jnp.arange(STEPS))
        fields = _fields(process, jnp.stack((z0, history[15], history[31])), MEAN)
        chosen = fields[:, jnp.array([0, N // 8])]
        means = chosen[jnp.array([0, 2])].reshape(-1)
        products = (chosen[0, 0] - MEAN) * (chosen - MEAN)
        return jnp.concatenate((means, products.reshape(-1))), jnp.all(
            jnp.isfinite(fields) & (fields > 0)
        )

    batch = jax.jit(jax.vmap(path))
    total, squares = np.zeros(10), np.zeros(10)
    for start in range(0, size, chunk):
        values, valid = map(np.asarray, batch(jnp.arange(start, start + chunk)))
        assert valid.all()
        total += values.sum(axis=0)
        squares += np.square(values).sum(axis=0)
    means = total / size
    errors = np.sqrt((squares - size * means**2) / ((size - 1) * size))
    angles = np.array([0, np.pi / 4])
    spatial = MODES[0] + MODES[1] * np.cos(angles) + MODES[2] * np.cos(2 * angles)
    covariance = np.exp(-np.array([0, 1 / 8, 1 / 4])[:, None] / TAU) * spatial
    target = np.concatenate(
        (np.full(4, MEAN), (MEAN**2 * np.expm1(covariance)).reshape(-1))
    )
    z = (means - target) / errors
    rse = errors / np.abs(means)
    for name, a, b, c, d, e in zip(
        (
            "mean t=0 x=0",
            "mean t=0 x=L/8",
            "mean t=1/4 x=0",
            "mean t=1/4 x=L/8",
            "cov lag=0 dx=0",
            "cov lag=0 dx=L/8",
            "cov lag=1/8 dx=0",
            "cov lag=1/8 dx=L/8",
            "cov lag=1/4 dx=0",
            "cov lag=1/4 dx=L/8",
        ),
        target,
        means,
        errors,
        z,
        rse,
        strict=True,
    ):
        verdict = "PASS" if abs(d) <= 3.29 and e <= 0.04 else "FAIL"
        print(
            f"L5 {name}: target={a:.12g}, estimate={b:.12g}, SE={c:.12g}, "
            f"z={d:.12g}, RSE={e:.12g}, {verdict}"
        )
    assert np.all(np.abs(z) <= 3.29) and np.all(rse <= 0.04)


def _oracle(u, dt, light):
    """NumPy rFFT oracle with exp and both phi functions from an augmented exp."""
    s = _fixed_point(F, MEAN)
    J = _analytic_jacobian(s, F, MEAN)
    k = np.arange(N // 2 + 1)
    matrices = []
    for mode in k:
        block = np.zeros((6, 6))
        block[:2, :2] = dt * (J - mode**2 * np.eye(2))
        block[:2, 2:4] = block[2:4, 4:] = np.eye(2)
        matrices.append(expm(block)[:2])
    E, f1, f2 = np.split(np.stack(matrices), 3, axis=-1)

    def reaction(w):
        physical = np.fft.irfft(w * (k <= 3), n=N)
        remainder = _reaction(physical + s, F, light) - J @ physical
        return np.fft.rfft(remainder) * (k <= 3)

    w = np.fft.rfft(u - s)
    g = reaction(w)
    stage = np.einsum("kij,jk->ik", E, w) + dt * np.einsum("kij,jk->ik", f1, g)
    result = stage + dt * np.einsum("kij,jk->ik", f2, reaction(stage) - g)
    return np.fft.irfft(result, n=N) + s


@requires_x64
def test_deterministic_time_varying_light():
    """L6. The frozen-light defect starts at -h² B(y) phi'(t)/2."""
    nodes = np.arange(129) / 128
    initial = _initial(_stepper(), uniform=True)
    y0 = np.concatenate((np.asarray(initial[:, 0]), np.zeros(2)))

    def light(t):
        return MEAN * (1 + 0.2 * np.sin(2 * np.pi * t))

    def ode(t, augmented):
        u, v, _, _ = augmented
        phi = light(t)
        J = np.array(
            [
                [
                    (1 - 2 * u - 2 * Q * (F * v + phi) / (u + Q) ** 2) / EPSILON,
                    -F * (u - Q) / (EPSILON * (u + Q)),
                ],
                [1, -1],
            ]
        )
        b = np.array([-(u - Q) / (EPSILON * (u + Q)), 0])
        phidot = 0.4 * np.pi * MEAN * np.cos(2 * np.pi * t)
        return np.concatenate(
            (_reaction((u, v), F, phi), J @ augmented[2:] - b * phidot / 2)
        )

    references = [
        solve_ivp(
            ode,
            (0, 1),
            y0,
            method=method,
            t_eval=nodes,
            rtol=1e-12,
            atol=1e-14,
            max_step=1 / 256,
        )
        for method in ("DOP853", "Radau")
    ]
    assert all(sol.success for sol in references)
    reference, leading = np.split(references[0].y.T, 2, axis=1)
    radau, radau_leading = np.split(references[1].y.T, 2, axis=1)
    normwise(reference, radau, 1e-10)
    normwise(leading, radau_leading, 1e-8)
    leading_max = np.max(np.abs(leading))
    key = jax.random.key(0)  # No chemical noise in this deterministic fixture.
    remainders = []
    for denominator in (128, 256, 512):
        h = 1 / denominator
        stepper = _stepper(dt=h)
        lights = np.broadcast_to(
            light(np.arange(denominator) * h)[:, None], (denominator, N)
        )

        def advance(u, field, stepper=stepper):
            result = stepper.step_with_light(u, field, key=key)
            return result, result

        history = jax.lax.scan(advance, initial, jnp.asarray(lights))[1]
        left = _oracle(np.asarray(initial), h, light(0))
        right = _oracle(np.asarray(initial), h, light(h))
        roundoff = normwise(history[0], left, 1e-12)
        separation = np.max(np.abs(left - right)) / np.max(np.abs(left))
        assert separation > 100 * 1e-12
        compared = np.concatenate(
            (
                np.asarray(initial)[None],
                np.asarray(history)[denominator // 128 - 1 :: denominator // 128],
            )
        )
        error = compared - reference[:, :, None]
        remainder = np.max(np.abs(error / h - leading[:, :, None]))
        clearance = min(
            np.min(np.asarray(history)[:, 0] + Q),
            np.min(reference[:, 0] + Q),
            float(initial[0, 0] + Q),
        )
        remainders.append(remainder)
        print(
            f"L6 h=1/{denominator}: error={np.max(np.abs(error)):.12g}, "
            f"leading={leading_max:.12g}, remainder={remainder:.12g}, "
            f"clearance={clearance:.12g}, oracle={roundoff:.12g}, "
            f"right separation={separation:.12g}"
        )
        assert np.max(np.abs(error)) <= 2 * h * leading_max and clearance > Q
        assert remainder <= 0.1 * leading_max
    ratios = np.asarray(remainders[:-1]) / remainders[1:]
    print(f"L6 remainder ratios: {ratios[0]:.12g}, {ratios[1]:.12g}")
    assert np.all(ratios >= 1.5)


@requires_x64
def test_light_pole_replay():
    """L7. A valid supplied light does not override the chemical pole guard."""
    stepper = _stepper()
    safe = jnp.full((2, N), stepper.equilibrium[0])
    light = jnp.full((N,), MEAN)
    key = jax.random.key(221160104)
    step = jax.jit(lambda u: stepper.step_with_light(u, light, key=key))
    assert np.isfinite(step(safe)).all()
    for activator in (-Q, -2 * Q):
        bad = safe.at[0, 0].set(activator)
        assert np.isnan(step(bad)).all() and np.isnan(step(bad)).all()
    print("L7: safe control finite; u=-q and u=-2q give all NaN on both repeats")


@requires_x64
def test_spatial_light_oracle():
    """L8. Independently validate the signed activation of mode one."""
    stepper = _stepper()
    state = jnp.full((2, N), _fixed_point(F, MEAN))
    light = MEAN * (1 + np.cos(2 * np.pi * np.arange(N) / N) / 4)
    reference = _oracle(np.asarray(state), DT, light)
    actual = jax.jit(
        lambda u, field: stepper.step_with_light(u, field, key=jax.random.key(0))
    )(state, light)
    error = normwise(actual, reference, 1e-12)

    def mode(u):
        return 2 * np.fft.rfft(u[0])[1].real / N

    target = mode(reference)
    assert abs(target) > 1e-12
    actual_mode = mode(np.asarray(actual))
    modal_error = normwise(actual_mode, target, 1e-12)
    print(
        f"L8: full normwise={error:.12g}, cosine target={target:.12g}, "
        f"cosine estimate={actual_mode:.12g}, cosine normwise={modal_error:.12g}"
    )


@requires_x64
def test_invalid_supplied_light():
    """L9. Any invalid grid value invalidates both chemical channels."""
    stepper = _stepper()
    u = jnp.full((2, N), stepper.equilibrium[0])
    key = jax.random.key(221160107)
    step = jax.jit(lambda light: stepper.step_with_light(u, light, key=key))
    light = jnp.full((N,), MEAN)
    assert np.isfinite(step(light)).all()
    for value in (-MEAN, np.nan, np.inf, -np.inf):
        assert np.isnan(step(light.at[0].set(value))).all()
    print("L9: negative, NaN and both infinities give all NaN; safe control finite")


@requires_x64
def test_light_dimension_and_mode_bound():
    """L10. Reject a 2-D Oregonator and an included even-grid Nyquist."""
    stepper, process = _stepper(d=2), _process()
    with pytest.raises(ValueError, match="one spatial dimension"):
        spde.oregonator_light_rollout(stepper, process, 1)
    safe = jnp.full((2, N, N), stepper.equilibrium[0])
    with pytest.raises(ValueError, match="one spatial dimension"):
        stepper.step_with_light(
            safe, jnp.full((N, N), MEAN), key=jax.random.key(221160108)
        )
    with pytest.raises(ValueError, match="K < N/2"):
        process.field(jnp.zeros(5), mean=MEAN, num_points=4)
    print(
        "L10: two-dimensional helper, supplied step, and Nyquist mode raise ValueError"
    )
