"""Registered finite-grid checks for the additive reaction-flow split (#174)."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import chi2, norm, t

import exponax_spde as spde

EXTENT = 2 * np.pi
ROUND_OFF = 1e-13
BATCH = 256
requires_x64 = pytest.mark.skipif(not jax.config.x64_enabled, reason="Float64 gate.")


def cubic_flow(u, h):
    """Forward-global flow for u' = 1.8(u - u³)."""
    return u * jnp.exp(1.8 * h) / jnp.sqrt(1 + u**2 * jnp.expm1(3.6 * h))


def cubic_oracle(u, h):
    return u / np.sqrt(u**2 + (1 - u**2) * np.exp(-3.6 * h))


def logistic_flow(u, h):
    """The deterministic control is restricted to [0, 1]."""
    return u / (u + (1 - u) * jnp.exp(-1.8 * h))


def logistic_oracle(u, h):
    return u * np.exp(1.8 * h) / (1 + u * np.expm1(1.8 * h))


def lie(d, n, h, flow=cubic_flow, **kwargs):
    config = dict(
        scheme="lie",
        reaction_flow=flow,
        first_order_coefficient=0,
        dealiasing_fraction=None,
        diffusivity=0.05,
        noise_alpha=4,
        mean_noise=True,
    )
    return spde.StochasticReactionDiffusion(d, EXTENT, n, h, **(config | kwargs))


def normwise_error(actual, reference):
    """Allow round-off across code paths, not nonzero output for a zero oracle."""
    reference = np.asarray(reference)
    error = np.max(np.abs(np.asarray(actual) - reference))
    scale = np.max(np.abs(reference))
    return float(error / scale if scale else (0 if error == 0 else np.inf))


def squared_wavenumbers(d, n):
    axes = [np.fft.fftfreq(n, 1 / n)] * (d - 1) + [np.fft.rfftfreq(n, 1 / n)]
    return sum(k**2 for k in np.meshgrid(*axes, indexing="ij", sparse=True))


@requires_x64
@pytest.mark.parametrize("d", [1, 2])
def test_additive_lie_cubic_parity_and_replay(d):
    """Use one diffusion kick bank for two public steppers and the NumPy split."""
    h, n, sigma = 1 / 16, 16, 0.2
    params = dict(sigma=sigma, diffusivity=0.05, noise_alpha=4, mean_noise=True)
    model = lie(d, n, h, sigma=sigma)
    ac = spde.StochasticAllenCahn(d, EXTENT, n, h, scheme="lie", lambda_=1.8, **params)
    diffusion = spde.StochasticDiffusion(d, EXTENT, n, h, **params)
    x = EXTENT * np.arange(n) / n
    initial = 0.3 + 0.4 * np.cos(x)
    if d == 2:
        initial = initial[:, None] + 0.15 * np.sin(x)[None, :]
    axes = tuple(range(1, d + 1))
    start = np.fft.rfftn(initial[None], axes=axes)
    parity_seed, replay_seed = (791101, 791102) if d == 1 else (781101, 781102)
    key = jax.random.fold_in(jax.random.key(parity_seed), d)
    keys = jax.vmap(lambda i: jax.random.fold_in(key, i))(jnp.arange(8))
    kicks = jax.jit(jax.vmap(diffusion.sample_increment))(keys)

    def simulate(stepper):
        def step(u, kick):
            updated = stepper.step_with_increment(u, kick)
            return updated, updated

        return jax.jit(lambda u, inc: jax.lax.scan(step, u, inc)[1])(start, kicks)

    parity = np.asarray(simulate(ac))
    actual = np.asarray(simulate(model))
    values = []
    state = start
    propagator = np.exp(-0.05 * h * squared_wavenumbers(d, n))
    for k in np.asarray(kicks):
        field = np.fft.irfftn(state, s=(n,) * d, axes=axes)
        state = propagator * np.fft.rfftn(cubic_oracle(field, h), axes=axes) + k
        values.append(state)

    def path_error(path, reference):
        return max(
            normwise_error(result, target)
            for result, target in zip(path, reference, strict=True)
        )

    own_key = jax.random.fold_in(jax.random.key(replay_seed), d)
    own_kick = jax.jit(lambda k: model.sample_increment(k))(own_key)
    replayed = jax.jit(lambda u, kick: model.step_with_increment(u, kick))(
        start, own_kick
    )
    keyed = jax.jit(lambda u, k: model.step_fourier(u, key=k))(start, own_key)
    errors = (
        path_error(actual, values),
        path_error(parity, values),
        path_error(actual, parity),
        normwise_error(replayed, keyed),
    )
    print(
        f"d={d} keys={parity_seed}/{replay_seed}: eight supplied kicks; "
        f"generic/NumPy={errors[0]:.9g}, Allen–Cahn/NumPy={errors[1]:.9g}, "
        f"generic/Allen–Cahn={errors[2]:.9g}, own replay={errors[3]:.9g}"
    )
    assert max(errors) <= ROUND_OFF


@requires_x64
@pytest.mark.parametrize("name", ["cubic", "logistic"])
def test_additive_lie_flow_constants_and_semigroup(name):
    """Separate the reaction-only control from the PDE's full split update."""
    if name == "cubic":
        flow, oracle = cubic_flow, cubic_oracle
        points = np.linspace(-1.5, 1.25, 16)
        constants = np.asarray([-1.5, -1, -0.5, 0, 0.5, 1, 1.25])
        equilibria = np.asarray([-1.0, 0.0, 1.0])
    else:
        flow, oracle = logistic_flow, logistic_oracle
        points = constants = np.linspace(0, 1, 16)
        equilibria = np.asarray([0.0, 1.0])

    def fields(values):
        return np.broadcast_to(values[:, None, None], (len(values), 1, 16))

    def advance(initial, h, nu):
        model = lie(1, 16, h, flow, sigma=0, diffusivity=nu)
        state = np.fft.rfft(initial)
        result = jax.jit(
            jax.vmap(lambda u: model.step_with_increment(u, jnp.zeros_like(u)))
        )(state)
        return np.fft.irfft(np.asarray(result), n=16)

    fixture = np.concatenate((points[None, None, :], fields(equilibria)))
    constant_fields = fields(constants)

    def batch_error(actual, expected):
        return max(
            normwise_error(value, target)
            for value, target in zip(actual, expected, strict=True)
        )

    widths = (1 / 16, 1 / 8)
    flow_error = max(
        batch_error(advance(fixture, h, 0), oracle(fixture, h)) for h in widths
    )
    constant_error = max(
        batch_error(advance(constant_fields, h, 0.05), oracle(constant_fields, h))
        for h in widths
    )
    via_two = advance(advance(fixture, widths[0], 0), widths[1], 0)
    direct = advance(fixture, sum(widths), 0)
    semigroup_error = batch_error(via_two, direct)
    print(
        f"{name}: 16 grid values, {len(constants)} constants, "
        f"flow={flow_error:.9g}, constant={constant_error:.9g}, "
        f"semigroup={semigroup_error:.9g}"
    )
    assert max(flow_error, constant_error, semigroup_error) <= ROUND_OFF


def heat_integral(rate, time):
    """Integral of exp(2s rate), including the exact DC limit."""
    z = 2 * time * rate
    return time * np.divide(np.expm1(z), z, out=np.ones_like(z), where=z != 0)


@requires_x64
@pytest.mark.slow
def test_additive_lie_discrete_gaussian_law():
    """Use analytic real-mode means and centred powers, not the unsplit law.

    The sampler multiplies the FFT of real iid grid noise by
    sigma * sqrt(q * F_h(L) / dx). Its raw FFT power is N, so the physical
    orthonormal coefficients (DC: sqrt(ell)/N; interior: sqrt(2ell)/N times
    real and minus imaginary parts) have innovation variance sigma² q F_h(L).
    Only the propagator includes the reaction. Accumulate its geometric sum
    for the chain power, with an independent continuous-time diagnostic.
    """
    n, h, steps, sigma, count = 32, 1 / 8, 8, 0.25, 8192
    x = EXTENT * np.arange(n) / n
    initial = (
        0.35
        + 0.20 * np.cos(x)
        + 0.10 * np.sin(x)
        + 0.07 * np.cos(2 * x)
        - 0.05 * np.sin(2 * x)
        + 0.04 * np.cos(3 * x)
        + 0.03 * np.sin(3 * x)
    )
    start = np.fft.rfft(initial)[None]
    modes = np.repeat(np.arange(4), [1, 2, 2, 2])
    symbols = -0.05 * modes**2
    q = (1.0 + modes**2) ** -4
    init = np.sqrt(EXTENT) * np.asarray(
        [
            0.35,
            0.20 / np.sqrt(2),
            0.10 / np.sqrt(2),
            0.07 / np.sqrt(2),
            -0.05 / np.sqrt(2),
            0.04 / np.sqrt(2),
            0.03 / np.sqrt(2),
        ]
    )
    cutoff = min(5.0, t.ppf(1 - 0.01 / 56, count - 1))
    all_z, all_rse, all_p, multiplier_errors = [], [], [], []
    names = ("DC", "cos1", "sin1", "cos2", "sin2", "cos3", "sin3")

    for index, a in enumerate((0.0, -0.3)):

        def flow(u, dt, a=a):
            return jnp.exp(a * dt) * u

        model = lie(1, n, h, flow, sigma=sigma)
        deterministic = lie(1, n, h, flow, sigma=0)
        expected = np.exp(h * (a - 0.05 * np.arange(n // 2 + 1) ** 2)) * start
        advanced = jax.jit(
            lambda u, inc, model=deterministic: model.step_with_increment(u, inc)
        )(start, jnp.zeros_like(start))
        multiplier = normwise_error(advanced, expected)
        multiplier_errors.append(multiplier)

        def one(key, stepper=model):
            def step(value, step_index):
                subkey = jax.random.fold_in(key, step_index)
                return stepper.step_fourier(value, key=subkey), None

            final, _ = jax.lax.scan(step, jnp.asarray(start), jnp.arange(steps))
            return final[0, :4]

        batch = jax.jit(jax.vmap(one))
        root = jax.random.fold_in(jax.random.key(781103), index)
        terminal = []
        for begin in range(0, count, BATCH):
            keys = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(
                root, jnp.arange(begin, begin + BATCH)
            )
            terminal.append(np.asarray(batch(keys)))
        raw = np.concatenate(terminal)
        sample = np.column_stack(
            (
                raw[:, 0].real * np.sqrt(EXTENT) / n,
                np.stack((raw[:, 1:].real, -raw[:, 1:].imag), axis=-1).reshape(count, 6)
                * np.sqrt(2 * EXTENT)
                / n,
            )
        )
        g = np.exp(h * (symbols + a))
        mean = init * g**steps
        variance = (
            sigma**2
            * q
            * heat_integral(symbols, h)
            * np.sum(g[None, :] ** (2 * np.arange(steps)[:, None]), axis=0)
        )
        unsplit = sigma**2 * q * heat_integral(symbols + a, steps * h)
        powers = (sample - mean) ** 2
        means, power_means = sample.mean(axis=0), powers.mean(axis=0)
        means_se = sample.std(axis=0, ddof=1) / np.sqrt(count)
        power_se = powers.std(axis=0, ddof=1) / np.sqrt(count)
        mean_z, power_z = (means - mean) / means_se, (power_means - variance) / power_se
        mean_rse, power_rse = means_se / abs(means), power_se / power_means
        mean_p = 2 * norm.sf(abs(means - mean) * np.sqrt(count / variance))
        q_stat = powers.sum(axis=0) / variance
        power_p = 2 * np.minimum(chi2.cdf(q_stat, count), chi2.sf(q_stat, count))
        all_z.extend((mean_z, power_z))
        all_rse.extend((mean_rse, power_rse))
        all_p.extend((mean_p, power_p))
        print(f"a={a:g} key=781103 n={count} multiplier={multiplier:.9g}")
        for i, name in enumerate(names):
            print(
                f"{name}: mean={means[i]:.9g}/{mean[i]:.9g} "
                f"z={mean_z[i]:.6g} RSE={mean_rse[i]:.6g} p={mean_p[i]:.6g}; "
                f"power={power_means[i]:.9g}/{variance[i]:.9g} "
                f"z={power_z[i]:.6g} RSE={power_rse[i]:.6g} p={power_p[i]:.6g}; "
                f"unsplit={unsplit[i]:.9g} "
                f"measured gap={power_means[i] / unsplit[i] - 1:.7g} "
                f"chain gap={variance[i] / unsplit[i] - 1:.7g}"
            )
    max_z, max_rse, min_p = (
        np.max(abs(np.asarray(all_z))),
        np.max(all_rse),
        np.min(all_p),
    )
    finite = np.isfinite(np.asarray([max_z, max_rse, min_p, *multiplier_errors])).all()
    accurate = finite and max(multiplier_errors) <= ROUND_OFF and max_z <= cutoff
    enough = max_rse <= 0.04
    passed = accurate and min_p >= 0.01 / 28 and enough
    verdict = (
        "PASS"
        if passed
        else ("INCONCLUSIVE" if accurate and min_p >= 0.01 / 28 else "FAIL")
    )
    print(
        f"{verdict}: family=28; max |z|={max_z:.9g} (limit {cutoff:.9g}), "
        f"max RSE={max_rse:.9g}, min exact p={min_p:.9g} (limit {0.01 / 28:.9g})"
    )
    assert passed, verdict


def coupled_batch():
    n, end = 32, 0.5
    levels = (3, 4, 5, 6, 7)
    fine = lie(1, n, end / 2**11, sigma=0.15)
    block = lie(1, n, end / 2**7, sigma=0.15)
    coarse = tuple(lie(1, n, end / 2**j, sigma=0.15) for j in levels)
    initial = jnp.fft.rfft((0.3 + 0.4 * jnp.cos(EXTENT * jnp.arange(n) / n))[None])
    zero = jnp.zeros_like(initial)

    def path(key):
        def advance_block(carry, index):
            reference, states = carry

            def advance_fine(u, j):
                kick = fine.sample_increment(jax.random.fold_in(key, 16 * index + j))
                return fine.step_with_increment(u, kick), kick

            reference, small = jax.lax.scan(advance_fine, reference, jnp.arange(16))
            kick = fine.coarsen_increments(small)
            updated = []
            for level, model, (u, pending) in zip(levels, coarse, states, strict=True):
                combined = block.coarsen_increments(jnp.stack((pending, kick)))

                def advance(pair, model=model):
                    value, inc = pair
                    return model.step_with_increment(value, inc), zero

                updated.append(
                    jax.lax.cond(
                        (index + 1) % (2 ** (7 - level)) == 0,
                        advance,
                        lambda pair: pair,
                        (u, combined),
                    )
                )
            return (reference, tuple(updated)), None

        start = (initial, tuple((initial, zero) for _ in levels))
        (reference, states), _ = jax.lax.scan(advance_block, start, jnp.arange(128))
        error = jnp.fft.irfft(jnp.stack([u - reference for u, _ in states]), n=n)
        return (EXTENT / n) * jnp.sum(error**2, axis=(-2, -1))

    return jax.jit(jax.vmap(path))


def squared_errors(batch, seed, count):
    key = jax.random.key(seed)
    chunks = []
    for begin in range(0, count, BATCH):
        keys = jax.vmap(lambda i: jax.random.fold_in(key, i))(
            jnp.arange(begin, begin + BATCH)
        )
        chunks.append(np.asarray(batch(keys)))
    return np.concatenate(chunks)


def bootstrap(values, seed, count, statistic):
    key = jax.random.key(seed)
    chunks = []
    for begin in range(0, count, 32):
        indices = jax.random.randint(
            jax.random.fold_in(key, begin),
            (min(32, count - begin), len(values)),
            0,
            len(values),
        )
        chunks.append(statistic(values[np.asarray(indices)]))
    return np.concatenate(chunks)


@requires_x64
@pytest.mark.slow
def test_additive_lie_coupled_refinement_diagnostic():
    """Share diffusion increments on the registered ladder without an order gate."""
    batch = coupled_batch()
    pilot = squared_errors(batch, 781104, 1024)
    cv_draws = bootstrap(
        pilot, 781105, 2000, lambda v: v.std(axis=1, ddof=1) / v.mean(axis=1)
    )
    limits = np.quantile(cv_draws, 0.95, axis=0)
    desired = max(4096, math.ceil((limits.max() / (2 * 0.025)) ** 2))
    count = min(16384, math.ceil(desired / BATCH) * BATCH)
    errors = squared_errors(batch, 781106, count)
    rms = np.sqrt(errors.mean(axis=0))
    rse = errors.std(axis=0, ddof=1) / (2 * np.sqrt(count) * rms**2)
    log_h = np.log(0.5 * 2.0 ** -np.arange(3, 8))
    weights = (log_h - log_h.mean()) / np.sum((log_h - log_h.mean()) ** 2)
    slope = np.log(rms) @ weights
    draw = bootstrap(
        errors, 781107, 4000, lambda v: (0.5 * np.log(v.mean(axis=1))) @ weights
    )
    ci = np.quantile(draw, [0.005, 0.995])
    print("DIAGNOSTIC: keys 781104–781107; pilot=1024, CV boot=2000, slope boot=4000")
    print(
        f"pilot CV upper limits={limits.tolist()}, "
        f"desired={desired}, production={count}"
    )
    print(
        f"RMS={rms.tolist()}, RSE={rse.tolist()}, "
        f"slope={slope:.9g}, 99% CI={ci.tolist()}"
    )
    assert np.isfinite([*limits, *rms, *rse, slope, *ci]).all()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"reaction": jnp.sin}, "no reaction drift"),
        ({"reaction_flow": None}, "requires reaction_flow"),
        ({"first_order_coefficient": -0.1}, "first_order_coefficient=0"),
        ({"dealiasing_fraction": 0.5}, "dealiasing_fraction=None"),
        ({"noise_symmetry": "even"}, "noise_symmetry=None"),
        ({"boundary": "dirichlet"}, "periodic boundary"),
        ({"noise_type": "multiplicative"}, "requires additive noise"),
        ({"order": 2}, "requires order=1"),
    ],
)
def test_additive_lie_rejects_mixed_config(kwargs, message):
    with pytest.raises(ValueError, match=message):
        lie(1, 16, 1 / 16, **kwargs)


def test_additive_lie_rejects_three_dimensions():
    with pytest.raises(ValueError, match="only one or two dimensions"):
        lie(3, 16, 1 / 16)


def test_reaction_flow_requires_lie():
    with pytest.raises(ValueError, match="reaction_flow requires scheme='lie'"):
        spde.StochasticReactionDiffusion(
            1, EXTENT, 16, 1 / 16, reaction=jnp.sin, reaction_flow=cubic_flow
        )


@pytest.mark.skipif(jax.config.x64_enabled, reason="Float32 CI smoke.")
def test_float32_additive_lie_replay_and_coarsening():
    """Exercise raw Fourier shape, replay and the diffusion weights in float32."""
    n, h = 8, 1 / 16
    model = lie(1, n, h, sigma=0.2)
    x = jnp.arange(n, dtype=jnp.float32) * (EXTENT / n)
    start = jnp.fft.rfft((0.3 + 0.4 * jnp.cos(x))[None])
    key = jax.random.key(791201)
    keys = jax.random.split(key, 4)
    kicks = jax.jit(jax.vmap(model.sample_increment))(keys)
    advanced = jax.jit(lambda u, inc: model.step_with_increment(u, inc))(
        start, kicks[0]
    )
    keyed = jax.jit(lambda u, k: model.step_fourier(u, key=k))(start, keys[0])
    propagator = np.exp(-0.05 * h * squared_wavenumbers(1, n))
    oracle = propagator * np.fft.rfft(cubic_oracle(np.fft.irfft(np.asarray(start)), h))
    assert advanced.dtype == jnp.complex64
    assert normwise_error(advanced, oracle + np.asarray(kicks[0])) <= 2e-6
    assert normwise_error(advanced, keyed) <= 2e-6
    weighted = sum(propagator ** (3 - i) * k for i, k in enumerate(np.asarray(kicks)))
    combined = jax.jit(lambda inc: model.coarsen_increments(inc))(kicks)
    assert combined.dtype == jnp.complex64
    assert normwise_error(combined, weighted) <= 2e-6
