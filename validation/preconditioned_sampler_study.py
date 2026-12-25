"""Reproduce the I1–I4 gates and D1 of validation/preregistrations/issue-57.md."""

import argparse
import json
from itertools import product
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import quad_vec
from scipy.linalg import solve_discrete_lyapunov
from scipy.special import roots_hermitenorm
from scipy.stats import norm

import exponax_spde as spde

LENGTH = 2 * np.pi
DAMPING = 2.0
DIFFUSIVITY = 1.0
I3_ROOT = 57251225
D1_ROOT = 57251226


def build(n, h, drift, **options):
    settings = (
        dict(domain_extent=LENGTH, diffusivity=DIFFUSIVITY, damping=DAMPING, sigma=1.0)
        | options
    )
    return spde.experimental.PreconditionedSampler(
        n, drift=drift, step_size=h, **settings
    )


def modal_inverse(n, shift=0.0, fixed=False):
    """Eigenvalues of the inverse on the raw FFT coordinates."""
    k = 2 * np.pi * np.fft.rfftfreq(n, LENGTH / n)
    inverse = 1 / (DAMPING + DIFFUSIVITY * k**2 + shift)
    if fixed:
        inverse[0] = 0
    return inverse


def i1():
    cases = []
    for n, h, b, fixed in product(
        (16, 17), (1.0, 0.5, 0.125), (0.0, 0.5), (False, True)
    ):
        sampler = build(
            n, h, lambda u, b=b: -b * u, sigma=0.7, fixed_mean=0.3 if fixed else None
        )

        def transition(state, normal, sampler=sampler):
            return sampler.step_with_normals(state, normal)

        sample_map, state_map = jax.jacfwd(transition, argnums=(0, 1))(
            jnp.full((n,), 0.3 if fixed else 0.0), jnp.zeros(n)
        )
        sample_state, sample_noise = map(np.asarray, sample_map)
        state_state, state_noise = map(np.asarray, state_map)
        latent = solve_discrete_lyapunov(state_state, state_noise @ state_noise.T)
        actual = sample_state @ latent @ sample_state.T + sample_noise @ sample_noise.T
        # The grid inner product is dx times Euclidean. Thus each physical
        # coordinate has a factor 1/dx beyond the orthonormal-mode law.
        inverse = modal_inverse(n, shift=b, fixed=fixed)
        operator = np.fft.irfft(
            inverse[:, None] * np.fft.rfft(np.eye(n), axis=0), n=n, axis=0
        )
        expected = 0.7**2 * operator / (2 * LENGTH / n)
        error = float(np.max(np.abs(actual - expected)) / np.max(np.abs(expected)))
        cases.append(dict(n=n, h=h, slope=-b, fixed_mean=fixed, relative_error=error))
    return dict(
        passed=bool(all(case["relative_error"] <= 1e-11 for case in cases)), cases=cases
    )


def scalar_observables(x):
    return np.stack((x**2, np.cos(x), x**4), axis=-1)


def collocation(n, quadrature, h):
    """Interpolate on Chebyshev–Lobatto points and integrate the next step."""
    sampler = build(1, h, lambda u: 1.5 * jnp.sin(u), domain_extent=1.0)
    grid = 6 * np.cos(np.pi * np.arange(n) / (n - 1))
    normal, weight = roots_hermitenorm(quadrature)
    weight /= np.sqrt(2 * np.pi)

    def row(value):
        return jax.vmap(lambda z: sampler.step_with_normals(value[None], z[None]))(
            jnp.asarray(normal)
        )

    sample, state = map(np.asarray, jax.jit(jax.vmap(row))(jnp.asarray(grid)))
    barycentric = (-1.0) ** np.arange(n)
    barycentric[[0, -1]] *= 0.5
    transition = np.empty((n, n))
    for i, destinations in enumerate(state[..., 0]):
        # Extend test functions constantly outside the collocation interval.
        # This prevents polynomial extrapolation in remote quadrature tails.
        distance = np.clip(destinations, -6.0, 6.0)[:, None] - grid[None, :]
        exact = distance == 0
        factors = barycentric[None, :] / np.where(exact, 1.0, distance)
        interpolation = factors / factors.sum(axis=1, keepdims=True)
        interpolation[exact.any(axis=1)] = exact[exact.any(axis=1)]
        transition[i] = weight @ interpolation
    system = transition.T - np.eye(n)
    system[n // 2, :] = 1
    rhs = np.zeros(n)
    rhs[n // 2] = 1
    stationary = np.linalg.solve(system, rhs)
    processed = stationary @ (weight @ scalar_observables(sample[..., 0]))
    latent = stationary @ scalar_observables(grid)
    return np.stack((processed, latent))


def i2():
    def integrand(x):
        return np.r_[1, scalar_observables(x)] * np.exp(-2 * x**2 - 3 * np.cos(x))

    integral, _ = quad_vec(integrand, -np.inf, np.inf, epsabs=1e-13, epsrel=1e-13)
    target = integral[1:] / integral[0]
    h = (0.125, 0.0625, 0.03125)
    standard = np.array([collocation(220, 80, step) for step in h])
    refined = np.array([collocation(260, 100, step) for step in h])
    bias = (standard - target) / target
    orders = np.log2(np.abs(bias[:-1] / bias[1:]))
    shift = float(np.max(np.abs((standard[:, 0] - refined[:, 0]) / target)))
    smallest = float(np.min(np.abs(bias[:, 0])))
    passed = (
        np.all((orders[:, 0] >= 1.85) & (orders[:, 0] <= 2.15))
        and shift < smallest / 100
    )
    return dict(
        passed=bool(passed),
        widths=h,
        target=target.tolist(),
        biases=bias.tolist(),
        orders=orders.tolist(),
        refinement_shift=shift,
        smallest_bias=smallest,
    )


def observables(u, high_mode=False):
    n = u.shape[-1]
    square = jnp.abs(jnp.fft.rfft(u)) ** 2 * (LENGTH / n**2)
    columns = (square[..., 0], square[..., 1], jnp.mean(u**2, axis=-1))
    if high_mode:
        columns += (square[..., 16],)
    return jnp.stack(columns, axis=-1)


def batch_key(root, n, arm, batch):
    key = jax.random.key(root)
    for value in (n, arm, batch):
        key = jax.random.fold_in(key, value)
    return key


def stop_counts(total, batch):
    return (min(batch, total - first) for first in range(0, total, batch))


def importance_reference(n, root, *, count=4_000_000, high_mode=False):
    """Adapt the self-normalised sums and SE of the frozen #155 reference."""
    # Grid normals have covariance I. Multiplication by sqrt(P/(2 dx))
    # in the real FFT basis imposes the registered N(0,P/2) law.
    scale = jnp.sqrt(jnp.asarray(modal_inverse(n)) / (2 * LENGTH / n))

    @jax.jit
    def batch_sums(draws):
        u = jnp.fft.irfft(scale * jnp.fft.rfft(draws), n=n)
        obs = observables(u, high_mode)
        weight = jnp.exp(-0.5 * LENGTH * jnp.mean(jnp.cos(u), axis=1))
        weight2 = weight**2
        return (
            jnp.sum(weight),
            jnp.sum(weight2),
            weight @ obs,
            weight2 @ obs,
            weight2 @ (obs**2),
        )

    sums = None
    for batch, size in enumerate(stop_counts(count, 4096)):
        key = batch_key(root, n, 0, batch)
        draws = jax.random.normal(key, (size, n))
        values = tuple(map(np.asarray, batch_sums(draws)))
        sums = (
            values
            if sums is None
            else tuple(a + b for a, b in zip(sums, values, strict=True))
        )
    z1, z2, s1, s2, s3 = sums
    estimate = s1 / z1
    se = np.sqrt(np.maximum(0, s3 - 2 * estimate * s2 + estimate**2 * z2)) / z1
    return estimate, se, float(z1**2 / (z2 * count))


def terminal_chains(n, root, count=300_000):
    sampler = build(n, 0.5, lambda u: 0.25 * jnp.sin(u))

    @jax.jit
    def batch_sums(keys, noise_key):
        states = jax.vmap(sampler.initial)(keys)

        def step(i, pair):
            states, _ = pair
            normals = jax.random.normal(jax.random.fold_in(noise_key, i), states.shape)
            samples, states = jax.vmap(sampler.step_with_normals)(states, normals)
            return states, samples

        _, samples = jax.lax.fori_loop(0, 48, step, (states, states))
        values = observables(samples)
        return jnp.sum(values, axis=0), jnp.sum(values**2, axis=0)

    first, second = np.zeros(3), np.zeros(3)
    for batch, size in enumerate(stop_counts(count, 2048)):
        init, noise = jax.random.split(batch_key(root, n, 1, batch))
        a, b = map(np.asarray, batch_sums(jax.random.split(init, size), noise))
        first += a
        second += b
    estimate = first / count
    se = np.sqrt((second - count * estimate**2) / ((count - 1) * count))
    return estimate, se


def i3():
    critical = norm.isf(0.01 / 12)
    cases = []
    for n in (16, 32):
        reference, reference_se, ess = importance_reference(n, I3_ROOT)
        estimate, estimate_se = terminal_chains(n, I3_ROOT)
        bias = (estimate - reference) / reference
        se = np.hypot(
            estimate_se / reference, (estimate / reference) * (reference_se / reference)
        )
        low, high = bias - critical * se, bias + critical * se
        passed = (
            ess > 0.9
            and np.all(low >= -0.02)
            and np.all(high <= 0.02)
            and np.all(estimate_se / estimate <= 0.04)
            and np.all(reference_se / reference <= 0.04)
        )
        cases.append(
            dict(
                n=n,
                reference=reference.tolist(),
                reference_se=reference_se.tolist(),
                ess_fraction=ess,
                estimate=estimate.tolist(),
                estimate_se=estimate_se.tolist(),
                bias=bias.tolist(),
                relative_se=se.tolist(),
                lower=low.tolist(),
                upper=high.tolist(),
                passed=bool(passed),
            )
        )
    return dict(
        passed=all(row["passed"] for row in cases), critical=critical, cases=cases
    )


def i4():
    def drift(x):
        return 0.25 * jnp.sin(x)

    outcomes = {}
    for dtype in (jnp.float64, jnp.float32):
        sampler = build(16, 0.5, drift, fixed_mean=0.125)
        u = jnp.full((16,), 0.125, dtype=dtype)
        normals = jnp.reshape(jnp.linspace(-1, 1, 16 * 8, dtype=dtype), (8, 16))

        @jax.jit
        def replay(initial, draws, sampler=sampler):
            def step(state, normal):
                result, state = sampler.step_with_normals(state, normal)
                return state, result

            return jax.lax.scan(step, initial, draws)

        final, samples = replay(u, normals)
        intermediate, left = replay(u, normals[:3])
        continuation, right = replay(intermediate, normals[3:])

        def draw(u, k, sampler=sampler):
            return sampler.sample(u, k, 7, 2)

        batches, states = jax.jit(jax.vmap(draw))(
            jnp.stack((u, u)),
            jax.random.split(jax.random.key(D1_ROOT), 2),
        )
        outcomes[dtype.__name__] = bool(
            np.array_equal(final, continuation)
            and np.array_equal(samples, np.concatenate((left, right)))
            and batches.shape == (2, 3, 16)
            and states.shape == (2, 16)
            and batches.dtype == states.dtype == dtype
            and np.isfinite(batches).all()
            and np.max(np.abs(np.asarray(batches).mean(axis=-1) - 0.125))
            < 8 * np.finfo(dtype).eps
        )
    arguments = dict(
        num_points=16,
        domain_extent=LENGTH,
        drift=drift,
        step_size=0.5,
        diffusivity=1.0,
        damping=2.0,
        sigma=1.0,
    )
    for name, value in (
        ("num_points", 0),
        ("domain_extent", -1.0),
        ("step_size", np.inf),
        ("diffusivity", -1.0),
        ("damping", 0.0),
        ("sigma", -1.0),
        ("fixed_mean", np.nan),
        ("drift", None),
    ):
        try:
            spde.experimental.PreconditionedSampler(**(arguments | {name: value}))
        except ValueError as exc:
            outcomes[name] = bool(str(exc))
        else:
            outcomes[name] = False
    for name, invalid in (
        ("drift shape", lambda x: x[..., None]),
        ("drift dtype", lambda x: x.astype(jnp.float32)),
    ):
        try:
            build(16, 0.5, invalid).step_with_normals(jnp.zeros(16), jnp.zeros(16))
        except ValueError as exc:
            outcomes[name] = name in str(exc)
        else:
            outcomes[name] = False
    singleton = build(1, 0.5, drift, damping=0.0, fixed_mean=0.125)
    sample, state = singleton.step_with_normals(jnp.zeros(1), jnp.ones(1))
    outcomes["fixed unshifted singleton"] = bool(
        np.array_equal(sample, [0.125]) and np.array_equal(state, [0.125])
    )
    return dict(passed=all(outcomes.values()), cases=outcomes)


def autocorrelation(values):
    """Initial positive adjacent lag pairs, pooled across independent chains."""
    count = values.shape[0]
    centred = values - values.mean(axis=0)
    power = np.abs(np.fft.rfft(centred, n=2 * count, axis=0)) ** 2
    autocov = np.fft.irfft(power, n=2 * count, axis=0)[:count].mean(axis=1)
    autocov /= np.arange(count, 0, -1)[:, None]
    rho = autocov / autocov[0]
    pairs = rho[1:-1:2] + rho[2::2]
    active = np.logical_and.accumulate(pairs > 0, axis=0)
    return 1 + 2 * np.sum(np.where(active, pairs, 0), axis=0)


def d1():
    n, chains, burn, count = 64, 16, 2048, 8192

    def drift(u):
        return 0.25 * jnp.sin(u)

    reference, reference_se, ess = importance_reference(n, D1_ROOT, high_mode=True)
    rows = []
    for index, (scheme, h) in enumerate(
        (("Sampler", 0.5), ("ETDRK2", 0.5), ("ETDRK2", 0.125), ("ETDRK2", 0.03125))
    ):
        sampler = build(n, h, drift)
        if scheme == "Sampler":

            def advance(u, key, sampler=sampler):
                normals = jax.random.normal(key, u.shape)
                sample, state = jax.vmap(sampler.step_with_normals)(u, normals)
                return state, sample
        else:
            stepper = spde.StochasticReactionDiffusion(
                1,
                LENGTH,
                n,
                h,
                diffusivity=1.0,
                first_order_coefficient=-2.0,
                reaction=drift,
                sigma=1.0,
                noise_alpha=0.0,
                order=2,
                dealiasing_fraction=None,
            )

            def advance(u, key, stepper=stepper):
                state = jax.vmap(lambda v, k: stepper.step(v[None], key=k)[0])(
                    u, jax.random.split(key, chains)
                )
                return state, state

        @jax.jit
        def run(key, sampler=sampler, advance=advance):
            init, draw = jax.random.split(key)
            state = jax.vmap(sampler.initial)(jax.random.split(init, chains))
            state = jax.lax.fori_loop(
                0, burn, lambda i, u: advance(u, jax.random.fold_in(draw, i))[0], state
            )

            def step(u, i):
                next_state, sample = advance(u, jax.random.fold_in(draw, burn + i))
                return next_state, observables(sample, high_mode=True)

            return jax.lax.scan(step, state, jnp.arange(count))[1]

        run(batch_key(D1_ROOT, n, 1, index)).block_until_ready()
        start = perf_counter()
        data = np.asarray(run(batch_key(D1_ROOT, n, 2, index)).block_until_ready())
        seconds = perf_counter() - start
        integrated = autocorrelation(data)
        rows.append(
            dict(
                scheme=scheme,
                width=h,
                steps=count,
                burn_in=burn,
                chains=chains,
                integrated_autocorrelation=integrated.tolist(),
                relative_bias=(
                    (data.mean(axis=(0, 1)) - reference) / reference
                ).tolist(),
                seconds_per_effective_sample=(
                    seconds * integrated / (count * chains)
                ).tolist(),
            )
        )
    return dict(
        rows=rows,
        reference=reference.tolist(),
        reference_se=reference_se.tolist(),
        ess_fraction=ess,
        device=jax.default_backend(),
        precision="float64",
    )


def main():
    gates = {"I1": i1, "I2": i2, "I3": i3, "I4": i4, "D1": d1}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gates", choices=tuple(gates), nargs="+")
    args = parser.parse_args()
    if not jax.config.x64_enabled:
        parser.error("Set JAX_ENABLE_X64=1 for the registered runs.")
    for name in args.gates:
        outcome = gates[name]()
        print(json.dumps({"gate": name, **outcome}, allow_nan=False), flush=True)
        if outcome.get("passed") is False:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
