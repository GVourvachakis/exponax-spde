"""Registered S1–S7 inputs and independent Fourier collocation references."""

import argparse
import json
from functools import partial
from itertools import product
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from exponax import fft, ifft
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_lyapunov, solve_discrete_lyapunov
from scipy.optimize import brentq

import exponax_spde as spde

F, Q, EPSILON = 1.4, 0.002, 0.05
N, LENGTH = 384, 15
DIFFUSION = (1.0, 0.6)
FINE_STEPS = (800, 1600, 3200)
STEPS = (10, 20, 25, 50, 100, 200, 400, *FINE_STEPS)


def reaction(y, epsilon, f, q, phi=0):
    u, v = y
    return np.stack(((u - u**2 - (f * v + phi) * (u - q) / (u + q)) / epsilon, u - v))


def equilibrium(f, q):
    return brentq(lambda x: reaction((x, x), 1, f, q)[0], q, 1, xtol=1e-16)


def initial():
    s = equilibrium(F, Q)
    x = np.arange(N) * (LENGTH / N)
    return np.stack((s + 0.8 * np.exp(-((x - 7.5) ** 4)), np.full(N, s)))


def jacobian(u, v, epsilon, f, q):
    du = (1 - 2 * u - 2 * q * f * v / (u + q) ** 2) / epsilon
    dv = -f * (u - q) / (epsilon * (u + q))
    return np.array([[du, dv], [np.ones_like(u), -np.ones_like(u)]])


def reaction_tangent(s, tau, epsilon, f, q):
    """Differentiate one substep by hand at the equilibrium, where rates balance."""

    def alpha(z):
        return (180 + 60 * z + 11 * z**2 + z**3) / (360 + 60 * z + 12 * z**2 + z**3)

    g = f * s / (s + q)
    loss = (s + g) / epsilon
    dp = np.array([1 - q * g / (s + q), q * f / (s + q)]) / epsilon
    dr = np.array([1 - g / (s + q), f / (s + q)]) / epsilon
    du, dv = np.eye(2)
    # The net rates vanish at the equilibrium, so weights need no derivative.
    z, a, b = tau * loss, alpha(tau * loss), alpha(tau)
    first_u = du + tau * (dp - s * dr - loss * du) / (1 + a * z)
    first_v = dv + tau * (du - dv) / (1 + b * tau)
    first = np.stack((first_u, first_v))
    mean_dr = (dr + dr @ first) / 2
    mean_dp = a * dp @ first + (1 - a) * dp
    return np.stack(
        (
            du + tau * (mean_dp - s * mean_dr - loss * du) / (1 + a * z),
            dv + tau * (b * first_u + (1 - b) * du - dv) / (1 + b * tau),
        )
    )


def radau(epsilon, duration, rtol):
    """The dense exact Jacobian independently differentiates the collocation ODE."""
    k2 = (2 * np.pi * np.fft.rfftfreq(N, LENGTH / N)) ** 2
    laplace = np.fft.irfft(-k2[:, None] * np.fft.rfft(np.eye(N), axis=0), n=N, axis=0)
    diffusion = np.asarray(DIFFUSION)[:, None]

    def rhs(_, state):
        y = state.reshape(2, N)
        diffusion_term = np.fft.irfft(-diffusion * k2 * np.fft.rfft(y), n=N)
        return (reaction(y, epsilon, F, Q) + diffusion_term).ravel()

    def jac(_, state):
        du, dv = jacobian(*state.reshape(2, N), epsilon, F, Q)
        return np.block(
            [
                [DIFFUSION[0] * laplace + np.diag(du[0]), np.diag(du[1])],
                [np.eye(N), DIFFUSION[1] * laplace - np.eye(N)],
            ]
        )

    result = solve_ivp(
        rhs,
        (0, duration),
        initial().ravel(),
        method="Radau",
        jac=jac,
        rtol=rtol,
        atol=1e-12,
        t_eval=[duration],
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.y[:, -1].reshape(2, N)


def terminal(stepper, state, steps, *, timing=False):
    initial_hat = fft(jnp.asarray(state), num_spatial_dims=1)
    kick = jnp.zeros_like(initial_hat)

    @jax.jit
    def run(u):
        out = jax.lax.fori_loop(
            0, steps, lambda _, x: stepper.step_with_increment(x, kick), u
        )
        return ifft(out, num_spatial_dims=1, num_points=stepper.num_points)

    terminal_state = np.asarray(run(initial_hat))
    if not timing:
        return terminal_state
    times = []
    for _ in range(7):
        start = perf_counter()
        run(initial_hat).block_until_ready()
        times.append(perf_counter() - start)
    return terminal_state, float(np.median(times)) / steps


def max_relative(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def orders(errors):
    return np.log2(np.asarray(errors[:-1]) / errors[1:]).tolist()


def second_order(values):
    return all(1.9 <= p <= 2.1 for p in values)


def s1():
    from exponax_spde.stepper._oregonator import _reaction_substep

    rows = []

    def fun(_, y):
        return reaction(y, EPSILON, F, Q)

    for y0, duration in (((0.8, 0.01), 0.2), ((0.1, 0.05), 0.05)):
        references = [
            solve_ivp(
                fun,
                (0, duration),
                y0,
                method="DOP853",
                rtol=tol,
                atol=1e-15,
                t_eval=[duration],
            ).y[:, -1]
            for tol in (1e-13, 3e-14)
        ]
        errors = []
        for count in (160, 320, 640, 1280):
            tau = duration / count

            def integrate(u, *, count=count, tau=tau):
                return jax.lax.fori_loop(
                    0,
                    count,
                    lambda _, y: _reaction_substep(y, tau, EPSILON, F, Q, 0),
                    u,
                )

            estimate = np.asarray(jax.jit(integrate)(jnp.array(y0)))
            errors.append(float(np.max(np.abs(estimate - references[0]))))
        shift = float(np.max(np.abs(references[0] - references[1])))
        slopes = orders(errors)
        rows.append(
            dict(
                initial=y0,
                errors=errors,
                orders=slopes,
                shift=shift,
                passed=shift < 0.01 * min(errors) and second_order(slopes),
            )
        )
    return dict(passed=all(row["passed"] for row in rows), cases=rows)


def s2():
    f, n = 2.5, 33
    s = equilibrium(f, Q)
    jq = jacobian(s, s, EPSILON, f, Q)
    rows = []
    for diffusion, k in product(((1.0, 1.0), DIFFUSION), (1, 2, 5)):
        decay = k * k * np.asarray(diffusion)
        continuous = solve_continuous_lyapunov(jq - np.diag(decay), -np.eye(2))
        errors, matrix_errors = [], []
        for h in (0.005, 0.0025, 0.00125, 0.000625):
            model = spde.StochasticOregonator(
                1,
                2 * np.pi,
                n,
                h,
                scheme="strang",
                reaction_substeps=4,
                epsilon=EPSILON,
                f=f,
                q=Q,
                diffusivity=diffusion,
                sigma=(1.0, 1.0),
                noise_alpha=0,
            )
            state = jnp.zeros((2, n // 2 + 1), dtype=complex).at[:, 0].set(n * s)
            kick = jnp.zeros_like(state)

            def response(mode, impulse, *, model=model, state=state, kick=kick, k=k):
                y = model.step_with_increment(
                    state.at[:, k].set(mode), kick.at[:, k].set(impulse)
                )
                return y[:, k].real

            matrix, output_kick = map(
                np.asarray,
                jax.jit(jax.jacfwd(response, (0, 1)))(jnp.zeros(2), jnp.zeros(2)),
            )
            substep = reaction_tangent(s, h / 8, EPSILON, f, Q)
            expected_kick = np.linalg.matrix_power(substep, 4)
            expected_matrix = (
                expected_kick @ np.diag(np.exp(-h * decay)) @ expected_kick
            )
            matrix_errors.append(
                max(
                    max_relative(matrix, expected_matrix),
                    max_relative(output_kick, expected_kick),
                )
            )
            qh = np.diag(-np.expm1(-2 * h * decay) / (2 * decay))
            fitted = solve_discrete_lyapunov(matrix, output_kick @ qh @ output_kick.T)
            errors.append(max_relative(fitted, continuous))
        slopes = orders(errors)
        rows.append(
            dict(
                diffusion=diffusion,
                mode=k,
                matrix_error=max(matrix_errors),
                errors=errors,
                orders=slopes,
                passed=max(matrix_errors) <= 1e-11 and second_order(slopes),
            )
        )
    return dict(passed=all(row["passed"] for row in rows), cases=rows)


def wave_model(epsilon, dt, *, scheme="strang", order=2):
    return spde.StochasticOregonator(
        1,
        LENGTH,
        N,
        dt,
        epsilon=epsilon,
        f=F,
        q=Q,
        diffusivity=DIFFUSION,
        sigma=(0.0, 0.0),
        scheme=scheme,
        order=order,
        dealiasing_fraction=None,
    )


def wave_error(duration, nsteps, epsilon, reference, **options):
    output = terminal(
        wave_model(epsilon, duration / nsteps, **options), initial(), nsteps
    )
    return (
        float(np.max(np.abs(output - reference))) if np.isfinite(output).all() else None
    )


def s3(reference, control):
    values = {steps: wave_error(1.0, steps, EPSILON, reference) for steps in STEPS}
    errors = [values[steps] for steps in FINE_STEPS]
    slopes = orders(errors) if all(error is not None for error in errors) else []
    shift = float(np.max(np.abs(reference - control)))
    all_orders = {}
    for previous, current in zip(STEPS[:-1], STEPS[1:], strict=True):
        before, after = values[previous], values[current]
        all_orders[f"{previous} to {current}"] = (
            float(np.log(before / after) / np.log(current / previous))
            if before is not None and after is not None
            else None
        )
    return dict(
        passed=bool(slopes) and second_order(slopes) and shift < 0.01 * min(errors),
        errors=values,
        adjacent_orders=all_orders,
        shift=shift,
    )


def s4(reference, secondary):
    rows = []
    for epsilon, duration, ref, fail, stable, split in (
        (0.05, 1.0, reference, 400, 800, 50),
        (0.02, 0.5, secondary, 400, 800, 50),
    ):
        kwargs = dict(scheme="etdrk", order=4)
        fails = wave_error(duration, fail, epsilon, ref, **kwargs)
        finite = wave_error(duration, stable, epsilon, ref, **kwargs)
        error = wave_error(duration, split, epsilon, ref)
        rows.append(
            dict(
                epsilon=epsilon,
                etdrk_coarse=fails,
                etdrk_fine=finite,
                split_error=error,
                passed=fails is None
                and finite is not None
                and error is not None
                and error <= 0.02,
            )
        )
    return dict(passed=all(row["passed"] for row in rows), cases=rows)


def s5():
    from exponax_spde.stepper._oregonator import _reaction_substep

    u, v, f, epsilon = map(
        jnp.asarray,
        np.array(
            list(
                product(
                    (0.05, 0.3, 0.5, 0.8, 1),
                    (0.001, 0.01, 0.1, 0.2, 0.3),
                    (0.8, 1.4, 2, 2.5),
                    (0.01, 0.05),
                )
            )
        ).T,
    )
    rows = []
    for q, ratio, default in product(
        (0.0002, 0.0008, 0.002, 0.01), (0.1, 0.4, 1, 4), (True, False)
    ):
        m = max(4, int(np.ceil(16 * ratio))) if default else 1
        total = round(120 / ratio) * m
        tau = ratio * epsilon / (2 * m)

        def run(state, *, tau=tau, q=q, total=total):
            def step(_, carry):
                y, minimum = carry
                y = _reaction_substep(y, tau, epsilon, f, q, 0)
                return y, jnp.minimum(minimum, jnp.min(y[0]) / q)

            return jax.lax.fori_loop(0, total, step, (state, jnp.inf))[1]

        minimum = float(jax.jit(run)(jnp.stack((u, v))))
        rows.append(
            dict(
                q=q,
                ratio=ratio,
                substeps=m,
                minimum=minimum if np.isfinite(minimum) else None,
                passed=bool(np.isfinite(minimum) and minimum > 0),
            )
        )
    return dict(passed=all(row["passed"] for row in rows), cases=rows)


def s6():
    n, h, length = 16, 0.002, 2 * np.pi
    options = dict(
        scheme="strang",
        diffusivity=(1, 0),
        sigma=(1, 0.7),
        noise_alpha=1,
        mean_noise=True,
    )
    model = spde.StochasticOregonator(1, length, n, h, **options)
    double = spde.StochasticOregonator(1, length, n, 2 * h, **options)
    key = jax.random.key(192)
    initial_state = jnp.full((2, n), 0.6)
    kick = model.sample_increment(key)
    replayed = ifft(
        model.step_with_increment(fft(initial_state, num_spatial_dims=1), kick),
        num_spatial_dims=1,
        num_points=n,
    )
    replay_error = max_relative(
        np.asarray(model.step(initial_state, key=key)), np.asarray(replayed)
    )

    def factors(draws):
        with patch("jax.random.normal", side_effect=tuple(draws)):
            first = model.sample_increment(key)
            if len(draws) == 1:
                return first
            second = model.sample_increment(key)
            return model.coarsen_increments(jnp.stack((first, second)))

    def law(function, count):
        def as_real(z):
            value = function(z)
            return jnp.stack((value.real, value.imag))

        derivative = np.asarray(jax.jacfwd(as_real)(jnp.zeros((count, 2, n))))
        coordinates = derivative.reshape(2 * 2 * (n // 2 + 1), -1)
        # Raw FFT variance is n for grid white noise. The L2 modal variance
        # is dx/n times the raw value. A non-boundary mode has half its
        # power in each coordinate, with no imaginary DC or Nyquist part.
        return (length / n**2) * coordinates @ coordinates.T

    k2 = (2 * np.pi * np.arange(n // 2 + 1) / length) ** 2
    decay = np.asarray(options["diffusivity"])[:, None] * k2
    expected = []
    coordinate_share = np.full((2, 1, n // 2 + 1), 0.5)
    coordinate_share[0, 0, [0, -1]] = 1
    coordinate_share[1, 0, [0, -1]] = 0
    for width in (h, 2 * h):
        scale = np.full_like(decay, width)
        np.divide(-np.expm1(-2 * width * decay), 2 * decay, out=scale, where=decay != 0)
        power = np.asarray(options["sigma"])[:, None] ** 2 * scale / (1 + k2)
        expected.append(np.diag((coordinate_share * power).ravel()))

    def joined(draws):
        return factors(draws)

    def single(draws):
        with patch("jax.random.normal", return_value=draws[0]):
            return model.sample_increment(key)

    def coarse(draws):
        with patch("jax.random.normal", return_value=draws[0]):
            return double.sample_increment(key)

    deviations = [
        max_relative(law(single, 1), expected[0]),
        max_relative(law(joined, 2), expected[1]),
        max_relative(law(coarse, 1), expected[1]),
    ]
    return dict(
        passed=all(
            np.isfinite(value) and value <= 1e-12
            for value in (replay_error, *deviations)
        ),
        replay=replay_error,
        covariance=deviations,
    )


def s7():
    key = jax.random.key(193)

    def build(h, **opts):
        return spde.StochasticOregonator(1, 2 * np.pi, 16, h, scheme="strang", **opts)

    model = build(0.001)
    initial_state = jnp.full((2, 16), model.equilibrium[0])
    invalid = initial_state.at[0, 0].set(-0.002)
    direct = jax.jit(lambda u: model.step(u, key=key))
    batch = jax.jit(jax.vmap(lambda u, k: model.step(u, key=k)))
    grad = jax.jit(jax.grad(lambda u: jnp.sum(model.step(u, key=key))))
    cases = dict(
        jit=np.isfinite(np.asarray(direct(initial_state))).all(),
        vmap=np.isfinite(
            np.asarray(batch(jnp.stack((initial_state,) * 2), jax.random.split(key, 2)))
        ).all(),
        grad=np.isfinite(np.asarray(grad(initial_state))).all(),
        pole_jit=np.isnan(np.asarray(direct(invalid))).all(),
        pole_vmap=np.isnan(
            np.asarray(batch(jnp.stack((invalid,) * 2), jax.random.split(key, 2)))
        ).all(),
    )
    kicked = fft(initial_state, num_spatial_dims=1)
    bad_kick = jnp.zeros_like(kicked).at[0, 0].set(-16 * (model.equilibrium[0] + 0.003))
    bad_terminal = jax.jit(lambda u, kick: model.step_with_increment(u, kick))(
        kicked, bad_kick
    )
    cases["pole_after_kick"] = np.isnan(np.asarray(bad_terminal)).all()
    traced = jax.jit(
        lambda h, eps, q: build(h, epsilon=eps, q=q, reaction_substeps=4).step(
            initial_state, key=key
        )
    )
    cases["explicit_count_accepts_traced_parameters"] = np.isfinite(
        np.asarray(traced(0.001, 0.05, 0.002))
    ).all()
    rejections = {
        "light": lambda: model.step_with_light(initial_state, jnp.zeros(16), key=key),
        "order": lambda: build(0.001, order=4),
        "dealiasing_fraction": lambda: build(0.001, dealiasing_fraction=2 / 3),
        "reaction_substeps": lambda: build(0.001, reaction_substeps=0),
        "concrete": lambda: jax.jit(
            lambda eps: build(0.001, epsilon=eps).step(initial_state, key=key)
        )(0.05),
    }
    for name, reject in rejections.items():
        try:
            reject()
        except ValueError as exc:
            cases[name] = name in str(exc)
        else:
            cases[name] = False
    estimators = {
        "ensemble": lambda: spde.stochastic_ensemble_rollout(model, 2, 2)(
            initial_state, key
        ),
        "spectrum": lambda: spde.stochastic_structure_factor(model, 2, 2)(
            initial_state, key
        ),
    } | {
        f"Richardson {coupled}": partial(
            spde.richardson_weak_extrapolation,
            build(0.002),
            model,
            initial_state,
            1,
            key,
            num_samples=2,
            coupled=coupled,
        )
        for coupled in (False, True)
    }
    estimators["MLMC"] = lambda: spde.experimental.mlmc(
        lambda h: build(h, sigma=(0, 0)),
        lambda _key: initial_state,
        jnp.mean,
        t_final=0.002,
        h0=0.002,
        target_rmse=0.1,
        key=key,
        coarsest_level=0,
        finest_level=1,
        pilot_paths=8,
        batch=4,
    )
    for name, estimate in estimators.items():
        try:
            cases[name] = all(
                np.isfinite(np.asarray(value)).all()
                for value in jax.tree.leaves(estimate())
            )
        except ValueError as exc:
            cases[name] = "scope" in str(exc)
    return dict(
        passed=bool(all(cases.values())), cases={n: bool(v) for n, v in cases.items()}
    )


def d1(reference):
    rows = []
    for name, opts in (
        ("ETDRK2", dict(scheme="etdrk", order=2)),
        ("ETDRK4", dict(scheme="etdrk", order=4)),
        ("Strang", dict(scheme="strang")),
    ):
        for steps in (50, 200, 800, 1600, 3200):
            h = 1 / steps
            model = wave_model(EPSILON, h, **opts)
            output, seconds = terminal(model, initial(), steps, timing=True)
            error = (
                float(np.max(np.abs(output - reference)))
                if np.isfinite(output).all()
                else None
            )
            rows.append(
                dict(
                    scheme=name,
                    dt=h,
                    error=error,
                    seconds_per_step=seconds,
                    seconds_per_unit=seconds / h,
                )
            )
    return dict(
        rows=rows, device=jax.devices()[0].platform, precision=output.dtype.name
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument(
        "gates",
        nargs="+",
        choices=("S1", "S2", "S3", "S4", "S4-float32", "S5", "S6", "S7", "D1"),
    )
    args = parser.parse_args()
    precision = "float64" if jax.config.x64_enabled else "float32"
    for gate in args.gates:
        expected = "float32" if gate == "S4-float32" else "float64"
        if precision != expected:
            parser.error(f"{gate} requires {expected}. Set JAX_ENABLE_X64 accordingly.")
    function = {"S1": s1, "S2": s2, "S5": s5, "S6": s6, "S7": s7}
    for gate in args.gates:
        if gate in function:
            result = function[gate]()
        else:
            with np.load(args.references, allow_pickle=False) as refs:
                if gate == "S3":
                    result = s3(refs["main"], refs["control"])
                elif gate == "S4":
                    result = s4(refs["main"], refs["secondary"])
                elif gate == "S4-float32":
                    output = terminal(wave_model(EPSILON, 0.02), initial(), 50)
                    error = float(np.max(np.abs(output - refs["main"])))
                    result = dict(
                        passed=bool(output.dtype == np.float32 and error <= 0.02),
                        error=error if np.isfinite(error) else None,
                        precision=output.dtype.name,
                    )
                else:
                    result = d1(refs["main"])
        print(json.dumps({"gate": gate, **result}), flush=True)
        if result.get("passed") is False:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
