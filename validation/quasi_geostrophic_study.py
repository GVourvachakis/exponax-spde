"""Independent signed-mode references for the preregistered β-plane study."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

from exponax_spde import StochasticQuasiGeostrophic

LENGTH = 2 * np.pi
POINTS = 25
KEPT = 5
DEFORMATIONS = (0, 4)
BETA = 3.0
DRAG = 1 / 8
DIFFUSIVITY = 1 / 64
MODES = ((1, 0), (0, 2), (2, 1))


def initial_field():
    x = jnp.arange(POINTS) * (LENGTH / POINTS)
    return (
        0.4 * jnp.cos(x[:, None])
        + 0.2 * jnp.sin(2 * x[None, :])
        + 0.3 * jnp.cos(2 * x[:, None] + x[None, :])
    )[None]


def registered_stepper(h, deformation, **options):
    parameters = dict(
        beta=BETA,
        linear_drag=DRAG,
        diffusivity=DIFFUSIVITY,
        convection_scale=1.0,
        dealiasing_fraction=0.5,
        sigma=0.0,
    )
    return StochasticQuasiGeostrophic(
        2,
        LENGTH,
        POINTS,
        h,
        deformation_parameter=deformation,
        **(parameters | options),
    )


def signed_galerkin(deformation):
    """Assemble non-circular convolution on the full retained square."""
    band = np.arange(-KEPT, KEPT + 1)
    modes = np.stack(np.meshgrid(band, band, indexing="ij"), axis=-1).reshape(-1, 2)
    positions = {tuple(mode): i for i, mode in enumerate(modes)}
    ell, m, k = map(
        np.asarray,
        zip(
            *[
                (i, j, positions[tuple(left + right)])
                for i, left in enumerate(modes)
                for j, right in enumerate(modes)
                if tuple(left + right) in positions
                and np.any(left)
                and np.any(left + right)
            ],
            strict=True,
        ),
    )
    square = (modes**2).sum(axis=1)
    inverse = np.divide(
        1,
        square + deformation,
        out=np.zeros_like(square, dtype=float),
        where=square > 0,
    )
    cross = modes[ell, 0] * modes[m, 1] - modes[ell, 1] * modes[m, 0]
    factors = -cross * inverse[ell]
    rossby = 1j * BETA * modes[:, 0] * inverse

    def jacobian(state):
        values = np.zeros_like(state)
        np.add.at(values, k, factors * state[ell] * state[m])
        return values

    start = np.zeros(len(modes), dtype=complex)
    for (x, y), value in zip(MODES, (0.2, -0.1j, 0.15), strict=True):
        start[positions[x, y]] = value
        start[positions[-x, -y]] = value.conjugate()
    return modes, start, square, rossby, jacobian


def raw_rfft(modes, state):
    keep = modes[:, 1] >= 0
    raw = np.zeros((1, POINTS, POINTS // 2 + 1), dtype=complex)
    x, y = modes[keep].T
    raw[0, x % POINTS, y] = POINTS**2 * state[keep]
    return raw


def registered_order_result(deformation):
    """Compute Q5 before any key is constructed."""
    modes, start, square, rossby, jacobian = signed_galerkin(deformation)
    generator = rossby - DRAG - DIFFUSIVITY * square

    def rhs(_, state):
        return generator * state + jacobian(state)

    references = []
    for rtol, atol in ((3e-14, 1e-16), (2.3e-14, 2e-17)):
        solution = solve_ivp(
            rhs, (0, 0.5), start, method="DOP853", rtol=rtol, atol=atol
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        references.append(raw_rfft(modes, solution.y[:, -1]))
    reference, tighter = references
    scale = np.max(np.abs(reference))
    initial = jnp.fft.rfft2(initial_field())
    zero = jnp.zeros_like(initial)
    errors = []
    for denominator in (8, 16, 32, 64):
        solver = registered_stepper(1 / denominator, deformation)

        def solve(state, solver=solver, steps=denominator // 2):
            return jax.lax.fori_loop(
                0, steps, lambda _, u: solver.step_with_increment(u, zero), state
            )

        terminal = np.asarray(jax.jit(solve)(initial))
        errors.append(float(np.max(np.abs(terminal - reference)) / scale))
    rates = np.log2(np.asarray(errors[:-1]) / errors[1:])
    shift = float(np.max(np.abs(reference - tighter)) / scale)
    return errors, rates, shift
