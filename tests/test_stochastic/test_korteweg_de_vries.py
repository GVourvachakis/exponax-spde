"""Registered Airy, Galilean and mean-mode gates for issue #132."""

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_block_linear import normwise, requires_x64

from exponax_spde import StochasticKortewegDeVries
from validation.korteweg_de_vries_study import (
    DAMPING,
    FINE,
    LENGTH,
    MEAN_AMPLITUDE,
    TIME,
    N,
    brownian_pairs,
    derivative_norm,
    deterministic_reference,
    independent_etdrk4_step,
    initial,
    l2_squared,
    mean_stepper,
    model,
    shifts,
    stock,
    symbol,
    translated,
    uniform_path,
)

AIRY_H = 1 / 16
AIRY_STEPS = 4
AIRY_POWER = 0.36
MODAL_LABELS = ("DC", "cos2", "sin2", "cos4", "sin4")


def _key(root, damping_index, path_index):
    return jax.random.fold_in(
        jax.random.fold_in(jax.random.key(root), damping_index), path_index
    )


@pytest.fixture(scope="module")
def reference_result():
    # Keep the deterministic prerequisite ahead of every registered draw,
    # even when CI selects or reorders individual tests.
    try:
        return deterministic_reference(), None
    except AssertionError as error:
        return None, error


@pytest.fixture(scope="module")
def verified_reference(reference_result):
    result, error = reference_result
    if error is not None:
        pytest.skip("K3 deterministic reference failed before sampling.")
    return result[0]


@pytest.mark.parametrize("damping_index", (0, 1))
@pytest.mark.usefixtures("verified_reference")
@requires_x64
def test_kdv_airy_rotation_and_replay(damping_index):
    """K1. The Airy symbol is -nu*k^2-zeta*k^4+i*a3*k^3."""
    damping = DAMPING[damping_index]
    fine = model(AIRY_H, convection=0, damping=damping)
    coarse = model(TIME, convection=0, damping=damping)
    deterministic = model(AIRY_H, convection=0, damping=damping, sigma=0)
    x = np.arange(N) * (LENGTH / N)
    start = jnp.asarray(
        np.fft.rfft((0.1 + 0.2 * np.cos(2 * x) + 0.15 * np.sin(4 * x))[None])
    )
    root = _key(132121101, damping_index, 0)
    keys = jax.vmap(lambda i: jax.random.fold_in(root, i))(jnp.arange(AIRY_STEPS))

    def keyed_path(stepper):
        def advance(u, key):
            result = stepper.step_fourier(u, key=key)
            return result, result

        return jax.jit(lambda u, ks: jax.lax.scan(advance, u, ks))

    _, trajectory = keyed_path(deterministic)(start, keys)
    generator = symbol(damping)
    one_error = normwise(trajectory[0], np.exp(AIRY_H * generator) * start, 1e-12)
    terminal_error = normwise(trajectory[-1], np.exp(TIME * generator) * start, 1e-12)
    kicks = jax.jit(jax.vmap(fine.sample_increment))(keys)
    first = fine.sample_increment(keys[0])
    np.testing.assert_array_equal(first, fine.sample_increment(keys[0]))
    np.testing.assert_array_equal(
        fine.step_fourier(start, key=keys[0]), fine.step_with_increment(start, first)
    )
    coarsened = jax.jit(lambda values: fine.coarsen_increments(values))(kicks)
    weights = np.exp(AIRY_H * np.arange(AIRY_STEPS - 1, -1, -1)[:, None] * generator)
    expected_kick = (weights[:, None, :] * np.asarray(kicks)).sum(axis=0)
    kick_error = normwise(coarsened, expected_kick, 1e-12)
    final_fine, _ = jax.lax.scan(
        lambda state, kick: (fine.step_with_increment(state, kick), None), start, kicks
    )
    final_coarse = jax.jit(lambda u, kick: coarse.step_with_increment(u, kick))(
        start, coarsened
    )
    final_error = normwise(final_coarse, final_fine, 1e-12)
    print(
        f"K1 damping={damping}: propagator {one_error:.12g}, {terminal_error:.12g}; "
        f"bitwise draw and replay; weighted kick {kick_error:.12g}; "
        f"terminal {final_error:.12g}."
    )


@requires_x64
def test_kdv_nonlinear_stock_parity():
    """K1. Stock real-symbol parity and independent complex-step agreement."""
    h, state = 1 / 64, initial()
    zero = jnp.zeros_like(state)

    def advance(dispersivity):
        solver = model(h, sigma=0, dispersivity=dispersivity)
        return jax.jit(lambda u: solver.step_with_increment(u, zero))(state)

    old = stock(h, dispersivity=0.0)
    expected = jax.jit(lambda u: old.step_fourier(u))(state)
    assert np.asarray(advance(0.0)).tobytes() == np.asarray(expected).tobytes()
    error = normwise(advance(0.25), independent_etdrk4_step(h), 1e-12)
    print(f"K1 real-symbol stock parity: bitwise; complex NumPy oracle: {error:.12g}.")


@pytest.mark.parametrize("damping_index", (0, 1))
@pytest.mark.usefixtures("verified_reference")
@requires_x64
def test_kdv_airy_covariance(damping_index):
    """K2. Each real coordinate has q times the integrated squared damping.

    Rotation is orthogonal. Raw rFFT interior components scale by
    sqrt(2L)/N, and the single DC coordinate scales by sqrt(L)/N.
    """
    damping = DAMPING[damping_index]
    solver = model(AIRY_H, convection=0, damping=damping)

    def terminal(path_key):
        def advance(n, state):
            return solver.step_fourier(state, key=jax.random.fold_in(path_key, n))

        result = jax.lax.fori_loop(0, AIRY_STEPS, advance, jnp.zeros_like(initial()))[0]
        return (
            np.sqrt(LENGTH)
            / N
            * jnp.stack(
                (
                    result[0].real,
                    np.sqrt(2) * result[2].real,
                    -np.sqrt(2) * result[2].imag,
                    np.sqrt(2) * result[4].real,
                    -np.sqrt(2) * result[4].imag,
                )
            )
        )

    batch = jax.jit(jax.vmap(terminal))
    base = jax.random.fold_in(jax.random.key(132121102), damping_index)
    samples = np.concatenate(
        [
            np.asarray(
                batch(
                    jax.vmap(lambda i: jax.random.fold_in(base, i))(
                        jnp.arange(start, start + 128)
                    )
                )
            )
            for start in range(0, 4096, 128)
        ]
    )
    damping_rates = -symbol(damping)[[0, 2, 2, 4, 4]].real
    z = -2 * TIME * damping_rates
    phi = np.ones_like(z)
    np.divide(np.expm1(z), z, out=phi, where=z != 0)
    targets = AIRY_POWER * TIME * phi
    squares = samples**2
    means = squares.mean(axis=0)
    ses = squares.std(axis=0, ddof=1) / np.sqrt(len(samples))
    scores = (means - targets) / ses
    rse = ses / means
    for label, target, estimate, se, score, relative in zip(
        MODAL_LABELS, targets, means, ses, scores, rse, strict=True
    ):
        print(
            f"K2 damping={damping} {label}: target={target:.12g}, "
            f"estimate={estimate:.12g}, SE={se:.12g}, z={score:.12g}, "
            f"RSE={relative:.12g}."
        )
    cross = np.cov(samples, rowvar=False)[np.triu_indices(5, 1)]
    print(f"K2 centred cross-covariances (upper triangle): {cross.tolist()}.")
    assert np.all(np.abs(scores) <= 3.29)
    assert np.all(rse <= 0.04)


@requires_x64
def test_kdv_deterministic_reference(reference_result):
    """K3 prerequisite. Both deterministic agreement checks precede any sampling."""
    result, error = reference_result
    if error is not None:
        print(str(error))
        raise error
    _, differences = result
    print(f"K3 corrected reference (ladder, DOP853): {differences.tolist()}.")


@requires_x64
def test_kdv_wadati_path_and_mean(verified_reference):
    """K3–K4. Shift by the integrated Brownian mean and preserve DC exactly in law."""
    centered = verified_reference
    d_norm = float(derivative_norm(centered))
    solver = mean_stepper(FINE)
    root = jax.random.key(132121103)
    update = jax.jit(lambda dw: uniform_path(solver, dw, record_mean=True))
    for n in range(4):
        key = jax.random.fold_in(root, n)
        dw, integral = brownian_pairs(key, FINE)
        result, dc = update(dw)
        left, missing = shifts(dw, integral, FINE)
        mean = MEAN_AMPLITUDE * dw.sum()
        left_error = float(
            jnp.sqrt(l2_squared(result - translated(centered, left, mean)))
        )
        exact_error = float(
            jnp.sqrt(l2_squared(result - translated(centered, left + missing, mean)))
        )
        bound = abs(float(missing)) * d_norm + 2e-8
        dc_error = normwise(dc, N * MEAN_AMPLITUDE * np.cumsum(np.asarray(dw)), 1e-12)
        print(
            f"K3 path {n}: left error={left_error:.12g}, "
            f"Wadati error={exact_error:.12g}, allowance={bound:.12g}; "
            f"K4 DC history={dc_error:.12g}."
        )
        assert left_error <= 2e-8 and exact_error <= bound

    state = initial().at[0, 0].set(N * 0.2)
    reference = model(1 / FINE, sigma=0)
    deterministic = jax.jit(
        lambda u: reference.step_with_increment(u, jnp.zeros_like(u))
    )(state)
    assert deterministic[0, 0] == state[0, 0]
    dc_disabled = mean_stepper(FINE, mean_noise=False)
    key = jax.random.fold_in(jax.random.fold_in(root, 0), 0)
    assert jax.jit(lambda subkey: dc_disabled.sample_increment(subkey))(key)[0, 0] == 0
    print("K4 deterministic mean unchanged and mean-disabled DC kick zero.")


@pytest.mark.parametrize("n", (33, 64, 128))
def test_kdv_default_mask_has_alias_free_retained_products(n):
    solver = StochasticKortewegDeVries(1, LENGTH, n, 1 / 64, sigma=0)
    assert solver.dealiasing_fraction == 2 / 3
    derivative = ex.spectral.build_derivative_operator(1, LENGTH, n)
    flux = ex.nonlin_fun.ConvectionNonlinearFun(
        1,
        n,
        derivative_operator=derivative,
        dealiasing_fraction=solver.dealiasing_fraction,
        scale=1.5,
        single_channel=True,
        conservative=True,
    )
    retained = np.flatnonzero(np.asarray(flux.dealias(jnp.ones_like(derivative)))[0])
    k = int(retained[-1])
    assert k == (2 * (n // 2)) // 3 - 1
    assert 3 * k < n
    print(f"N={n}, retained K={k}, 3K={3 * k} < N.")
