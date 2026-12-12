"""Registered small-matrix and conjugacy gates for the internal block path."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

from exponax_spde.stepper._block_linear import (
    _exponential,
    _kick_covariance,
    _kick_factor,
    _phi,
    _roll_blocks,
)
from exponax_spde.stepper._block_reaction_diffusion import _BlockReactionDiffusion

requires_x64 = pytest.mark.skipif(not jax.config.x64_enabled, reason="Float64 gate.")
LENGTH = 2 * np.pi


def normwise(actual, expected, tolerance):
    expected = np.asarray(expected)
    scale = np.max(np.abs(expected))
    error = np.max(np.abs(np.asarray(actual) - expected))
    assert error <= tolerance * scale, (error, scale)
    return error / scale if scale else error


def blocks():
    rng = np.random.default_rng(950001)
    random = 0.4 * (
        rng.standard_normal((12, 2, 2)) + 1j * rng.standard_normal((12, 2, 2))
    ) - 0.5 * np.eye(2)
    jordan = np.array([[-0.5 + 0.2j, 0.75 - 0.2j], [0, -0.5 + 0.2j]])
    close = jordan + np.array([[1e-8, 0], [1e-12, -1e-8]])
    cases = (
        [[-0.7, 0.6], [-0.6, -0.7]],
        [[-2, 1 - 1j], [1 + 1j, -3]],
        jordan,
        close,
        np.zeros((2, 2)),
    )
    return np.concatenate((random, np.asarray(cases)))


def test_block_matrix_functions():
    """K1. An augmented exponential independently produces all five functions."""
    cases = np.concatenate((blocks(), [np.diag([-1, -2999])]))
    oracle = []
    for case in cases:
        augmented = np.zeros((10, 10), dtype=complex)
        augmented[:2, :2] = case
        augmented[:8, 2:] = np.eye(8)
        oracle.append(expm(augmented)[:2].reshape(2, 5, 2).transpose(1, 0, 2))
    oracle = np.asarray(oracle)
    for j, actual in enumerate(
        (_exponential(cases), *(_phi(cases, j) for j in range(1, 5)))
    ):
        error = max(
            normwise(got, expected, 1e-13)
            for got, expected in zip(actual, oracle[:, j], strict=True)
        )
        print(f"exp/phi index {j}: largest normwise error {error:.6g}")


@pytest.mark.parametrize("dt", [1 / 16, 1 / 2])
def test_block_kick_covariance(dt):
    """K2. Compare the closed form to quadrature and Van Loan's exponential."""
    cases = blocks()
    nodes, weights = np.polynomial.legendre.leggauss(48)
    factor = np.array([[1, 0.3j], [-0.5j, 0.25]], dtype=complex)
    errors = []
    for rank in (0, 1, 2):
        drivers = factor[:, :rank]
        q = drivers @ drivers.conj().T
        covariance = _kick_covariance(cases, np.broadcast_to(q, cases.shape), dt)
        root = _kick_factor(covariance)
        for block, sigma, f in zip(cases, covariance, root, strict=True):
            quadrature = np.zeros((2, 2), dtype=complex)
            for node, weight in zip(nodes, weights, strict=True):
                transition = expm((dt / 2) * (1 + node) * block)
                quadrature += ((dt / 2) * weight) * (
                    transition @ q @ transition.conj().T
                )
            full = expm(
                dt * np.block([[block, q], [np.zeros((2, 2)), -block.conj().T]])
            )
            van_loan = full[:2, 2:] @ expm(dt * block).conj().T
            np.testing.assert_array_equal(sigma, sigma.conj().T)
            minimum = np.linalg.eigvalsh(sigma)[0]
            assert minimum >= -1e-14 * np.max(np.abs(sigma))
            errors.append(
                (
                    normwise(sigma, quadrature, 1e-12),
                    normwise(sigma, van_loan, 1e-12),
                    normwise(f @ f.conj().T, sigma, 1e-12),
                )
            )
        if rank == 0:
            assert not np.any(covariance)
            assert not np.any(root)
    quadrature, van_loan, factor_error = np.max(errors, axis=0)
    print(
        f"quadrature {quadrature:.6g}, Van Loan {van_loan:.6g}, "
        f"factor {factor_error:.6g}"
    )


def roll_step(n, h, blocks, power):
    return _BlockReactionDiffusion(
        2, LENGTH, n, h, lambda _: (blocks, power), None, 2, 0.5
    )


@pytest.mark.parametrize("n", [7, 8])
@requires_x64
def test_roll_block_conjugacy_and_symbol(n):
    """K3/N. Check odd axes, paired planes and the anisotropic eigenvalues."""
    symbol = _roll_blocks(n, LENGTH, -1)
    dc_planes = (0, n // 2) if n % 2 == 0 else (0,)
    partners = -np.arange(n) % n
    for p in dc_planes:
        np.testing.assert_array_equal(symbol[:, p], symbol[partners, p].conj())
    q = np.fft.fftfreq(n, 1 / n)[:, None]
    p = np.fft.rfftfreq(n, 1 / n)[None, :]
    expected = np.sort(
        np.stack((-1 - 4 * (q - p**2 / 2) ** 2, -1 - 4 * (q + p**2 / 2) ** 2), axis=-1)
    )
    interior = np.ones(n, dtype=bool)
    if n % 2 == 0:
        interior[n // 2] = False
        assert np.all(symbol[n // 2, :, 0, 1] == 0)
        normwise(symbol[n // 2, :, 0, 0].real, (-1 - 4 * q**2 - p**4)[n // 2], 1e-13)
    eig_error = normwise(
        np.linalg.eigvalsh(symbol[interior]), expected[interior], 1e-13
    )
    power = np.broadcast_to(0.5 * np.eye(2), symbol.shape)
    broken = symbol.copy()
    broken[0, 0, 0, 1] = 1j
    with pytest.raises(ValueError, match="conjugate symmetry"):
        roll_step(n, 1 / 8, broken, power)

    step = roll_step(n, 1 / 8, symbol, power)
    init_key, noise_key = jax.random.split(
        jax.random.fold_in(jax.random.key(950003), n)
    )
    field = jax.random.normal(init_key, (2, n, n), dtype=jnp.float64)
    state = jnp.fft.rfftn(field, axes=(-2, -1))
    kick = jax.jit(lambda k: step.sample_increment(k))(noise_key)
    final = jax.jit(lambda u, z: step.step_with_increment(u, z))(state, kick)
    errors = []
    for values in (kick, final):
        for plane in dc_planes:
            errors.append(
                normwise(values[:, partners, plane].conj(), values[:, :, plane], 1e-12)
            )
        restored = np.fft.rfftn(
            np.fft.irfftn(np.asarray(values), s=(n, n), axes=(-2, -1)), axes=(-2, -1)
        )
        errors.append(normwise(restored, values, 1e-12))
    print(
        f"eigenvalue error {eig_error:.6g}, "
        f"max plane/round-trip error {max(errors):.6g}"
    )
