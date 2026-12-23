"""R4, the independent multimode Fourier–sine Galerkin reference."""

from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from exponax_spde import StochasticRayleighBenard, richardson_weak_extrapolation
from exponax_spde._scope import _SCOPE_URL
from exponax_spde.noise import Modes

LENGTH = 2 * np.sqrt(2)
MODES = tuple(product(range(11), range(1, 8)))


def _basis(nx, nz):
    """Unscaled real basis and analytic derivatives on the quadrature grid."""
    x = 2 * np.pi * np.arange(nx)[:, None] / nx
    z = np.pi * (np.arange(nz) + 0.5) / nz
    shapes, x_derivatives, z_derivatives, laplace = [], [], [], []
    for ell, n in MODES:
        j = (ell + 1) // 2
        k = 2 * np.pi * j / LENGTH
        if ell == 0 or ell % 2:
            horizontal = np.cos(j * x)
            dx = -k * np.sin(j * x)
        else:
            horizontal = np.sin(j * x)
            dx = k * np.cos(j * x)
        shapes.append((horizontal * np.sin(n * z)).ravel())
        x_derivatives.append((dx * np.sin(n * z)).ravel())
        z_derivatives.append((horizontal * n * np.pi * np.cos(n * z)).ravel())
        laplace.append(k**2 + (n * np.pi) ** 2)
    return tuple(map(np.array, (shapes, x_derivatives, z_derivatives, laplace)))


def _initial():
    ell, n = np.asarray(MODES).T
    j = (ell + 1) // 2
    normalisation = 1 + j**2 + n**2
    return (
        np.stack((8 * np.cos(2 * ell + 3 * n), 0.12 * np.sin(3 * ell + 2 * n)))
        / normalisation
    )


def _reference():
    basis, dx, dz, laplace = _basis(24, 24)
    # Project in the real basis using its discrete orthogonal norms.
    projector = basis / np.sum(basis**2, axis=1, keepdims=True)

    def evaluate(state, grid):
        return np.einsum("ci,ip->cp", state, grid)

    def project(values):
        return np.einsum("cp,ip->ci", values, projector)

    def jacobians(state):
        stream = -state[:1] / laplace
        return project(
            evaluate(stream, dz) * evaluate(state, dx)
            - evaluate(stream, dx) * evaluate(state, dz)
        )

    def rhs(state, prandtl, rayleigh):
        stream = -state[:1] / laplace
        buoyancy = prandtl * rayleigh * project(evaluate(state[1:], dx))
        heating = project(evaluate(stream, dx))
        diffusive = -np.array([[prandtl], [1]]) * laplace * state
        return diffusive + np.concatenate((buoyancy, heating)) + jacobians(state)

    return jacobians, rhs


def _physical(state):
    basis = _basis(16, 12)[0]
    return np.einsum("ci,ip->cp", state, basis).reshape(2, 16, 12)


def _model(steps, *, prandtl, rayleigh, nonlinear=True):
    return StochasticRayleighBenard(
        2,
        LENGTH,
        16,
        0.02 / steps,
        num_vertical_points=12,
        prandtl=prandtl,
        rayleigh=rayleigh,
        nonlinear=nonlinear,
        sigma=0,
    )


def test_r4_jacobians_and_quadratic_balances():
    """Quadrature projects exact trigonometric products, including mean shear."""
    state = _initial()
    initial = _physical(state)
    full = _model(16, prandtl=1, rayleigh=0)
    linear = _model(16, prandtl=1, rayleigh=0, nonlinear=False)
    coefficients = full.to_coefficients(jnp.asarray(initial))
    actual = np.asarray(
        jax.jit(
            lambda u: full.to_physical(
                full.fourier_tendency(u) - linear.fourier_tendency(u)
            )
        )(coefficients)
    )
    jacobians = _reference()[0]
    reference = _physical(jacobians(state))
    errors = np.max(np.abs(actual - reference), axis=(1, 2)) / np.max(
        np.abs(reference), axis=(1, 2)
    )
    stream = _physical(-state / _basis(16, 12)[3])[0]

    def pairing(value, drift):
        return abs(np.vdot(value, drift)) / (
            np.linalg.norm(value) * np.linalg.norm(drift)
        )

    defects = (
        pairing(initial[0], actual[0]),
        pairing(stream, actual[0]),
        pairing(initial[1], actual[1]),
    )
    print(f"R4a vorticity, temperature {errors.tolist()}")
    print(f"R4b enstrophy, energy, temperature {defects}")
    assert max(errors) <= 1e-12
    assert max(defects) <= 1e-12


def test_r4_nonlinear_etdrk4_order():
    """Both advective terms are active in the independent Galerkin ODE."""
    prandtl, rayleigh = 2, 900
    rhs = _reference()[1]
    initial = _initial()
    shape = initial.shape

    def reference(rtol, atol):
        result = solve_ivp(
            lambda _t, value: rhs(value.reshape(shape), prandtl, rayleigh).ravel(),
            (0, 0.02),
            initial.ravel(),
            method="DOP853",
            rtol=rtol,
            atol=atol,
        )
        assert result.success, result.message
        return _physical(result.y[:, -1].reshape(shape))

    target = reference(3e-14, 3e-16)
    reference_shift = np.linalg.norm(target - reference(2e-13, 2e-15))

    def relative(value):
        return np.linalg.norm(value) / np.linalg.norm(target)

    errors = []
    for steps in (16, 32, 64, 128):
        model = _model(steps, prandtl=prandtl, rayleigh=rayleigh)
        coeff = model.to_coefficients(jnp.asarray(_physical(initial)))

        def integrate(coeff, model=model, steps=steps):
            zero = jnp.zeros_like(coeff)

            def advance(u, _):
                return model.step_with_increment(u, zero), None

            result, _ = jax.lax.scan(advance, coeff, None, length=steps)
            return model.to_physical(result)

        errors.append(relative(np.asarray(jax.jit(integrate)(coeff)) - target))
    orders = np.log2(np.asarray(errors[:-1]) / errors[1:])
    shift = relative(reference_shift)
    print(f"R4c errors={errors} orders={orders.tolist()} reference_shift={shift}")
    assert shift < 0.01 * errors[-1]
    assert np.all(np.abs(orders[-2:] - 4) <= 0.1)


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("prandtl", 2),
        ("rayleigh", 600),
        ("num_vertical_points", 7),
        ("sigma", 0.2),
        ("noise_spectrum", Modes([(2, 1)])),
    ],
)
def test_richardson_rejects_mismatched_convection(parameter, value):
    geometry = (2, LENGTH, 9)
    options = dict(num_vertical_points=6)
    coarse = StochasticRayleighBenard(*geometry, 0.002, **options)
    fine = StochasticRayleighBenard(*geometry, 0.001, **(options | {parameter: value}))
    u0 = jnp.zeros((2, 9, 6))
    with pytest.raises(ValueError, match=f"matching {parameter}") as error:
        richardson_weak_extrapolation(
            coarse,
            fine,
            u0,
            1,
            jax.random.key(1280191),
            coupled=True,
        )
    assert _SCOPE_URL in str(error.value)
