"""Construction-time checks for unstable modes excluded from nonlinear drift."""

import warnings
from math import pi

import jax
import jax.numpy as jnp
import pytest
from exponax.stepper.generic import GeneralLinearStepper, GeneralPolynomialStepper

import exponax_spde as spde

_MESSAGE = "Largest unstable wavenumber outside the dealiasing cutoff"


@pytest.mark.parametrize("fraction", [2 / 3, jnp.asarray(2 / 3)])
def test_allen_cahn_warns_once_with_smallest_grid(fraction):
    # On a 2π box λ_j = 1 - 0.01 j². The last unstable index is 9.
    # The two-thirds mask first retains 9 when N // 2 = 15.
    with pytest.warns(UserWarning, match=r"=9\. .*cutoff is 7 .*has 30 points") as seen:
        spde.StochasticAllenCahn(
            1, 2 * pi, 24, 0.02, diffusivity=0.01, dealiasing_fraction=fraction
        )
    assert len(seen) == 1 and seen[0].category is UserWarning
    assert "schemes/#dealiasing-cutoff" in str(seen[0].message)


def test_no_warning_when_cutoff_contains_the_unstable_modes():
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        spde.StochasticAllenCahn(1, 2 * pi, 32, 0.02, diffusivity=0.01)
    assert all(_MESSAGE not in str(item.message) for item in seen)


def test_no_warning_for_a_neutral_mode_outside_the_cutoff():
    # Mode j has growth 1 - D (2πj/3)² = 0 up to round-off, and every lower
    # mode lies inside the two-thirds cutoff.
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        for j in range(4, 16):
            half = next(h for h in range(3, 40) if 2 * h / 3 - 1 > j - 1.01)
            spde.StochasticAllenCahn(
                1,
                3.0,
                2 * half,
                0.02,
                diffusivity=(3 / (2 * pi * j)) ** 2,
                dealiasing_fraction=2 / 3,
            )
    assert all(_MESSAGE not in str(item.message) for item in seen)


def test_generic_wrapper_requires_a_nonlinearity():
    linear = (1.0, 0.0, 0.01)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        spde.wrap_additive(
            GeneralLinearStepper(1, 2 * pi, 24, 0.02, linear_coefficients=linear),
            sigma=0,
            mean_noise=False,
        )
        spde.experimental.wrap_additive(
            GeneralPolynomialStepper(
                1,
                2 * pi,
                24,
                0.02,
                linear_coefficients=linear,
                polynomial_coefficients=(0.0, 0.0, 0.0),
            ),
            sigma=0,
            mean_noise=False,
        )
    assert all(_MESSAGE not in str(item.message) for item in seen)
    with pytest.warns(UserWarning, match=_MESSAGE):
        spde.experimental.wrap_additive(
            GeneralPolynomialStepper(
                1,
                2 * pi,
                24,
                0.02,
                linear_coefficients=linear,
                polynomial_coefficients=(0.0, 0.0, -1.0),
            ),
            sigma=0,
            mean_noise=False,
        )


def test_traced_allen_cahn_construction_does_not_warn():
    @jax.jit
    def advance(diffusivity):
        stepper = spde.StochasticAllenCahn(1, 2 * pi, 24, 0.02, diffusivity=diffusivity)
        return stepper(jnp.zeros((1, 24)), key=jax.random.key(0))

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        advance(0.01).block_until_ready()
    assert all(_MESSAGE not in str(item.message) for item in seen)


def test_bounded_and_coupled_symbols_use_their_own_cutoffs():
    with pytest.warns(UserWarning, match=r"\|k\|=9.*cutoff is 5 .*has 20 points"):
        spde.bounded.StochasticAllenCahn(1, pi, 12, 0.02, diffusivity=0.01)
    # The convection block has negative diagonal entries. The off-diagonal
    # coupling gives a positive eigenvalue even beyond the quadratic mask.
    with pytest.warns(UserWarning, match=_MESSAGE):
        spde.StochasticRayleighBenard(2, 2 * pi, 6, 0.001, rayleigh=2e5)
