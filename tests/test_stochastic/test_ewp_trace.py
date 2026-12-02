"""Unit check for the two orthonormal-basis contractions in the EWP trace."""

import jax
import numpy as np
import pytest

from exponax_spde import StochasticAllenCahn
from exponax_spde.noise import Matern, Modes
from exponax_spde.stepper._multiplicative_ewp import _signed_indices


@pytest.mark.parametrize(
    "d,spectrum,automatic",
    [
        (1, Matern(4), False),
        (2, Matern(4), False),
        (2, Modes([(1, 2), (4, 0)]), True),
        (1, Modes([(0,)]), True),
        (2, Modes([(0, 0)]), True),
    ],
    ids=("matern-1d", "matern-2d", "modes-2d", "dc-1d", "dc-2d"),
)
def test_fourier_trace_equals_impulse_basis(d, spectrum, automatic):
    """Fourier and grid white bases span the same covariance."""
    n = 8
    model = StochasticAllenCahn(
        d,
        2 * np.pi,
        n,
        1 / 32,
        sigma=0.4,
        noise_spectrum=spectrum,
        scheme="ewp",
        noise_type="multiplicative",
        dealiasing_fraction=0.5,
    )
    ewp = model._ewp
    assert (ewp.modes is not None) == automatic
    if ewp.modes is None:
        full = np.asarray(ewp.amplitude)[(0, *_signed_indices((n,) * d))]
        fields = vars(ewp)
        ewp = type(ewp)(
            **(
                fields
                | {
                    "modes": tuple(
                        tuple(map(int, k)) for k in zip(*np.nonzero(full), strict=True)
                    )
                }
            )
        )
    u = jax.random.normal(jax.random.key(50), (1,) + (n,) * d)
    expected = np.asarray(jax.jit(lambda y: ewp._impulse_variance(y, d, n))(u))
    actual = np.asarray(jax.jit(lambda y: ewp._fourier_variance(y, d, n))(u))
    discrepancy = np.max(np.abs(actual - expected)) / np.max(np.abs(expected))
    print(
        f"Fourier/impulse d={d} spectrum={type(spectrum).__name__}: {discrepancy:.9g}"
    )
    assert discrepancy <= 1e-12


def test_large_ewp_grid_warns():
    with pytest.warns(RuntimeWarning, match="more than 64 grid points"):
        StochasticAllenCahn(
            2, 2 * np.pi, 16, 1 / 32, scheme="ewp", noise_type="multiplicative"
        )


def test_large_sparse_ewp_warning_describes_sparse_cost():
    with pytest.warns(RuntimeWarning, match="sparse Fourier trace"):
        StochasticAllenCahn(
            2,
            2 * np.pi,
            16,
            1 / 32,
            scheme="ewp",
            noise_type="multiplicative",
            noise_spectrum=Modes([(0, 0)]),
        )
