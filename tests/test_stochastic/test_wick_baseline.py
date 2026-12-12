"""Regression checks for the archived W5 states and the D46 variance split."""

import hashlib
import json
import math
from importlib.metadata import version
from pathlib import Path

import jax
import pytest
from test_block_linear import requires_x64
from test_wick import MODELS, _default_step

from exponax_spde.experimental import lattice_counterterm
from exponax_spde.noise import Band, Matern, Modes

BASELINE = (
    Path(__file__).resolve().parents[2]
    / "validation"
    / "baselines"
    / "issue-188-w5-defaults.json"
)
BASELINE_VERSIONS = {
    "jax": "0.12.1",
    "jaxlib": "0.12.1",
    "numpy": "2.5.5",
    "equinox": "0.13.8",
    "exponax": "0.2.1",
}


@pytest.mark.slow
@pytest.mark.parametrize("case", range(len(MODELS)), ids=MODELS)
@requires_x64
def test_locked_w5_default_path(case):
    """Match the merge-base fingerprints in their locked float64 CPU environment."""
    if jax.default_backend() != "cpu" or any(
        version(package) != expected for package, expected in BASELINE_VERSIONS.items()
    ):
        pytest.skip("W5 fingerprints require the original CPU dependency set.")
    expected = json.loads(BASELINE.read_text(encoding="utf-8"))
    for d in (1, 2):
        for order in (1, 2, 3, 4):
            state = _default_step(d, order, case)
            assert (
                hashlib.sha256(state.tobytes()).hexdigest()
                == expected[f"{d}-{order}-{case}"]
            )


@pytest.mark.parametrize(
    ("d", "spectrum", "q_infinity"),
    [
        pytest.param(2, Matern(0), 1, id="white-2d"),
        pytest.param(2, Matern(1), 0, id="decaying-2d"),
        pytest.param(2, Modes([(1, 1)]), 0, id="modes-2d"),
        pytest.param(2, Band(0, 2), 0, id="band-2d"),
        pytest.param(1, Matern(0), 0, id="white-1d"),
        pytest.param(3, Matern(0), None, id="white-3d"),
    ],
)
def test_counterterm_asymptotic_split(d, spectrum, q_infinity):
    result = lattice_counterterm(
        num_spatial_dims=d,
        domain_extent=2 * math.pi,
        num_points=8,
        diffusivity=0.5,
        mass=1,
        sigma=0.3,
        noise_spectrum=spectrum,
    )
    if q_infinity is None:
        assert result.divergent_part is None
        assert result.finite_part is None
        assert result.variance > 0
    else:
        expected = 0.3**2 * q_infinity / (4 * math.pi * 0.5) * math.log(8)
        assert result.divergent_part == expected
        assert result.finite_part == result.variance - expected
