"""Regression checks for the archived W5 states and the D46 variance split."""

import hashlib
import json
import math
import platform
from importlib.metadata import version
from pathlib import Path

import jax
import numpy as np
import pytest
from test_block_linear import normwise, requires_x64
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
def test_locked_w5_default_path(case, capsys):
    """Match the merge base exactly in its environment, and to round-off elsewhere."""
    if jax.default_backend() != "cpu" or any(
        version(package) != expected for package, expected in BASELINE_VERSIONS.items()
    ):
        pytest.skip("W5 fingerprints require the original CPU dependency set.")
    expected = json.loads(BASELINE.read_text(encoding="utf-8"))
    archive = json.loads(
        BASELINE.with_name("issue-188-w5-default-states.json").read_text(
            encoding="utf-8"
        )
    )
    same_environment = (
        platform.python_version() == archive["python"]
        and platform.platform() == archive["platform"]
    )
    max_absolute_error = 0.0
    max_relative_error = 0.0
    for d in (1, 2):
        for order in (1, 2, 3, 4):
            name = f"{d}-{order}-{case}"
            state = _default_step(d, order, case)
            reference = np.asarray(archive["states"][name], dtype=np.float64)
            assert reference.shape == state.shape
            assert hashlib.sha256(reference.tobytes()).hexdigest() == expected[name]
            if same_environment:
                assert hashlib.sha256(state.tobytes()).hexdigest() == expected[name]
            else:
                max_absolute_error = max(
                    max_absolute_error, float(np.max(np.abs(state - reference)))
                )
                max_relative_error = max(
                    max_relative_error, normwise(state, reference, 1e-12)
                )
    if not same_environment:
        with capsys.disabled():
            print(
                f"W5 {MODELS[case]}: CPU cross-environment maximum absolute "
                f"difference {max_absolute_error:.6g}, "
                f"maximum normwise difference {max_relative_error:.6g}"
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
