"""Execute every supported stepper/feature pair and check unsupported probes."""

from inspect import signature
from pathlib import Path

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import exponax_spde as spde
from validation.collect_capabilities import (
    DOMAINS,
    FEATURES,
    STEPPERS,
    SYSTEM_CHANNELS,
    TAYLOR,
    domain_case,
    feature_case,
    render,
    write_csv,
)


def _reaction_defaults(cls):
    if cls is spde.StochasticBrusselator:
        return dict(a=1.0, b=1.375, diffusivity_1=0.125, diffusivity_2=2.0)
    if cls is spde.StochasticReactionDiffusionSystem:
        return {"reaction": jnp.sin, "diffusivity": (0.01,) * SYSTEM_CHANNELS[cls]}
    return {"reaction": jnp.sin} if cls is spde.StochasticReactionDiffusion else {}


@pytest.mark.parametrize(
    ("cls", "d"), STEPPERS, ids=[cls.__name__ for cls, _ in STEPPERS]
)
@pytest.mark.parametrize("feature", FEATURES)
def test_stepper_feature(cls, d, feature):
    supported, options = feature_case(cls, d, feature)
    options = _reaction_defaults(cls) | options
    n = 8
    if not supported:
        match = (
            "noise_symmetry"
            if feature in ("Even", "Odd")
            else "unexpected keyword argument"
        )
        if cls in TAYLOR and feature in ("Lie", "Strang"):
            match = "scheme must be"
        if cls is spde.StochasticOregonator and feature in ("Lie", "ETDRK Taylor"):
            match = "scheme must be"
        if cls is spde.StochasticReactionDiffusion:
            if feature == "Multiplicative Wagner–Platen":
                match = "requires additive noise"
            elif feature == "ERKM 1.5":
                match = "scheme must be"
        if cls is spde.StochasticRayleighBenard and feature in (
            "Matérn",
            "Band",
            "Conservative",
        ):
            match = "Body forcing uses explicit real mode pairs"
        if cls is spde.StochasticNewellWhiteheadSegel and feature == "Wick drift":
            match = "degenerate roll operator"
        with pytest.raises((TypeError, ValueError), match=match):
            cls(d, 2 * np.pi, n, 0.002, **options)
        return
    model = cls(d, 2 * np.pi, n, 0.002, **options)
    points = 2 * jnp.pi * jnp.arange(n) / n
    if feature in ("Even", "Odd"):
        basis = (jnp.cos if feature == "Even" else jnp.sin)(points[: n // 2 + 1])
        half = basis if d == 1 else jnp.outer(basis, basis)
        initial = 0.1 * spde.symmetry.extend(half[None], feature.lower())
    else:
        initial = jnp.broadcast_to(
            0.1 * jnp.sin(points), (model.num_channels,) + (n,) * d
        )
    if cls is spde.StochasticOregonator:
        initial = model.equilibrium[0] + 0.002 * initial
    result = jax.jit(lambda u, k: model(u, key=k))(initial, jax.random.key(313000))
    assert result.shape == initial.shape and np.isfinite(np.asarray(result)).all()
    if feature == "Complex symbol" and cls is spde.StochasticNewellWhiteheadSegel:
        carrier = 0.1 * jnp.cos(points[:, None] + points[None, :])
        state = ex.fft(jnp.stack((carrier, jnp.zeros_like(carrier))))
        drift = model.step_with_increment(state, jnp.zeros_like(state))
        assert abs(complex(drift[1, 1, 1]).imag) > 1e-8
    elif feature == "Complex symbol" and cls is spde.StochasticQuasiGeostrophic:
        carrier = 0.1 * jnp.broadcast_to(jnp.sin(points[:, None]), (n, n))[None]
        state = ex.fft(carrier)
        drift = model.step_with_increment(state, jnp.zeros_like(state))
        assert abs(complex(drift[0, 1, 0]).real) > 1e-8
    elif feature == "Complex symbol" and cls is spde.StochasticRayleighBenard:
        temperature = jnp.sin(points[:, None]) * jnp.sin(
            jnp.pi * (jnp.arange(n) + 0.5) / n
        )
        state = model.to_coefficients(
            jnp.stack((jnp.zeros_like(temperature), temperature))
        )
        drift = model.step_with_increment(state, jnp.zeros_like(state))
        assert abs(complex(drift[0, 1, 0]).real) > 1e-8
    elif feature == "Complex symbol":
        state = ex.fft(initial)
        drift = model.step_with_increment(state, jnp.zeros_like(state))
        assert abs(complex(drift[0, 1]).real) > 1e-8


@pytest.mark.parametrize(
    ("cls", "d"), STEPPERS, ids=[cls.__name__ for cls, _ in STEPPERS]
)
@pytest.mark.parametrize("domain", DOMAINS)
def test_stepper_domain(cls, d, domain):
    constructor, options = domain_case(cls, domain)
    if constructor is None:
        if domain == "Reflected":
            accepts_symmetry = "noise_symmetry" in signature(cls.__init__).parameters
            error = ValueError if accepts_symmetry else TypeError
            with pytest.raises(error, match="noise_symmetry"):
                cls(
                    d,
                    2 * np.pi,
                    8,
                    0.002,
                    noise_symmetry="even",
                    **_reaction_defaults(cls),
                )
        elif domain == "Free-slip plates":
            with pytest.raises(TypeError, match="unexpected keyword argument"):
                cls(
                    d,
                    2 * np.pi,
                    8,
                    0.002,
                    num_vertical_points=4,
                    **_reaction_defaults(cls),
                )
        elif domain == "Periodic":
            with pytest.raises(TypeError, match="unexpected keyword argument"):
                cls(
                    d,
                    2 * np.pi,
                    8,
                    0.002,
                    boundary="periodic",
                    **_reaction_defaults(cls),
                )
        else:
            with pytest.raises(AttributeError, match=cls.__name__):
                getattr(spde.bounded, cls.__name__)
        return
    model = constructor(d, 2 * np.pi, 8, 0.002, **(_reaction_defaults(cls) | options))
    if domain == "Reflected":
        initial = 0.1 * spde.symmetry.extend(
            jnp.full((1,) + (5,) * d, 0.5), options["noise_symmetry"]
        )
    else:
        initial = jnp.full((model.num_channels,) + (8,) * d, 0.05)
    result = jax.jit(lambda u, k: model(u, key=k))(initial, jax.random.key(320500))
    assert result.shape == initial.shape and np.isfinite(np.asarray(result)).all()


def test_capabilities_document_is_current(tmp_path):
    assert {cls.__name__ for cls, _ in STEPPERS} == {
        name
        for name in spde.stepper.__all__
        if name.startswith("Stochastic") and name != "StochasticGenericStepper"
    }
    docs = Path(__file__).resolve().parents[1] / "docs"
    assert (docs / "capabilities.md").read_text() == render()
    target = tmp_path / "capabilities.csv"
    write_csv(target)
    assert (docs / target.name).read_bytes() == target.read_bytes()
