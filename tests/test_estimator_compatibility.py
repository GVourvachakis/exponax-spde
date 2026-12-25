"""D70 estimator contracts on all steppers in the capability matrix."""

from inspect import signature

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import exponax_spde as spde
from exponax_spde._scope import _SCOPE_URL
from validation.collect_capabilities import STEPPERS, domain_case

STEPPER_CASES = [pytest.param(cls, d, {}, id=cls.__name__) for cls, d in STEPPERS]
STEPPER_CASES.append(
    pytest.param(
        spde.StochasticOregonator, 1, {"scheme": "strang"}, id="Oregonator-Strang"
    )
)
for cls in (
    spde.StochasticDiffusion,
    spde.StochasticAllenCahn,
    spde.StochasticCahnHilliard,
    spde.StochasticSwiftHohenberg,
):
    for boundary in ("Neumann", "Dirichlet"):
        constructor, options = domain_case(cls, f"Bounded {boundary}")
        STEPPER_CASES.append(
            pytest.param(
                constructor, 1, options, id=f"bounded-{cls.__name__}-{boundary}"
            )
        )


def _case(cls, d, supplied):
    points = 9
    shape = (points,) * d
    options = dict(supplied)
    if "num_vertical_points" in signature(cls).parameters:
        options["num_vertical_points"] = 6
        shape = (points, 6)
    if cls is spde.StochasticBrusselator:
        options.update(a=1.0, b=1.375, diffusivity_1=0.125, diffusivity_2=2.0)
    if cls in (
        spde.StochasticReactionDiffusion,
        spde.StochasticReactionDiffusionSystem,
    ):
        options["reaction"] = jnp.sin
    if cls is spde.StochasticReactionDiffusionSystem:
        options["diffusivity"] = (0.01, 0.01)

    def build(dt):
        return cls(d, 2 * np.pi, points, dt, **options)

    fine = build(0.001)
    base = 0.01 * jnp.sin(2 * jnp.pi * jnp.arange(points) / points)
    initial = jnp.broadcast_to(base.reshape((points,) + (1,) * (d - 1)), shape)
    initial = jnp.broadcast_to(initial, (fine.num_channels, *shape))
    if cls is spde.StochasticOregonator:
        initial = fine.equilibrium[0] * (1 + initial)
    return build, fine, initial


@pytest.mark.parametrize(("cls", "d", "options"), STEPPER_CASES)
@pytest.mark.parametrize(
    "estimator", ("ensemble", "spectrum", "independent", "coupled")
)
def test_estimator_compatibility(cls, d, options, estimator):
    build, fine, initial = _case(cls, d, options)
    boundary = options.get("boundary")
    model = f"bounded.{cls.__name__} ({boundary})" if boundary else cls.__name__
    key = jax.random.key(128070)
    if estimator == "ensemble":
        result = jax.jit(spde.stochastic_ensemble_rollout(fine, 2, 2))(initial, key)
        assert result.shape == (2, 3, *initial.shape)
    elif estimator == "spectrum":
        if getattr(fine, "boundary", None) is not None:
            with pytest.raises(
                ValueError, match="unavailable for bounded steppers"
            ) as error:
                spde.stochastic_structure_factor(fine, 2, 2)
            assert _SCOPE_URL in str(error.value)
            print(f"{model},{estimator},DOCUMENTED_REJECTION")
            return
        result = jax.jit(spde.stochastic_structure_factor(fine, 2, 2))(initial, key)
        assert result.shape == (*initial.shape[:-1], initial.shape[-1] // 2 + 1)
        assert np.min(np.asarray(result)) >= 0
    else:
        result = spde.richardson_weak_extrapolation(
            build(2 * fine.dt),
            fine,
            initial,
            1,
            key,
            num_samples=2,
            coupled=estimator == "coupled",
        )
        assert all(value.shape == initial.shape for value in result.values())
    assert all(
        np.isfinite(np.asarray(value)).all() for value in jax.tree.leaves(result)
    )
    print(f"{model},{estimator},PASS")
