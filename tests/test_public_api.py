from inspect import Parameter, signature
from types import ModuleType

import exponax
import pytest

import exponax_spde as spde

ROOT_API = [
    "StochasticAdvectionDiffusion",
    "StochasticAllenCahn",
    "StochasticBurgers",
    "StochasticDiffusion",
    "StochasticKuramotoSivashinsky",
    "StochasticKuramotoSivashinskyConservative",
    "TamedPolynomialNonlinearFun",
    "NoiseRegularityWarning",
    "TamingOrderWarning",
    "stochastic_rollout",
    "stochastic_ensemble_rollout",
    "structure_factor",
    "stochastic_structure_factor",
    "richardson_weak_extrapolation",
    "strang_split_step",
    "stepper",
    "nonlin_fun",
    "__version__",
]


@pytest.mark.parametrize(
    ("module", "exports"),
    [
        (spde, ROOT_API),
        (
            spde.stepper,
            [
                "StochasticAdvectionDiffusion",
                "StochasticAllenCahn",
                "StochasticBurgers",
                "StochasticDiffusion",
                "StochasticKuramotoSivashinsky",
                "StochasticKuramotoSivashinskyConservative",
                "phi1",
            ],
        ),
        (spde.nonlin_fun, ["TamedPolynomialNonlinearFun"]),
    ],
)
def test_public_namespace(module, exports):
    assert module.__all__ == exports
    public = {name for name in dir(module) if not name.startswith("_")}
    assert public == set(exports) - {"__version__"}

    for name in exports:
        value = getattr(module, name)
        if name == "__version__":
            assert isinstance(value, str)
        else:
            origin = (
                value.__name__ if isinstance(value, ModuleType) else value.__module__
            )
            assert origin.startswith("exponax_spde."), name


def test_stochastic_classes_use_upstream_bases():
    assert issubclass(spde.StochasticAllenCahn, exponax.BaseStepper)
    assert issubclass(
        spde.StochasticAdvectionDiffusion, exponax.stepper.AdvectionDiffusion
    )
    assert issubclass(spde.StochasticBurgers, exponax.stepper.Burgers)
    assert issubclass(spde.StochasticDiffusion, exponax.stepper.Diffusion)
    assert issubclass(
        spde.StochasticKuramotoSivashinsky, exponax.stepper.KuramotoSivashinsky
    )
    assert issubclass(
        spde.StochasticKuramotoSivashinskyConservative,
        exponax.stepper.KuramotoSivashinskyConservative,
    )
    for name in ROOT_API[:6]:
        assert getattr(spde, name) is getattr(spde.stepper, name)
    assert issubclass(
        spde.TamedPolynomialNonlinearFun, exponax.nonlin_fun.BaseNonlinearFun
    )


@pytest.mark.parametrize(
    ("module", "name", "replacement"),
    [
        (spde, name, f"exponax.{name}")
        for name in (
            "BaseStepper",
            "ForcedStepper",
            "RepeatedStepper",
            "derivative",
            "fft",
            "ifft",
            "get_spectrum",
            "make_grid",
            "rollout",
            "repeat",
            "stack_sub_trajectories",
            "build_ic_set",
            "wrap_bc",
            "metrics",
            "etdrk",
            "ic",
            "viz",
            "spectral",
            "FourierInterpolator",
            "map_between_resolutions",
        )
    ]
    + [
        (spde.stepper, name, f"exponax.stepper.{name}")
        for name in ("Burgers", "generic", "reaction")
    ]
    + [
        (spde.stepper, "HeatEquation", "exponax.stepper.Diffusion"),
    ],
)
def test_migration_errors(module, name, replacement):
    with pytest.raises(AttributeError) as exc:
        getattr(module, name)

    assert str(exc.value) == f"{module.__name__}.{name} has moved. Use {replacement}."


@pytest.mark.parametrize(
    "name",
    [
        "BaseNonlinearFun",
        "ConvectionNonlinearFun",
        "GeneralNonlinearFun",
        "GradientNormNonlinearFun",
        "Leray",
        "PolynomialNonlinearFun",
        "ProjectedConvection3d",
        "ProjectedConvection3dKolmogorov",
        "VorticityConvection2d",
        "VorticityConvection2dKolmogorov",
        "ZeroNonlinearFun",
    ],
)
def test_nonlinear_migration_errors(name):
    with pytest.raises(AttributeError) as exc:
        getattr(spde.nonlin_fun, name)

    assert str(exc.value) == (
        f"exponax_spde.nonlin_fun.{name} has moved. Use exponax.nonlin_fun.{name}."
    )


def test_removed_stochastic_namespace():
    guidance = "moved; use exponax_spde.stepper or exponax_spde.StochasticAllenCahn"
    with pytest.raises(AttributeError) as attribute:
        _ = spde.stepper.stochastic
    with pytest.raises(ImportError) as imported:
        import exponax_spde.stepper.stochastic  # noqa: F401

    assert str(attribute.value) == str(imported.value) == guidance
    assert "stochastic" not in dir(spde.stepper)


def test_removed_private_spectral_module():
    with pytest.raises(ModuleNotFoundError) as error:
        import exponax_spde._spectral  # noqa: F401

    assert str(error.value) == "No module named 'exponax_spde._spectral'"


def test_allen_cahn_scheme_keyword_defaults():
    params = signature(spde.StochasticAllenCahn).parameters
    for name, default in (
        ("scheme", "etdrk"),
        ("mean_noise", True),
        ("use_taming", None),
    ):
        assert params[name].kind == Parameter.KEYWORD_ONLY
        assert params[name].default is default or params[name].default == default
