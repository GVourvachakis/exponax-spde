from inspect import Parameter, signature
from types import ModuleType

import exponax
import pytest

import exponax_spde as spde

ROOT_API = [
    "OregonatorLightProcess",
    "StochasticAdvectionDiffusion",
    "StochasticAllenCahn",
    "StochasticBrusselator",
    "StochasticBurgers",
    "StochasticCahnHilliard",
    "StochasticComplexGinzburgLandau",
    "StochasticDiffusion",
    "StochasticFisherKPP",
    "StochasticGrayScott",
    "StochasticKolmogorovFlowVorticity",
    "StochasticKortewegDeVries",
    "StochasticKuramotoSivashinsky",
    "StochasticKuramotoSivashinskyConservative",
    "StochasticNavierStokesVorticity",
    "StochasticNewellWhiteheadSegel",
    "StochasticOregonator",
    "StochasticQuasiGeostrophic",
    "StochasticReactionDiffusion",
    "StochasticReactionDiffusionSystem",
    "StochasticRealGinzburgLandau",
    "StochasticSwiftHohenberg",
    "StochasticVectorBurgers",
    "StochasticWave",
    "TamedPolynomialNonlinearFun",
    "NoiseRegularityWarning",
    "TamingOrderWarning",
    "SchemeScopeWarning",
    "oregonator_light_rollout",
    "stochastic_rollout",
    "stochastic_ensemble_rollout",
    "structure_factor",
    "stochastic_structure_factor",
    "richardson_weak_extrapolation",
    "strang_split_step",
    "stepper",
    "nonlin_fun",
    "noise",
    "functionals",
    "symmetry",
    "bounded",
    "experimental",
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
                "StochasticBrusselator",
                "StochasticBurgers",
                "StochasticCahnHilliard",
                "StochasticComplexGinzburgLandau",
                "StochasticDiffusion",
                "StochasticFisherKPP",
                "StochasticGrayScott",
                "StochasticKolmogorovFlowVorticity",
                "StochasticKortewegDeVries",
                "StochasticKuramotoSivashinsky",
                "StochasticKuramotoSivashinskyConservative",
                "StochasticNavierStokesVorticity",
                "StochasticNewellWhiteheadSegel",
                "StochasticOregonator",
                "StochasticQuasiGeostrophic",
                "StochasticReactionDiffusion",
                "StochasticReactionDiffusionSystem",
                "StochasticRealGinzburgLandau",
                "StochasticSwiftHohenberg",
                "StochasticVectorBurgers",
                "StochasticWave",
                "phi1",
            ],
        ),
        (
            spde.experimental,
            [
                "AdaptiveRolloutResult",
                "MLMCResult",
                "StochasticGenericStepper",
                "adaptive_rollout",
                "lattice_counterterm",
                "mlmc",
                "wrap_additive",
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
    assert issubclass(
        spde.StochasticNavierStokesVorticity, exponax.stepper.NavierStokesVorticity
    )
    assert issubclass(
        spde.StochasticKolmogorovFlowVorticity, exponax.stepper.KolmogorovFlowVorticity
    )
    assert issubclass(
        spde.StochasticCahnHilliard, exponax.stepper.reaction.CahnHilliard
    )
    assert issubclass(
        spde.StochasticSwiftHohenberg, exponax.stepper.reaction.SwiftHohenberg
    )
    assert issubclass(spde.StochasticVectorBurgers, exponax.stepper.Burgers)
    for name in (name for name in ROOT_API if name.startswith("Stochastic")):
        assert getattr(spde, name) is getattr(spde.stepper, name)
    assert issubclass(
        spde.TamedPolynomialNonlinearFun, exponax.nonlin_fun.BaseNonlinearFun
    )


def test_brusselator_signature():
    params = signature(spde.StochasticBrusselator).parameters
    expected = dict(
        diffusivity_1=Parameter.empty,
        diffusivity_2=Parameter.empty,
        a=Parameter.empty,
        b=Parameter.empty,
        order=2,
        dealiasing_fraction=0.5,
        sigma=None,
        mean_noise=False,
        noise_alpha=None,
        noise_spectrum=None,
        noise_factor=None,
    )
    assert tuple(params) == (
        "num_spatial_dims",
        "domain_extent",
        "num_points",
        "dt",
        *expected,
    )
    for name, default in expected.items():
        assert params[name].kind is Parameter.KEYWORD_ONLY
        assert params[name].default == default


def test_real_ginzburg_landau_signature():
    params = signature(spde.StochasticRealGinzburgLandau).parameters
    expected = dict(
        mu=0.0,
        diffusivity=4.0,
        g=3.0,
        order=2,
        dealiasing_fraction=0.5,
        sigma=None,
        mean_noise=False,
        noise_alpha=None,
        noise_spectrum=None,
        noise_factor=None,
        wick_variance=None,
    )
    assert tuple(params) == (
        "num_spatial_dims",
        "domain_extent",
        "num_points",
        "dt",
        *expected,
    )
    for name, default in expected.items():
        assert params[name].kind is Parameter.KEYWORD_ONLY
        assert params[name].default == default


def test_complex_ginzburg_landau_signature():
    params = signature(spde.StochasticComplexGinzburgLandau).parameters
    expected = dict(
        mu=0.0,
        alpha=0.0,
        beta=0.0,
        g=1.0,
        order=2,
        dealiasing_fraction=0.5,
        sigma=0.1,
        mean_noise=False,
        noise_alpha=1.0,
        noise_spectrum=None,
        wick_variance=None,
    )
    assert tuple(params) == (
        "num_spatial_dims",
        "domain_extent",
        "num_points",
        "dt",
        *expected,
    )
    for name, default in expected.items():
        assert params[name].kind is Parameter.KEYWORD_ONLY
        assert params[name].default == default


def test_newell_whitehead_segel_signature():
    params = signature(spde.StochasticNewellWhiteheadSegel).parameters
    expected = dict(
        mu=0.0,
        g=3.0,
        order=2,
        dealiasing_fraction=0.5,
        sigma=0.1,
        mean_noise=False,
        noise_alpha=1.0,
        noise_spectrum=None,
        wick_variance=None,
    )
    assert tuple(params) == (
        "num_spatial_dims",
        "domain_extent",
        "num_points",
        "dt",
        *expected,
    )
    for name, default in expected.items():
        assert params[name].kind is Parameter.KEYWORD_ONLY
        assert params[name].default == default


def test_oregonator_signature():
    params = signature(spde.StochasticOregonator).parameters
    expected = dict(
        epsilon=0.05,
        f=2.5,
        q=0.002,
        phi=0.0,
        diffusivity=(1.0, 1.0),
        order=2,
        dealiasing_fraction=0.5,
        sigma=(1e-4, 1e-4),
        mean_noise=False,
        noise_alpha=2.0,
        noise_spectrum=None,
    )
    assert tuple(params) == (
        "num_spatial_dims",
        "domain_extent",
        "num_points",
        "dt",
        *expected,
    )
    for name, default in expected.items():
        assert params[name].kind is Parameter.KEYWORD_ONLY
        assert params[name].default == default


@pytest.mark.parametrize(
    ("module", "name"),
    [
        (spde, name)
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
        (spde.stepper, name)
        for name in ("Burgers", "generic", "reaction", "HeatEquation", "stochastic")
    ],
)
def test_removed_names_have_plain_attribute_errors(module, name):
    with pytest.raises(AttributeError) as exc:
        getattr(module, name)

    assert str(exc.value) == f"module {module.__name__!r} has no attribute {name!r}"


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
def test_removed_nonlinear_names_have_plain_attribute_errors(name):
    with pytest.raises(AttributeError) as exc:
        getattr(spde.nonlin_fun, name)

    assert str(exc.value) == (
        f"module 'exponax_spde.nonlin_fun' has no attribute {name!r}"
    )


def test_removed_stochastic_namespace():
    with pytest.raises(ModuleNotFoundError) as imported:
        import exponax_spde.stepper.stochastic  # noqa: F401

    assert imported.value.name == "exponax_spde.stepper.stochastic"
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
        ("wick_variance", None),
    ):
        assert params[name].kind == Parameter.KEYWORD_ONLY
        assert params[name].default is default or params[name].default == default
