from dataclasses import FrozenInstanceError
from inspect import Parameter, signature
from pathlib import Path
from types import ModuleType

import exponax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import exponax_spde as spde

ROOT_API = [
    "LatticeCounterterm",
    "MLMCResult",
    "OregonatorLightProcess",
    "StochasticAdvectionDiffusion",
    "StochasticAllenCahn",
    "StochasticBenjaminBonaMahony",
    "StochasticBrusselator",
    "StochasticBurgers",
    "StochasticCahnHilliard",
    "StochasticComplexGinzburgLandau",
    "StochasticDiffusion",
    "StochasticFisherKPP",
    "StochasticGenericStepper",
    "StochasticGrayScott",
    "StochasticKolmogorovFlowVorticity",
    "StochasticKortewegDeVries",
    "StochasticKuramotoSivashinsky",
    "StochasticKuramotoSivashinskyConservative",
    "StochasticNavierStokesVorticity",
    "StochasticNewellWhiteheadSegel",
    "StochasticOregonator",
    "StochasticOstrovsky",
    "StochasticQuasiGeostrophic",
    "StochasticRayleighBenard",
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
    "lattice_counterterm",
    "mlmc",
    "wrap_additive",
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
    "water_waves",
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
                "StochasticBenjaminBonaMahony",
                "StochasticBrusselator",
                "StochasticBurgers",
                "StochasticCahnHilliard",
                "StochasticComplexGinzburgLandau",
                "StochasticDiffusion",
                "StochasticFisherKPP",
                "StochasticGenericStepper",
                "StochasticGrayScott",
                "StochasticKolmogorovFlowVorticity",
                "StochasticKortewegDeVries",
                "StochasticKuramotoSivashinsky",
                "StochasticKuramotoSivashinskyConservative",
                "StochasticNavierStokesVorticity",
                "StochasticNewellWhiteheadSegel",
                "StochasticOregonator",
                "StochasticOstrovsky",
                "StochasticQuasiGeostrophic",
                "StochasticRayleighBenard",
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
                "PreconditionedSampler",
                "StochasticGenericStepper",
                "adaptive_rollout",
                "lattice_counterterm",
                "mlmc",
                "wrap_additive",
            ],
        ),
        (spde.nonlin_fun, ["TamedPolynomialNonlinearFun"]),
        (
            spde.water_waves,
            [
                "ursell_number",
                "limiting_height",
                "individual_waves",
                "kdv_cnoidal_wave",
                "bbm_cnoidal_wave",
            ],
        ),
    ],
)
def test_public_namespace(module, exports):
    assert module.__all__ == exports
    public = {name for name in dir(module) if not name.startswith("_")}
    assert public == set(exports) - {"__version__"}

    for name in exports:
        moved = name in {"MLMCResult", "StochasticGenericStepper"}
        if module is spde.experimental and moved:
            with pytest.warns(DeprecationWarning, match="v0.9.0"):
                value = getattr(module, name)
        else:
            value = getattr(module, name)
        if name == "__version__":
            assert isinstance(value, str)
        else:
            origin = (
                value.__name__ if isinstance(value, ModuleType) else value.__module__
            )
            assert origin.startswith("exponax_spde."), name


def test_linear_additive_graduation_is_bitwise():
    """Both entry points must preserve the same keyed update and raw increments."""
    stock = exponax.stepper.generic.GeneralLinearStepper(
        1, 2 * np.pi, 9, 0.125, linear_coefficients=(-0.1, 0.5, 0.2)
    )
    options = dict(sigma=0.25, mean_noise=True)
    core = spde.wrap_additive(stock, **options)
    with pytest.warns(DeprecationWarning, match=r"exponax_spde\.wrap_additive"):
        legacy = spde.experimental.wrap_additive(stock, **options)
    with pytest.warns(DeprecationWarning, match="v0.9.0"):
        assert spde.experimental.StochasticGenericStepper is type(core)
    assert type(core) is type(legacy) is spde.StochasticGenericStepper

    @jax.jit
    def update(stepper, state, key):
        next_key, other_key = jax.random.split(key)
        kick = stepper.sample_increment(next_key)
        other = stepper.sample_increment(other_key)
        replay = stepper.step_with_increment(jnp.fft.rfft(state), kick)
        coarse = stepper.coarsen_increments(jnp.stack((kick, other)))
        return stepper.step(state, key=next_key), kick, replay, coarse

    u = jnp.cos(2 * jnp.pi * jnp.arange(9)[None, :] / 9)
    key = jax.random.key(126246001)
    for actual, expected in zip(
        update(core, u, key), update(legacy, u, key), strict=True
    ):
        assert actual.dtype == expected.dtype
        assert np.asarray(actual).tobytes() == np.asarray(expected).tobytes()


def test_polynomial_additive_wrapper_stays_experimental(recwarn):
    stock = exponax.stepper.generic.GeneralPolynomialStepper(1, 2 * np.pi, 9, 0.125)
    options = dict(sigma=0.25, mean_noise=True)
    with pytest.raises(ValueError, match=r"exponax_spde\.experimental\.wrap_additive"):
        spde.wrap_additive(stock, **options)
    wrapped = spde.experimental.wrap_additive(stock, **options)
    assert isinstance(wrapped, spde.StochasticGenericStepper)
    assert not any(issubclass(item.category, DeprecationWarning) for item in recwarn)


def test_lattice_counterterm_graduation_is_bitwise():
    """The new path supplies the same frozen finite-lattice variance record."""
    options = dict(
        num_spatial_dims=2,
        domain_extent=2 * np.pi,
        num_points=15,
        sigma=0.3,
        diffusivity=0.5,
        mass=1.0,
    )
    core = spde.lattice_counterterm(**options)
    with pytest.warns(DeprecationWarning, match=r"exponax_spde\.lattice_counterterm"):
        legacy = spde.experimental.lattice_counterterm(**options)
    assert type(core) is type(legacy) is spde.LatticeCounterterm
    assert core == legacy
    for field in ("variance", "divergent_part", "finite_part"):
        assert (
            np.float64(getattr(core, field)).tobytes()
            == np.float64(getattr(legacy, field)).tobytes()
        )
    with pytest.raises(FrozenInstanceError):
        core.variance = 0.0


def test_mlmc_graduation_is_bitwise():
    """Both names give the same result, and its type has one definition."""

    def stepper(dt):
        return spde.StochasticDiffusion(1, 2 * np.pi, 9, dt, sigma=0.1)

    def field(_):
        return jnp.zeros((1, 9))

    options = dict(
        t_final=0.25, h0=0.25, target_rmse=0.2, key=jax.random.key(0), pilot_paths=128
    )
    calls = stepper, field, lambda u: jnp.mean(u**2)
    core = spde.mlmc(*calls, **options)
    with pytest.warns(DeprecationWarning, match=r"exponax_spde\.mlmc"):
        assert spde.experimental.mlmc(*calls, **options) == core
    with pytest.warns(DeprecationWarning, match=r"exponax_spde\.MLMCResult"):
        assert spde.experimental.MLMCResult is type(core)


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
        scheme="etdrk",
        reaction_substeps=None,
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


def test_every_public_object_has_a_reference_entry():
    docs = Path(__file__).resolve().parents[1] / "docs"
    pages = "".join(page.read_text(encoding="utf-8") for page in docs.rglob("*.md"))
    missing = [
        name
        for name in ROOT_API
        if name != "__version__"
        and not isinstance(getattr(spde, name), ModuleType)
        and f"::: exponax_spde.{name}\n" not in pages
    ]
    assert not missing
