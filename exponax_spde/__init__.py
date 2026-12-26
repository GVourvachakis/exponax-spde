"""Stochastic PDE solvers and utilities for exponax."""

from importlib.metadata import version as _distribution_version

from . import (
    bounded,
    experimental,
    functionals,
    noise,
    nonlin_fun,
    stepper,
    symmetry,
    water_waves,
)
from ._counterterm import LatticeCounterterm, lattice_counterterm
from ._diagnostics import (
    richardson_weak_extrapolation,
    stochastic_structure_factor,
    structure_factor,
)
from ._generic import wrap_additive
from ._mlmc import MLMCResult, mlmc
from ._oregonator_light import OregonatorLightProcess, oregonator_light_rollout
from ._rollout import stochastic_ensemble_rollout, stochastic_rollout
from ._splitting import strang_split_step
from ._warnings import NoiseRegularityWarning, SchemeScopeWarning, TamingOrderWarning
from .nonlin_fun import TamedPolynomialNonlinearFun
from .stepper import (
    StochasticAdvectionDiffusion,
    StochasticAllenCahn,
    StochasticBenjaminBonaMahony,
    StochasticBrusselator,
    StochasticBurgers,
    StochasticCahnHilliard,
    StochasticComplexGinzburgLandau,
    StochasticDiffusion,
    StochasticFisherKPP,
    StochasticGenericStepper,
    StochasticGrayScott,
    StochasticKolmogorovFlowVorticity,
    StochasticKortewegDeVries,
    StochasticKuramotoSivashinsky,
    StochasticKuramotoSivashinskyConservative,
    StochasticNavierStokesVorticity,
    StochasticNewellWhiteheadSegel,
    StochasticOregonator,
    StochasticOstrovsky,
    StochasticQuasiGeostrophic,
    StochasticRayleighBenard,
    StochasticReactionDiffusion,
    StochasticReactionDiffusionSystem,
    StochasticRealGinzburgLandau,
    StochasticSwiftHohenberg,
    StochasticVectorBurgers,
    StochasticWave,
)

__version__ = _distribution_version("exponax-spde")

__all__ = [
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
