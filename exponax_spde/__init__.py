"""Stochastic PDE solvers and utilities for exponax."""

from importlib.metadata import version as _distribution_version

from . import bounded, experimental, functionals, noise, nonlin_fun, stepper, symmetry
from ._diagnostics import (
    richardson_weak_extrapolation,
    stochastic_structure_factor,
    structure_factor,
)
from ._rollout import stochastic_ensemble_rollout, stochastic_rollout
from ._splitting import strang_split_step
from ._warnings import NoiseRegularityWarning, SchemeScopeWarning, TamingOrderWarning
from .nonlin_fun import TamedPolynomialNonlinearFun
from .stepper import (
    StochasticAdvectionDiffusion,
    StochasticAllenCahn,
    StochasticBrusselator,
    StochasticBurgers,
    StochasticCahnHilliard,
    StochasticComplexGinzburgLandau,
    StochasticDiffusion,
    StochasticFisherKPP,
    StochasticGrayScott,
    StochasticKolmogorovFlowVorticity,
    StochasticKuramotoSivashinsky,
    StochasticKuramotoSivashinskyConservative,
    StochasticNavierStokesVorticity,
    StochasticNewellWhiteheadSegel,
    StochasticOregonator,
    StochasticReactionDiffusion,
    StochasticReactionDiffusionSystem,
    StochasticRealGinzburgLandau,
    StochasticSwiftHohenberg,
    StochasticVectorBurgers,
    StochasticWave,
)

__version__ = _distribution_version("exponax-spde")

__all__ = [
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
    "StochasticKuramotoSivashinsky",
    "StochasticKuramotoSivashinskyConservative",
    "StochasticNavierStokesVorticity",
    "StochasticNewellWhiteheadSegel",
    "StochasticOregonator",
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
