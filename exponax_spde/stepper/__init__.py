"""Stochastic PDE steppers."""

from typing import NoReturn as _NoReturn

from ._advection_diffusion import StochasticAdvectionDiffusion
from ._allen_cahn import StochasticAllenCahn
from ._base import phi1
from ._burgers import StochasticBurgers
from ._diffusion import StochasticDiffusion
from ._kuramoto_sivashinsky import (
    StochasticKuramotoSivashinsky,
    StochasticKuramotoSivashinskyConservative,
)

__all__ = [
    "StochasticAdvectionDiffusion",
    "StochasticAllenCahn",
    "StochasticBurgers",
    "StochasticDiffusion",
    "StochasticKuramotoSivashinsky",
    "StochasticKuramotoSivashinskyConservative",
    "phi1",
]


_STOCHASTIC_MOVED = (
    "moved; use exponax_spde.stepper or exponax_spde.StochasticAllenCahn"
)


def __getattr__(name: str) -> _NoReturn:
    # Migration messages for v0.3.0. Remove in v0.4.0.
    if name == "stochastic":
        raise AttributeError(_STOCHASTIC_MOVED)
    if name in {"Burgers", "generic", "reaction", "HeatEquation"}:
        replacement = "Diffusion" if name == "HeatEquation" else name
        raise AttributeError(
            f"{__name__}.{name} has moved. Use exponax.stepper.{replacement}."
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
