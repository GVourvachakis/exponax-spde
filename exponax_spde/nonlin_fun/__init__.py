"""Nonlinear functions for stochastic steppers."""

from typing import NoReturn as _NoReturn

from ._tamed_polynomial import TamedPolynomialNonlinearFun

__all__ = ["TamedPolynomialNonlinearFun"]


# Migration messages for v0.3.0. Remove in v0.4.0.
_REMOVED = {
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
}


def __getattr__(name: str) -> _NoReturn:
    if name in _REMOVED:
        raise AttributeError(
            f"{__name__}.{name} has moved. Use exponax.nonlin_fun.{name}."
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
