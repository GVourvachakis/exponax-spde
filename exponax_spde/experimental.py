"""Experimental APIs whose signatures and behaviour may evolve."""

from functools import wraps as _wraps
from typing import TYPE_CHECKING as _TYPE_CHECKING

from exponax.stepper.generic import GeneralLinearStepper as _GeneralLinearStepper
from exponax.stepper.generic import (
    GeneralPolynomialStepper as _GeneralPolynomialStepper,
)
from jaxtyping import Array as _Array

from ._adaptive import AdaptiveRolloutResult, adaptive_rollout
from ._counterterm import lattice_counterterm as _lattice_counterterm
from ._generic import StochasticGenericStepper as _StochasticGenericStepper
from ._mlmc import MLMCResult, mlmc
from ._preconditioned_sampler import PreconditionedSampler
from ._warnings import _warn_at_caller
from .noise import Spectrum as _Spectrum

if _TYPE_CHECKING:
    from ._generic import StochasticGenericStepper as StochasticGenericStepper

__all__ = [
    "AdaptiveRolloutResult",
    "MLMCResult",
    "PreconditionedSampler",
    "StochasticGenericStepper",
    "adaptive_rollout",
    "lattice_counterterm",
    "mlmc",
    "wrap_additive",
]


def wrap_additive(
    stepper: _GeneralLinearStepper | _GeneralPolynomialStepper,
    *,
    sigma: float,
    mean_noise: bool,
    noise_spectrum: _Spectrum | None = None,
    linear_symbol: _Array | None = None,
) -> _StochasticGenericStepper:
    """Wrap a stock scalar polynomial drift and add an exact linear kick.

    During the transition, also accepts stock linear steppers with a
    deprecation warning. Use `exponax_spde.wrap_additive` for linear drift.
    """
    if type(stepper) is _GeneralLinearStepper:
        _warn_at_caller(
            "experimental.wrap_additive for linear steppers is deprecated "
            "and will be removed in v0.9.0. Use exponax_spde.wrap_additive.",
            DeprecationWarning,
        )
    return _StochasticGenericStepper(
        stepper,
        sigma=sigma,
        mean_noise=mean_noise,
        noise_spectrum=noise_spectrum,
        linear_symbol=linear_symbol,
    )


@_wraps(_lattice_counterterm)
def lattice_counterterm(*args, **kwargs):
    """Deprecated alias for `exponax_spde.lattice_counterterm`."""
    _warn_at_caller(
        "experimental.lattice_counterterm is deprecated and will be removed "
        "in v0.9.0. Use exponax_spde.lattice_counterterm.",
        DeprecationWarning,
    )
    return _lattice_counterterm(*args, **kwargs)


def __getattr__(name):
    if name == "StochasticGenericStepper":
        _warn_at_caller(
            "experimental.StochasticGenericStepper is deprecated and will be "
            "removed in v0.9.0. Use exponax_spde.StochasticGenericStepper.",
            DeprecationWarning,
        )
        return _StochasticGenericStepper
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
