"""Migration message for the former stepper namespace. Remove in v0.4.0."""

from . import _STOCHASTIC_MOVED

raise ImportError(_STOCHASTIC_MOVED)
