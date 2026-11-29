"""Reflection helpers for endpoint-inclusive Neumann and Dirichlet grids."""

from typing import Literal as _Literal

import jax.numpy as _jnp
from jaxtyping import Array as _Array

__all__ = ["extend", "restrict", "project"]
_Parity = _Literal["even", "odd"]


def _sign(parity: _Parity) -> int:
    if parity not in ("even", "odd"):
        raise ValueError("parity must be 'even' or 'odd'.")
    return 1 if parity == "even" else -1


def project(u: _Array, parity: _Parity) -> _Array:
    """Project a channel-first periodic field onto the selected reflection parity."""
    if u.ndim < 2 or any(n == 0 for n in u.shape[1:]):
        raise ValueError("Expected a nonempty channel-first spatial field.")
    sign = _sign(parity)
    for axis in range(1, u.ndim):
        reverse = (-_jnp.arange(u.shape[axis])) % u.shape[axis]
        reflected = _jnp.take(u, reverse, axis=axis)
        u = (u + sign * reflected) * 0.5
    return u


def _endpoints(field: _Array, axis: int) -> _Array:
    index = (slice(None),) * axis
    return field.at[(*index, 0)].set(0).at[(*index, -1)].set(0)


def extend(u_half: _Array, parity: _Parity) -> _Array:
    """Double each spatial grid by reflection, with channels on the first axis.

    Half-grid endpoints occur once on the periodic grid. For odd reflection,
    both endpoints on each axis are set to zero.
    """
    sign = _sign(parity)
    if u_half.ndim < 2 or any(n < 2 for n in u_half.shape[1:]):
        raise ValueError(
            "Expected a channel-first half grid with at least two endpoints."
        )
    for axis in range(1, u_half.ndim):
        if sign < 0:
            u_half = _endpoints(u_half, axis)
        interior = (slice(None),) * axis + (slice(1, -1),)
        reflected = sign * _jnp.flip(u_half[interior], axis=axis)
        u_half = _jnp.concatenate((u_half, reflected), axis=axis)
    return u_half


def restrict(u_full: _Array, parity: _Parity) -> _Array:
    """Take the endpoint-inclusive half grid of an even-sized periodic field."""
    sign = _sign(parity)
    if u_full.ndim < 2 or any(n < 2 or n % 2 for n in u_full.shape[1:]):
        raise ValueError(
            "Expected a channel-first periodic grid of positive even sizes."
        )
    slices = (slice(None), *(slice(0, n // 2 + 1) for n in u_full.shape[1:]))
    u_half = u_full[slices]
    if sign < 0:
        for axis in range(1, u_half.ndim):
            u_half = _endpoints(u_half, axis)
    return u_half
