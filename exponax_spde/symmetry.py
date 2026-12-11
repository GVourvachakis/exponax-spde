"""Reflection helpers for endpoint-inclusive Neumann and Dirichlet grids."""

from typing import Literal as _Literal

import jax.numpy as _jnp
from jaxtyping import Array

__all__ = ["extend", "restrict", "project", "Parity"]
Parity = _Literal["even", "odd"]


def _sign(parity: Parity) -> int:
    if parity not in ("even", "odd"):
        raise ValueError("parity must be 'even' or 'odd'.")
    return 1 if parity == "even" else -1


def project(u: Array, parity: Parity) -> Array:
    """Project a periodic field onto the requested reflection parity.

    Args:
        u: Channel-first field on the full grid.
        parity: Even for reflection without a sign change, or odd for a sign change.

    Returns:
        Field of the same shape, projected on each spatial axis.
    """
    if u.ndim < 2 or any(n == 0 for n in u.shape[1:]):
        raise ValueError("Expected a nonempty channel-first spatial field.")
    sign = _sign(parity)
    for axis in range(1, u.ndim):
        reverse = (-_jnp.arange(u.shape[axis])) % u.shape[axis]
        reflected = _jnp.take(u, reverse, axis=axis)
        u = (u + sign * reflected) * 0.5
    return u


def _endpoints(field: Array, axis: int) -> Array:
    index = (slice(None),) * axis
    return field.at[(*index, 0)].set(0).at[(*index, -1)].set(0)


def extend(u_half: Array, parity: Parity) -> Array:
    """Reflect an endpoint-inclusive half-grid field onto a periodic grid.

    Half-grid endpoints occur once per axis. Odd reflection sets them to zero.

    Args:
        u_half: Channel-first field, including both spatial endpoints.
        parity: Even or odd reflection on every spatial axis.

    Returns:
        Channel-first periodic field with twice the number of grid intervals.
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


def restrict(u_full: Array, parity: Parity) -> Array:
    """Take the endpoint-inclusive half of an even-sized periodic grid.

    Args:
        u_full: Channel-first periodic field.
        parity: Even keeps the endpoints, and odd sets them to zero.

    Returns:
        Channel-first half-grid field.

    Restrictions
    The reflected half grid is defined using endpoint pairs of an even periodic grid.
    """
    sign = _sign(parity)
    if u_full.ndim < 2 or any(n < 2 or n % 2 for n in u_full.shape[1:]):
        raise ValueError(
            "Expected a channel-first periodic grid of positive even sizes. "
            "[structural] The reflected half grid includes endpoint pairs from an "
            "even periodic extension. See "
            "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
        )
    slices = (slice(None), *(slice(0, n // 2 + 1) for n in u_full.shape[1:]))
    u_half = u_full[slices]
    if sign < 0:
        for axis in range(1, u_half.ndim):
            u_half = _endpoints(u_half, axis)
    return u_half
