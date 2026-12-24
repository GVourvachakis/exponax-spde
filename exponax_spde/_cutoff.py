"""Construction-time checks for unstable modes excluded from nonlinear drift."""

from math import floor, pi
from sys import maxsize

import jax
import numpy as np

from ._warnings import _warn_at_caller

_CUTOFF_URL = "https://gvourvachakis.github.io/exponax-spde/schemes/#dealiasing-cutoff"


def _concrete(*values):
    return not any(isinstance(v, jax.core.Tracer) for v in jax.tree.leaves(values))


def _nonlinear_fraction(fraction, *coefficients):
    if _concrete(coefficients) and any(c != 0 for c in coefficients):
        return fraction
    return None


def _host_fraction(fraction):
    if isinstance(fraction, (jax.Array, np.ndarray)):
        value = np.asarray(fraction)
        return value if np.issubdtype(value.dtype, np.floating) else float(value)
    return fraction


def _cutoff_index(fraction, count):
    dtype = np.float64 if jax.config.x64_enabled else np.float32
    if isinstance(fraction, np.ndarray) and count <= float(
        np.finfo(fraction.dtype).max
    ):
        scalar = fraction.dtype.type
        width = fraction * scalar(count) - scalar(1)
    else:
        width = float(fraction) * count - 1
    return floor(float(dtype(width)))


def _minimum_count(fraction, mode, limit):
    # Search the actual rounded cutoff, without dividing by the fraction.
    if _cutoff_index(fraction, limit) < mode:
        return None
    left, right = 1, limit
    while left < right:
        mid = (left + right) // 2
        if _cutoff_index(fraction, mid) < mode:
            left = mid + 1
        else:
            right = mid
    return left


def _warn_unstable_modes(growth, modes, cutoffs, spacings, minimum_grid):
    indices = np.nonzero(np.asarray(growth) > 0)
    coordinates = np.stack([axis[i] for axis, i in zip(modes, indices, strict=True)])
    excluded = np.any(coordinates > np.asarray(cutoffs)[:, None], axis=0)
    if not np.any(excluded):
        return

    wavenumbers = coordinates[:, excluded] * np.asarray(spacings)[:, None]
    largest = float(np.max(np.linalg.norm(wavenumbers, axis=0)))
    cutoff = cutoffs[0] if len(set(cutoffs)) == 1 else cutoffs
    minimum = None if minimum_grid is None else minimum_grid(coordinates.max(axis=1))
    if minimum is None:
        grid = "No representable grid size retains these modes at this fraction."
    else:
        grid = f"The smallest grid retaining these modes has {minimum}."
    _warn_at_caller(
        "Largest unstable wavenumber outside the dealiasing cutoff "
        f"is |k|={largest:.6g}. "
        f"The cutoff is {cutoff} in per-axis mode indices. {grid} See {_CUTOFF_URL}.",
        UserWarning,
    )


def _warn_periodic_cutoff(symbol, fraction, n, length, *parameters, block=False):
    if fraction is None or not _concrete(symbol, fraction, length, parameters):
        return
    if not np.isfinite(fraction):
        return
    fraction = _host_fraction(fraction)

    def minimum_grid(modes):
        half = _minimum_count(fraction, max(modes), maxsize // 2)
        if half is None:
            return None
        points = 2 * half
        return f"{points} points per axis" if len(modes) > 1 else f"{points} points"

    values = np.asarray(symbol)
    growth = (
        np.linalg.eigvals(values).real.max(axis=-1)
        if block
        else values.real.max(axis=0)
    )
    axis = np.arange(n)
    modes = (np.minimum(axis, n - axis),) * (growth.ndim - 1) + (np.arange(n // 2 + 1),)
    _warn_unstable_modes(
        growth,
        modes,
        (_cutoff_index(fraction, n // 2),) * growth.ndim,
        (2 * pi / length,) * growth.ndim,
        minimum_grid if fraction > 0 else None,
    )


def _warn_bounded_cutoff(symbol, fraction, n, length, low, *parameters):
    if fraction is None or not _concrete(symbol, fraction, length, parameters):
        return
    if not np.isfinite(fraction):
        return
    fraction = _host_fraction(fraction)

    def minimum_grid(modes):
        largest = int(max(modes))
        count = _minimum_count(fraction, largest, maxsize)
        if count is None:
            return None
        points = max(largest - low + 1, count)
        return f"{points} points per axis" if len(modes) > 1 else f"{points} points"

    growth = np.asarray(symbol).real.max(axis=0)
    _warn_unstable_modes(
        growth,
        (np.arange(low, low + n),) * growth.ndim,
        (_cutoff_index(fraction, n),) * growth.ndim,
        (pi / length,) * growth.ndim,
        minimum_grid if fraction > 0 else None,
    )
