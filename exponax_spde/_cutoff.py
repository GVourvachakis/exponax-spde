"""Construction-time warning for unstable modes outside the dealiasing cutoff."""

import jax
import numpy as np
from exponax import spectral

from ._warnings import _warn_at_caller

_CUTOFF_URL = "https://gvourvachakis.github.io/exponax-spde/schemes/#dealiasing-cutoff"


def _concrete(*values):
    return not any(isinstance(v, jax.core.Tracer) for v in jax.tree.leaves(values))


def _nonlinear_fraction(fraction, *coefficients):
    if _concrete(coefficients) and any(c != 0 for c in coefficients):
        return fraction
    return None


def _smallest_count(fraction, index):
    # The mask keeps index j when j <= fraction * count - 1.
    return int(np.ceil((index + 1) / max(float(fraction), 1e-9) - 1e-9))


def _warn_unstable_modes(rates, kept, modes, spacings, smallest_grid):
    """Warn if `kept` drops a growing mode. The last axis of `rates` is modal."""
    growth = rates.real.max(axis=-1)
    # A neutral mode carries round-off of either sign and does not grow.
    scale = np.abs(rates).max(axis=-1) + max(growth.max(), 0)
    unstable = np.nonzero(growth > 64 * np.finfo(growth.dtype).eps * scale)
    indices = np.stack([axis[i] for axis, i in zip(modes, unstable, strict=True)])
    kept = np.asarray(kept)
    lost = ~kept[unstable]
    if not lost.any():
        return
    waves = indices[:, lost] * np.asarray(spacings)[:, None]
    cutoffs = [
        axis[i].max(initial=0) * spacing
        for axis, i, spacing in zip(modes, np.nonzero(kept), spacings, strict=True)
    ]
    cutoff = " and ".join(dict.fromkeys(f"{value:.6g}" for value in cutoffs))
    _warn_at_caller(
        "Largest unstable wavenumber outside the dealiasing cutoff is "
        f"|k|={np.linalg.norm(waves, axis=0).max():.6g}. The cutoff is {cutoff} per "
        "axis. The smallest grid retaining these modes has "
        f"{smallest_grid(indices.max(axis=1))}. See {_CUTOFF_URL}.",
        UserWarning,
    )


def _warn_periodic_cutoff(symbol, fraction, n, length, *parameters, block=False):
    if fraction is None or not _concrete(symbol, fraction, length, parameters):
        return
    values = np.asarray(symbol)
    rates = np.linalg.eigvals(values) if block else np.moveaxis(values, 0, -1)
    d, axis = rates.ndim - 1, np.arange(n)
    _warn_unstable_modes(
        rates,
        spectral.low_pass_filter_mask(d, n, cutoff=fraction * (n // 2) - 1)[0],
        (np.minimum(axis, n - axis),) * (d - 1) + (np.arange(n // 2 + 1),),
        (2 * np.pi / length,) * d,
        lambda top: f"{2 * _smallest_count(fraction, top.max())} points per axis",
    )


def _warn_bounded_cutoff(symbol, fraction, mask, length, low, *parameters):
    if fraction is None or not _concrete(symbol, fraction, length, parameters):
        return
    rates = np.moveaxis(np.asarray(symbol), 0, -1)
    d, m = rates.ndim - 1, rates.shape[0]
    _warn_unstable_modes(
        rates,
        mask[0],
        (np.arange(low, low + m),) * d,
        (np.pi / length,) * d,
        lambda top: f"{_smallest_count(fraction, top.max())} points per axis",
    )
