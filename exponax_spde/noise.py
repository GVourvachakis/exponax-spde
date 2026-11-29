"""Fourier spectra for stochastic steppers on periodic grids."""

import math as _math
from itertools import product as _product
from operator import index as _index

import equinox as _eqx
import jax as _jax
import jax.numpy as _jnp
from jaxtyping import Array as _Array

__all__ = ["Matern", "Band", "Conservative", "Modes"]


class Matern(_eqx.Module):
    """Normalised Whittle–Matérn spectrum with physical length scale."""

    alpha: float
    length_scale: float

    def __init__(self, alpha: float, length_scale: float = 1.0):
        if not isinstance(alpha, _jax.core.Tracer) and not (alpha >= 0):
            raise ValueError("Matérn alpha must be non-negative.")
        if not isinstance(length_scale, _jax.core.Tracer) and not (
            _math.isfinite(length_scale) and length_scale > 0
        ):
            raise ValueError("Matérn length_scale must be finite and positive.")
        self.alpha = alpha
        self.length_scale = length_scale

    @property
    def decay_exponent(self) -> float:
        """High-wavenumber exponent of the power spectrum."""
        return 2 * self.alpha

    def __call__(self, k_squared: _Array) -> _Array:
        """Evaluate the power weight at squared physical wavenumbers."""
        return (1.0 + self.length_scale**2 * k_squared) ** (-self.alpha)


class Band(_eqx.Module):
    """Unit power on a closed shell of physical wavenumbers."""

    k_min: float
    k_max: float

    def __init__(self, k_min: float, k_max: float):
        if not any(isinstance(k, _jax.core.Tracer) for k in (k_min, k_max)) and not (
            0 <= k_min <= k_max < _math.inf
        ):
            raise ValueError("Band bounds must satisfy 0 <= k_min <= k_max < infinity.")
        self.k_min = k_min
        self.k_max = k_max

    @property
    def decay_exponent(self) -> float:
        """Finite spectral support gives faster decay than any power."""
        return _math.inf

    def __call__(self, k_squared: _Array) -> _Array:
        """Evaluate the power weight at squared physical wavenumbers."""
        k_squared = _jnp.asarray(k_squared, dtype=_jnp.result_type(k_squared, 1.0))
        tol = 4 * _jnp.finfo(k_squared.dtype).eps
        lower = _jnp.asarray(self.k_min, dtype=k_squared.dtype) ** 2 * (1 - tol)
        upper = _jnp.asarray(self.k_max, dtype=k_squared.dtype) ** 2 * (1 + tol)
        return ((k_squared >= lower) & (k_squared <= upper)).astype(k_squared.dtype)


class Conservative(_eqx.Module):
    """Divergence of an isotropic random flux with Matérn or band weights."""

    inner: Matern | Band

    def __init__(self, inner: Matern | Band):
        if not isinstance(inner, (Matern, Band)):
            raise TypeError("Conservative requires a Matern or Band spectrum.")
        self.inner = inner

    @property
    def decay_exponent(self) -> float:
        """The two derivatives in the power weight reduce decay by two."""
        return self.inner.decay_exponent - 2

    def __call__(self, k_squared: _Array) -> _Array:
        """Evaluate |k|² times the inner spectrum, with zero DC."""
        return k_squared * self.inner(k_squared)


class Modes(_eqx.Module):
    """Power weights on explicit Fourier index tuples and their sign reflections.

    Provide one weight per input tuple, in input order. Tuples differing only
    by sign identify the same family; supply each family once.
    """

    indices: tuple[tuple[int, ...], ...] = _eqx.field(static=True)
    weights: tuple[float, ...]

    def __init__(self, indices, weights=None):
        try:
            indices = tuple(tuple(abs(_index(i)) for i in mode) for mode in indices)
        except TypeError as error:
            raise ValueError("Modes requires integer wave-index tuples.") from error
        if (
            not indices
            or not indices[0]
            or any(len(m) != len(indices[0]) for m in indices)
        ):
            raise ValueError("Modes requires nonempty tuples of the same dimension.")
        if len(set(indices)) != len(indices):
            raise ValueError("Supply each sign-reflected mode family only once.")
        weights = (1.0,) * len(indices) if weights is None else tuple(weights)
        if len(weights) != len(indices):
            raise ValueError("Modes requires one weight per index tuple.")
        for weight in weights:
            if not isinstance(weight, _jax.core.Tracer) and (
                not _math.isfinite(weight) or weight < 0
            ):
                raise ValueError("Modes weights must be finite and non-negative.")
        self.indices = indices
        self.weights = weights

    @property
    def decay_exponent(self) -> float:
        """Finite spectral support gives infinitely fast decay."""
        return _math.inf

    def __call__(self, k_squared: _Array) -> _Array:
        """Evaluate on a channel-first rFFT grid of physical wavenumbers."""
        shape = k_squared.shape[1:]
        if not shape or len(self.indices[0]) != len(shape):
            raise ValueError("Modes index dimension must match the Fourier grid.")
        bounds = tuple(n // 2 for n in shape[:-1]) + (shape[-1] - 1,)
        positions, owners = [], []
        for owner, mode in enumerate(self.indices):
            if any(k > bound for k, bound in zip(mode, bounds, strict=True)):
                raise ValueError(f"Modes index {mode} is out of bounds for the grid.")
            axes = [
                sorted({k, (-k) % n})
                for k, n in zip(mode[:-1], shape[:-1], strict=True)
            ]
            for position in _product(*axes, (mode[-1],)):
                positions.append(position)
                owners.append(owner)
        coordinates = tuple(_jnp.asarray(axis) for axis in zip(*positions, strict=True))
        values = _jnp.asarray(self.weights, dtype=k_squared.dtype)[_jnp.asarray(owners)]
        return _jnp.zeros_like(k_squared).at[(slice(None), *coordinates)].set(values)


_Spectrum = Matern | Band | Conservative | Modes


def _resolve_spectrum(
    noise_alpha: float,
    spectrum: _Spectrum | None,
    *,
    conservative: bool = False,
    default_alpha: float = 1.0,
) -> _Spectrum:
    if spectrum is None:
        matern = Matern(noise_alpha)
        return Conservative(matern) if conservative else matern
    if isinstance(noise_alpha, _jax.core.Tracer) or noise_alpha != default_alpha:
        raise ValueError("noise_alpha must stay at its default with noise_spectrum.")
    if not isinstance(spectrum, (Matern, Band, Conservative, Modes)):
        raise TypeError("noise_spectrum must be a Matern, Band, Conservative or Modes.")
    return spectrum
