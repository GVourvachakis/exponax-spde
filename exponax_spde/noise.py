"""Fourier spectra for stochastic steppers on periodic grids."""

import math as _math

import equinox as _eqx
import jax as _jax
import jax.numpy as _jnp
from jaxtyping import Array as _Array

__all__ = ["Matern", "Band", "Conservative"]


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
        k = _jnp.sqrt(k_squared)
        return ((k >= self.k_min) & (k <= self.k_max)).astype(k.dtype)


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


_Spectrum = Matern | Band | Conservative


def _resolve_spectrum(
    noise_alpha: float, spectrum: _Spectrum | None, *, conservative: bool = False
) -> _Spectrum:
    if spectrum is None:
        matern = Matern(noise_alpha)
        return Conservative(matern) if conservative else matern
    if isinstance(noise_alpha, _jax.core.Tracer) or noise_alpha != 1.0:
        raise ValueError("noise_alpha must stay at its default with noise_spectrum.")
    if not isinstance(spectrum, (Matern, Band, Conservative)):
        raise TypeError("noise_spectrum must be a Matern, Band or Conservative.")
    return spectrum
