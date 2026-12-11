"""Spectral noise weights for periodic and cell-centred bounded grids."""

import math as _math
from itertools import product as _product
from operator import index as _index

import equinox as _eqx
import jax as _jax
import jax.numpy as _jnp
from jaxtyping import Array

__all__ = ["Matern", "Band", "Conservative", "Modes", "Spectrum"]


class Matern(_eqx.Module):
    r"""Normalised Whittle–Matérn spectrum $q_k=(1+\ell^2|k|^2)^{-\alpha}$.

    Args:
        alpha: Non-negative exponent. The power decays with exponent $2\alpha$.
        length_scale: Positive physical correlation scale $\ell$.
    """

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

    def __call__(self, k_squared: Array) -> Array:
        """Evaluate the power weight at squared physical wavenumbers."""
        return (1.0 + self.length_scale**2 * k_squared) ** (-self.alpha)


class Band(_eqx.Module):
    """Unit power on a closed shell of physical wavenumbers.

    The interval endpoints are included up to floating-point rounding on $|k|^2$.

    Args:
        k_min: Lower physical wavenumber.
        k_max: Upper physical wavenumber.
    """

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

    def __call__(self, k_squared: Array) -> Array:
        """Evaluate the power weight at squared physical wavenumbers."""
        k_squared = _jnp.asarray(k_squared, dtype=_jnp.result_type(k_squared, 1.0))
        tol = 4 * _jnp.finfo(k_squared.dtype).eps
        lower = _jnp.asarray(self.k_min, dtype=k_squared.dtype) ** 2 * (1 - tol)
        upper = _jnp.asarray(self.k_max, dtype=k_squared.dtype) ** 2 * (1 + tol)
        return ((k_squared >= lower) & (k_squared <= upper)).astype(k_squared.dtype)


class Conservative(_eqx.Module):
    r"""Spectrum $q_k=|k|^2q_k^{\rm inner}$ of a random flux divergence.

    The constant mode has zero power. The decay exponent is the inner
    exponent minus two.

    Args:
        inner: Matérn or band spectrum of the isotropic flux.

    Restrictions
    A single gradient-power factor is implemented over Matérn or Band, not directional
    or nested spectra.
    """

    inner: Matern | Band

    def __init__(self, inner: Matern | Band):
        if not isinstance(inner, (Matern, Band)):
            raise TypeError(
                "Conservative requires a Matern or Band spectrum. [structural] The "
                "conservative spectrum is defined here by applying one gradient-power "
                "factor to Matérn or Band. See "
                "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
            )
        self.inner = inner

    @property
    def decay_exponent(self) -> float:
        """The two derivatives in the power weight reduce decay by two."""
        return self.inner.decay_exponent - 2

    def __call__(self, k_squared: Array) -> Array:
        """Evaluate |k|² times the inner spectrum, with zero DC."""
        return k_squared * self.inner(k_squared)


class Modes(_eqx.Module):
    """Power on explicit integer wave indices and their sign reflections.

    By default every sign combination has the same weight. Set
    `reflect=False` on a periodic grid to force only each listed wavevector
    and its antipode, the pair required for a real field.
    On bounded grids, use non-negative indices for Neumann conditions and
    positive indices for Dirichlet conditions.

    Args:
        indices (Iterable[tuple[int, ...]]): Integer tuples of equal dimension.
        weights (Array | None): Non-negative power per tuple. Defaults to unit powers.
        reflect (bool): Include independent reflections of each axis.

    Restrictions
    Each stored Fourier direction must have one unambiguous weight, including at the
    Nyquist boundary. Explicit spectral selection replaces the default Matérn
    parameterisation.
    """

    indices: tuple[tuple[int, ...], ...] = _eqx.field(static=True)
    reflect: bool = _eqx.field(static=True)
    weights: tuple[float, ...]

    def __init__(self, indices, weights=None, *, reflect: bool = True):
        try:
            indices = tuple(tuple(_index(i) for i in mode) for mode in indices)
        except TypeError as error:
            raise ValueError("Modes requires integer wave-index tuples.") from error
        if (
            not indices
            or not indices[0]
            or any(len(m) != len(indices[0]) for m in indices)
        ):
            raise ValueError("Modes requires nonempty tuples of the same dimension.")
        if reflect:
            indices = tuple(tuple(abs(k) for k in mode) for mode in indices)
        else:
            indices = tuple(
                tuple(-k for k in mode)
                if next((k for k in reversed(mode) if k), 0) < 0
                else mode
                for mode in indices
            )
        if len(set(indices)) != len(indices):
            raise ValueError(
                "Supply each sign-reflected mode family only once."
                if reflect
                else "Supply each directional mode and its antipode only once."
            )
        weights = (1.0,) * len(indices) if weights is None else tuple(weights)
        if len(weights) != len(indices):
            raise ValueError("Modes requires one weight per index tuple.")
        for weight in weights:
            if not isinstance(weight, _jax.core.Tracer) and (
                not _math.isfinite(weight) or weight < 0
            ):
                raise ValueError("Modes weights must be finite and non-negative.")
        self.indices = indices
        self.reflect = reflect
        self.weights = weights

    @property
    def decay_exponent(self) -> float:
        """Finite spectral support gives infinitely fast decay."""
        return _math.inf

    def __call__(self, k_squared: Array) -> Array:
        """Evaluate on a channel-first rFFT grid of physical wavenumbers."""
        shape = k_squared.shape[1:]
        if not shape or len(self.indices[0]) != len(shape):
            raise ValueError("Modes index dimension must match the Fourier grid.")
        bounds = tuple(n // 2 for n in shape[:-1]) + (shape[-1] - 1,)
        positions, owners = [], []
        for owner, mode in enumerate(self.indices):
            if any(abs(k) > bound for k, bound in zip(mode, bounds, strict=True)):
                raise ValueError(f"Modes index {mode} is out of bounds for the grid.")
            if self.reflect:
                axes = [
                    sorted({k, (-k) % n})
                    for k, n in zip(mode[:-1], shape[:-1], strict=True)
                ]
                stored = _product(*axes, (mode[-1],))
            elif len(shape) == 1:
                stored = (mode,)
            else:
                # The last axis of the square grid is compressed. On its
                # DC and even Nyquist faces, store both antipodes.
                full_shape = (*shape[:-1], shape[0])
                antipodes = {
                    tuple((sign * k) % n for k, n in zip(mode, full_shape, strict=True))
                    for sign in (-1, 1)
                }
                stored = sorted(p for p in antipodes if p[-1] <= bounds[-1])
            for position in stored:
                positions.append(position)
                owners.append(owner)
        if not self.reflect and len(set(positions)) != len(positions):
            raise ValueError(
                "Directional modes alias to the same mode on this grid. [structural] "
                "Each stored Fourier mode must have exactly one unambiguous supplied "
                "power. See "
                "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
            )
        coordinates = tuple(_jnp.asarray(axis) for axis in zip(*positions, strict=True))
        values = _jnp.asarray(self.weights, dtype=k_squared.dtype)[_jnp.asarray(owners)]
        return _jnp.zeros_like(k_squared).at[(slice(None), *coordinates)].set(values)


Spectrum = Matern | Band | Conservative | Modes


def _resolve_spectrum(
    noise_alpha: float,
    spectrum: Spectrum | None,
    *,
    conservative: bool = False,
    default_alpha: float = 1.0,
) -> Spectrum:
    if spectrum is None:
        matern = Matern(noise_alpha)
        return Conservative(matern) if conservative else matern
    if isinstance(noise_alpha, _jax.core.Tracer) or noise_alpha != default_alpha:
        raise ValueError(
            "noise_alpha must stay at its default with noise_spectrum. [structural] "
            "Use one parameterisation so that covariance has a single source. See "
            "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
        )
    if not isinstance(spectrum, (Matern, Band, Conservative, Modes)):
        raise TypeError("noise_spectrum must be a Matern, Band, Conservative or Modes.")
    return spectrum
