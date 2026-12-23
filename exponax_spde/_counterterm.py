"""Finite-lattice variance of an isotropic stable Gaussian reference."""

from dataclasses import dataclass
from math import isfinite, log, pi
from operator import index

import jax.numpy as jnp
import numpy as np

from ._scope import _SCOPE_URL
from .noise import Band, Matern, Modes, Spectrum, _resolve_spectrum
from .stepper._allen_cahn import StochasticAllenCahn
from .stepper._diffusion import StochasticDiffusion


@dataclass(frozen=True)
class _NoiseProfile:
    sigma: float
    spectrum: Spectrum
    mean_noise: bool


@dataclass(frozen=True)
class _ReferenceSymbol:
    diffusivity: float
    mass: float


@dataclass(frozen=True)
class LatticeCounterterm:
    """Stationary point variance and the conventions used to compute it.

    The variance and both parts are in squared field units. The cutoff
    stores the signed Fourier indices on each axis. The noise profile
    records the amplitude, spectrum and mean switch, while the reference
    symbol records the diffusivity and positive mass. The domain extent
    and volume specify the box. The rFFT multiplicities give the orbit
    weights along the compressed axis in the stated basis.
    """

    variance: float
    cutoff: tuple[range, ...]
    noise_profile: _NoiseProfile
    reference_symbol: _ReferenceSymbol
    divergent_part: float | None
    finite_part: float | None
    domain_extent: float
    volume: float
    rfft_multiplicities: tuple[int, ...]
    basis: str = "real L²-orthonormal Fourier basis"


# Preserve the private name used by previously serialised results.
_LatticeCounterterm = LatticeCounterterm


def lattice_counterterm(
    stepper: StochasticAllenCahn | StochasticDiffusion | None = None,
    *,
    diffusivity: float,
    mass: float,
    num_spatial_dims: int | None = None,
    domain_extent: float | None = None,
    num_points: int | None = None,
    sigma: float | None = None,
    noise_spectrum: Spectrum | None = None,
    mean_noise: bool | None = None,
) -> LatticeCounterterm:
    r"""Return the exact stationary point variance of a finite Gaussian reference.

    The reference symbol is $-\nu|k|^2-m$, with positive diffusivity
    $\nu$ and mass $m$. Supply either a periodic unreflected scalar
    additive Allen–Cahn or diffusion stepper for its noise and grid,
    or an explicit dimension, extent, point count and amplitude.
    The explicit form defaults to white forcing with DC enabled.
    For a circular complex field use the total complex forcing rate
    $q_C=\sigma^2 q(k)$ to get $c_N=\mathbb E|A|^2$.

    The full Cartesian cutoff uses $N$ signed integers per axis
    on a box of side $L$. In the real orthonormal basis the stationary
    powers $\sigma^2 q(k)/(2(\nu |k|^2+m))$ sum to $L^d c_N$.
    In rFFT storage the last-axis interior planes have weight two.
    Its zero and even-grid Nyquist planes have weight one. DC follows
    the selected mean switch.

    In two dimensions the divergent part is
    $\sigma^2 q_\infty\log(N)/(4\pi\nu)$, with the natural logarithm at
    fixed $L$ and the square cutoff. The high-wavenumber power limit
    $q_\infty$ is one for white Matérn and zero for decaying Matérn,
    Band and Modes. Other profiles are unsupported for this split.
    In one dimension the divergent part is zero. The finite part is
    the variance minus the divergent part. In three dimensions both
    parts are None: the variance is a linear diagnostic and Wick
    ordering alone is insufficient. The returned variance uses the full
    grid and has squared field units. The variance of a field filtered
    by a dealiased cubic can be smaller, making the full-grid Wick
    substitution a finite mass shift. The variance calculation alone
    gives no validation of a Wick drift.

    Supply a finite non-negative amplitude, a finite positive extent,
    diffusivity and mass, and a Boolean mean switch. Invalid inputs and
    unsupported stepper or spectrum combinations raise ValueError.
    """
    if stepper is not None:
        if (
            not isinstance(stepper, (StochasticAllenCahn, StochasticDiffusion))
            or stepper.noise_type != "additive"
            or stepper.noise_symmetry is not None
        ):
            raise ValueError(
                "Unsupported counterterm stepper. [not yet validated] "
                "Stepper inputs use the unreflected scalar additive forcing "
                f"of periodic Allen–Cahn or diffusion. See {_SCOPE_URL}"
            )
        if any(
            argument is not None
            for argument in (
                num_spatial_dims,
                domain_extent,
                num_points,
                sigma,
                noise_spectrum,
                mean_noise,
            )
        ):
            raise ValueError(
                "Supply a stepper or an explicit specification. [structural] "
                "The grid and forcing must each have one source. See "
                f"{_SCOPE_URL}"
            )
        num_spatial_dims = stepper.num_spatial_dims
        domain_extent = stepper.domain_extent
        num_points = stepper.num_points
        sigma = stepper.sigma
        noise_spectrum = stepper.noise_spectrum
        mean_noise = stepper.mean_noise
    elif any(x is None for x in (num_spatial_dims, domain_extent, num_points, sigma)):
        raise ValueError("Explicit inputs require a dimension, extent, grid and sigma.")

    d, n = index(num_spatial_dims), index(num_points)
    if d not in (1, 2, 3) or n < 2:
        raise ValueError(
            "Expected dimensions one through three and at least two points."
        )
    length, sigma, diffusivity, mass = map(
        float, (domain_extent, sigma, diffusivity, mass)
    )
    if not all(isfinite(x) and x > 0 for x in (length, diffusivity, mass)):
        raise ValueError(
            "domain_extent, diffusivity and mass must be finite and positive."
        )
    if not isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and non-negative.")
    has_mean = True if mean_noise is None else mean_noise
    if not isinstance(has_mean, (bool, np.bool_)):
        raise ValueError("mean_noise must be a bool.")
    spectrum = (
        Matern(0.0) if noise_spectrum is None else _resolve_spectrum(1, noise_spectrum)
    )

    divergent = None if d == 3 else 0.0
    if d == 2:
        if type(spectrum) is Matern:
            if spectrum.alpha == 0:
                divergent = (sigma**2 / (4 * pi * diffusivity)) * log(n)
        elif type(spectrum) not in (Band, Modes):
            raise ValueError(
                "Unsupported counterterm spectrum. [not yet validated] "
                "The two-dimensional split requires an established "
                f"high-wavenumber power limit. See {_SCOPE_URL}"
            )

    fft_axis = 2 * pi * np.fft.fftfreq(n, length / n)
    rfft_axis = 2 * pi * np.fft.rfftfreq(n, length / n)
    axes = np.ix_(*((fft_axis**2,) * (d - 1)), rfft_axis**2)
    wave_sq = sum(axes)
    power = np.asarray(spectrum(jnp.asarray(wave_sq[None]))[0], dtype=float).copy()
    if not np.isfinite(power).all() or np.any(power < 0):
        raise ValueError("noise_spectrum must have finite non-negative power.")
    if not has_mean:
        power[(0,) * d] = 0

    weights = (1,) + (2,) * ((n - 1) // 2) + ((1,) if n % 2 == 0 else ())
    volume = length**d
    spectral_sum = np.sum(power * weights / (2 * (diffusivity * wave_sq + mass)))
    variance = float((sigma**2 / volume) * spectral_sum)
    return LatticeCounterterm(
        variance=variance,
        cutoff=(range(-(n // 2), (n + 1) // 2),) * d,
        noise_profile=_NoiseProfile(sigma, spectrum, bool(has_mean)),
        reference_symbol=_ReferenceSymbol(diffusivity, mass),
        divergent_part=divergent,
        finite_part=None if divergent is None else variance - divergent,
        domain_extent=length,
        volume=volume,
        rfft_multiplicities=weights,
    )
