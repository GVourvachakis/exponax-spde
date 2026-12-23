"""Deterministic water-wave limits, measurements and exact profiles."""

import jax as _jax
import jax.numpy as _jnp
import numpy as _np

__all__ = [
    "ursell_number",
    "limiting_height",
    "individual_waves",
    "kdv_cnoidal_wave",
    "bbm_cnoidal_wave",
]


def _check(value, name, predicate, expected):
    if not isinstance(value, _jax.core.Tracer):
        array = _np.asarray(value)
        if (
            not _np.isrealobj(array)
            or not (_np.isfinite(array) & predicate(array)).all()
        ):
            raise ValueError(f"{name} must be finite and {expected}.")


def ursell_number(height, wavelength, depth):
    """Return the crest-to-trough Ursell number H L²/h³ in consistent units."""
    _check(height, "height", lambda h: h >= 0, "non-negative")
    _check(wavelength, "wavelength", lambda length: length > 0, "positive")
    _check(depth, "depth", lambda h: h > 0, "positive")
    height, wavelength, depth = map(_jnp.asarray, (height, wavelength, depth))
    return height / depth * (wavelength / depth) ** 2


def limiting_height(wavelength, depth, *, criterion="fenton"):
    """Return the limiting crest-to-trough height for a periodic gravity wave.

    Select Fenton's (1990) fit or Miche's (1944) criterion
    H/L = 0.140 tanh(2πh/L). The inputs and output use the same units.
    """
    _check(wavelength, "wavelength", lambda length: length > 0, "positive")
    _check(depth, "depth", lambda h: h > 0, "positive")
    wavelength, depth = map(_jnp.asarray, (wavelength, depth))
    if criterion == "miche":
        return 0.140 * wavelength * _jnp.tanh(2 * _jnp.pi * depth / wavelength)
    if criterion != "fenton":
        raise ValueError("criterion must be 'fenton' or 'miche'.")

    # Use the reciprocal polynomial for long waves to avoid large powers.
    x = _jnp.minimum(wavelength / depth, 1)
    y = _jnp.minimum(depth / wavelength, 1)
    short = x * (0.141063 + x * (0.0095721 + x * 0.0077829))
    short /= 1 + x * (0.0788340 + x * (0.0317567 + x * 0.0093407))
    long = (0.0077829 + y * (0.0095721 + y * 0.141063)) / (
        0.0093407 + y * (0.0317567 + y * (0.0788340 + y))
    )
    return depth * _jnp.where(wavelength <= depth, short, long)


def individual_waves(position, elevation, *, period):
    """Return NumPy arrays of heights and wavelengths between zero up-crossings.

    Give one period of increasing positions and one elevation per position,
    omitting the repeated endpoint. Interpolate each up-crossing from the
    last nonpositive sample to the next positive sample, including across
    the periodic seam. Start at the first crossing at or after position[0].
    The dynamically sized outputs require host execution outside JAX JIT.
    An elevation record without an up-crossing gives two empty arrays.
    """
    position = _np.asarray(position, dtype=float)
    elevation = _np.asarray(elevation, dtype=float)
    if position.ndim != 1 or elevation.shape != position.shape or position.size == 0:
        raise ValueError(
            "position and elevation must be nonempty matching 1-D records."
        )
    if not (_np.isfinite(position).all() and _np.isfinite(elevation).all()):
        raise ValueError("position and elevation must be finite.")
    if (
        not _np.isfinite(period)
        or period <= position[-1] - position[0]
        or not _np.all(_np.diff(position) > 0)
    ):
        raise ValueError("Positions must increase over less than one positive period.")

    endpoint = _np.r_[position, position[0] + period]
    levels = _np.r_[elevation, elevation[0]]
    indices = _np.flatnonzero((levels[:-1] <= 0) & (levels[1:] > 0))
    if indices.size == 0:
        return _np.empty(0), _np.empty(0)

    fraction = -levels[indices] / (levels[indices + 1] - levels[indices])
    crossings = endpoint[indices] + fraction * _np.diff(endpoint)[indices]
    lengths = _np.diff(_np.r_[crossings, crossings[0] + period])
    samples = _np.tile(elevation, 2)
    ends = _np.r_[indices[1:], indices[0] + elevation.size]
    heights = _np.empty(indices.size)
    for wave, (left, right) in enumerate(zip(indices, ends, strict=True)):
        between = samples[left + 1 : right + 1]
        heights[wave] = max(0, between.max()) - min(0, between.min())
    return heights, lengths


def _elliptic_parameters(m, wavelength):
    m = _jnp.asarray(m, dtype=_jnp.result_type(m, 1.0))
    _check(m, "m", lambda m: (m >= 0) & (m < 1), "in [0, 1) at working precision")
    _check(wavelength, "wavelength", lambda length: length > 0, "positive")
    a, b = _jnp.ones_like(m), _jnp.sqrt(1 - m)
    corrections = []
    correction = _jnp.zeros_like(m)
    for n in range(8):
        half_difference = (a - b) / 2
        a, b = (a + b) / 2, _jnp.sqrt(a * b)
        corrections.append(half_difference / a)
        correction += 2**n * half_difference**2
    kappa = _jnp.pi / (a * wavelength)
    # E/K − 1 + m formed without cancellation as m tends to zero.
    profile_mean = m / 2 - correction
    shift = 4 * kappa**2 * (1 - 2 * m + 3 * profile_mean)
    return kappa, profile_mean, shift, corrections


def _cn_squared(position, wavelength, corrections):
    cycles = _jnp.asarray(position) / wavelength
    # cn² repeats after 2K, so solve only on [-K, K].
    phase = (2 ** len(corrections)) * _jnp.pi * (cycles - _jnp.round(cycles))
    for ratio in reversed(corrections):
        phase = (phase + _jnp.arcsin(ratio * _jnp.sin(phase))) / 2
    return _jnp.cos(phase) ** 2


def kdv_cnoidal_wave(
    position, m, wavelength, *, convection_scale, dispersivity, mean=0.0
):
    """Return (profile, speed) for periodic KdV with a prescribed spatial mean.

    The crest phase is at position zero, with the sign set by the amplitude.
    Use the coefficients of u_t + b u u_x + d u_xxx = 0. The nonlinear
    coefficient must be nonzero. Use float64 near m=1.
    """
    _check(convection_scale, "convection_scale", lambda b: b != 0, "nonzero")
    kappa, profile_mean, shift, corrections = _elliptic_parameters(m, wavelength)
    amplitude_per_m = 12 * kappa**2 * dispersivity / convection_scale
    speed = convection_scale * mean - dispersivity * shift
    cn_squared = _cn_squared(position, wavelength, corrections)
    return mean + amplitude_per_m * (m * cn_squared - profile_mean), speed


def bbm_cnoidal_wave(
    position, m, wavelength, *, velocity, convection_scale, regularization, mean=0.0
):
    """Return (profile, speed) for periodic BBM with a prescribed spatial mean.

    Use the coefficients of u_t + a u_x + b u u_x − g u_xxt = 0.
    Require positive g, nonzero b and a nonsingular speed denominator
    for concrete inputs. Use float64 near m=1.
    """
    _check(convection_scale, "convection_scale", lambda b: b != 0, "nonzero")
    _check(regularization, "regularization", lambda g: g > 0, "positive")
    kappa, profile_mean, shift, corrections = _elliptic_parameters(m, wavelength)
    denominator = 1 + regularization * shift
    _check(denominator, "1 + g s", lambda value: value != 0, "nonzero")
    speed = (velocity + convection_scale * mean) / denominator
    amplitude_per_m = 12 * kappa**2 * regularization * speed / convection_scale
    cn_squared = _cn_squared(position, wavelength, corrections)
    return mean + amplitude_per_m * (m * cn_squared - profile_mean), speed
