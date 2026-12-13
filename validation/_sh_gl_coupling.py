"""Private 1-D Swift–Hohenberg / Ginzburg–Landau validation fixture (#190b)."""

import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

import exponax_spde as spde

LENGTH = 4 * math.pi
EPSILONS = (0.2, 0.1, 0.05, 0.025)
H = 1 / 400
READOUT = np.array([0, 1, -1, 2, -2, 5, -5])


def integrated_exponential(rate, duration):
    """Integral of exp(rate * t) over one slow interval, including rate zero."""
    rate = np.asarray(rate)
    return np.expm1(duration * rate) / np.where(rate == 0, 1, rate) + np.where(
        rate == 0, duration, 0
    )


class Normals(NamedTuple):
    """Circular unit-power normals, indexed by SH, centred GL, and overlap."""

    swift: jax.Array
    amplitude: jax.Array
    residual: jax.Array


def dimensions(carrier, swift_points, amplitude_points):
    return swift_points // 2 + 1, amplitude_points, 2 * carrier - 1


def jax_normals(key, carrier, swift_points, amplitude_points):
    counts = dimensions(carrier, swift_points, amplitude_points)
    values = [
        jax.random.normal(k, (2, count), dtype=jnp.float64)
        for k, count in zip(jax.random.split(key, 3), counts, strict=True)
    ]
    return Normals(*((z[0] + 1j * z[1]) / math.sqrt(2) for z in values))


def numpy_normals(generator, count, carrier, swift_points, amplitude_points):
    values = [
        generator.standard_normal((2, count, n))
        for n in dimensions(carrier, swift_points, amplitude_points)
    ]
    return Normals(*((z[0] + 1j * z[1]) / math.sqrt(2) for z in values))


def mode_rates(epsilon, carrier, swift_points, amplitude_points, nu):
    swift_modes = np.arange(swift_points // 2 + 1)
    amplitude_modes = np.arange(-amplitude_points // 2, amplitude_points // 2)
    offset = swift_modes - carrier
    # Factored form of (1 - (m ε/2)^2)^2 / ε^2, exact at the carrier.
    swift_rate = nu - (offset + epsilon * offset**2 / 4) ** 2
    amplitude_rate = nu - amplitude_modes**2
    return swift_rate, amplitude_rate


class CoupledKicks:
    """Map three independent Gaussian arrays to supplied raw rFFT increments.

    In normalized series units, SH/epsilon and GL have power rate 1/(4π).
    On the shared Brownian path use a lower-triangular factor of the Gram
    matrix of exp(r t) and exp(s t), ordered by GL then SH. Equal-rate
    kernels share exactly the same coefficient. Each model retains its
    own variance when the other model has a different rate.
    """

    def __init__(self, epsilon, carrier, swift_points, amplitude_points, nu, duration):
        self.epsilon = epsilon
        self.swift_points = swift_points
        self.amplitude_points = amplitude_points
        self.swift_band = slice(1, 2 * carrier)
        self.amplitude_band = slice(
            amplitude_points // 2 - carrier + 1, amplitude_points // 2 + carrier
        )
        swift, amplitude = mode_rates(
            epsilon, carrier, swift_points, amplitude_points, nu
        )
        r, s = swift[self.swift_band], amplitude[self.amplitude_band]
        variance_sh = integrated_exponential(2 * swift, duration) / LENGTH
        variance_gl = integrated_exponential(2 * amplitude, duration) / LENGTH
        self.scale_sh = jnp.asarray(np.sqrt(variance_sh))
        self.scale_gl = jnp.asarray(np.sqrt(variance_gl))
        cross = integrated_exponential(r + s, duration) / LENGTH
        common = cross / np.sqrt(variance_gl[self.amplitude_band])
        common = np.where(r == s, np.sqrt(variance_gl[self.amplitude_band]), common)
        remainder = variance_sh[self.swift_band] - common**2
        # The exact remainder is non-negative by Cauchy–Schwarz.
        self.common = jnp.asarray(common)
        self.residual = jnp.asarray(
            np.sqrt(np.where(r == s, 0, np.maximum(remainder, 0)))
        )

    def __call__(self, normals):
        n = self.swift_points
        m = self.amplitude_points
        swift = jnp.asarray(normals.swift[..., : n // 2 + 1])
        half = normals.amplitude.shape[-1] // 2
        amplitude = jnp.asarray(normals.amplitude[..., half - m // 2 : half + m // 2])
        gl_series = amplitude * self.scale_gl
        sh_series = swift * self.scale_sh
        sh_series = sh_series.at[..., 0].set(math.sqrt(2) * sh_series[..., 0].real)
        sh_series = sh_series.at[..., -1].set(math.sqrt(2) * sh_series[..., -1].real)
        sh_series = sh_series.at[..., self.swift_band].set(
            self.common * amplitude[..., self.amplitude_band]
            + self.residual * normals.residual
        )
        return (n * self.epsilon * sh_series)[..., None, :], raw_channels(gl_series)


def raw_channels(centred_series):
    """Convert coefficients of a complex field to two independent real rFFTs."""
    n = centred_series.shape[-1]
    k = jnp.arange(n // 2 + 1)
    positive = centred_series[..., (n // 2 + k) % n]
    reflected = jnp.conj(centred_series[..., n // 2 - k])
    return n * jnp.stack(
        ((positive + reflected) / 2, (positive - reflected) / (2j)), axis=-2
    )


def complex_series(raw_gl, points):
    """Recover C_K in increasing mode order −N/2,…,N/2−1 from two rFFTs."""
    nonnegative = raw_gl[..., 0, :] + 1j * raw_gl[..., 1, :]
    negative = jnp.conj(raw_gl[..., 0, 1:] - 1j * raw_gl[..., 1, 1:])
    return (
        jnp.concatenate((negative[..., ::-1], nonnegative[..., :-1]), axis=-1) / points
    )


@dataclass(frozen=True)
class Fixture:
    epsilon: float
    carrier: int
    swift_points: int
    amplitude_points: int
    duration: float
    nu: float

    def steppers(self, *, nonlinear=True):
        swift = spde.StochasticSwiftHohenberg(
            1,
            LENGTH / self.epsilon,
            self.swift_points,
            self.duration / self.epsilon**2,
            critical_number=1,
            reactivity=self.epsilon**2 * self.nu,
            polynomial_coefficients=(0.0, 0.0, 0.0, -float(nonlinear)),
            sigma=self.epsilon**1.5,
            noise_alpha=0,
            mean_noise=True,
            order=2,
            dealiasing_fraction=0.5,
        )
        gl = spde.StochasticRealGinzburgLandau(
            1,
            LENGTH,
            self.amplitude_points,
            self.duration,
            mu=self.nu,
            diffusivity=4,
            g=3 * int(nonlinear),
            order=2,
            dealiasing_fraction=0.5,
            sigma=(1 / math.sqrt(2),) * 2,
            noise_alpha=(0, 0),
            mean_noise=True,
        )
        return swift, gl

    def kicks(self, duration):
        return CoupledKicks(
            self.epsilon,
            self.carrier,
            self.swift_points,
            self.amplitude_points,
            self.nu,
            duration,
        )


def fixture(epsilon, nu=1):
    carrier = round(2 / epsilon)
    return Fixture(epsilon, carrier, 16 * carrier, 4 * carrier, H, nu)


def extract_modes(swift, gl, setup, selection=READOUT):
    sh = swift[..., 0, setup.carrier + selection] / (setup.epsilon * setup.swift_points)
    amp = complex_series(gl, setup.amplitude_points)
    return sh, amp[..., setup.amplitude_points // 2 + selection]
