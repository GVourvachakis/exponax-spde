"""Independent finite-grid references for the registered MLMC gates of #169."""

import argparse
import itertools
import json
import runpy
import subprocess
import sys
import types
from collections import Counter
from functools import cache
from math import comb
from pathlib import Path
from statistics import NormalDist
from time import perf_counter
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from scipy import fft
from scipy.linalg import eigh
from scipy.ndimage import map_coordinates
from scipy.special import exprel, roots_hermitenorm
from scipy.stats import beta

from exponax_spde import (
    StochasticAllenCahn,
    StochasticDiffusion,
    StochasticReactionDiffusion,
)
from exponax_spde import _mlmc as driver
from exponax_spde._mlmc import _weak_tail
from exponax_spde.noise import Modes

LENGTH = 2 * np.pi
H0 = 0.25
T = 1.0
SIGMA = 0.35
Y0 = 0.7
BASE_LEVELS = range(9)
TABLE = {
    "A": (0.233734089579, -0.0161573032314, -0.00780965135879, -0.00389927913840),
    "B": (4.76603236431, -0.0229660635075, -0.0171139572687, -0.0128200623887),
    "C": (0.829639215098, -0.164626552601, -0.0620656115481, -0.0268370646627),
}

C_MOMENTS = np.array(
    [
        (3.3135725e-2, -1.71372, 7.65084),
        (4.6454780e-3, -1.45312, 6.16323),
        (8.7241728e-4, -1.32758, 5.59596),
        (1.8991793e-4, -1.26308, 5.32923),
        (4.4361366e-5, -1.22976, 5.19568),
        (1.0723419e-5, -1.21279, 5.12865),
    ]
)
MOMENT_LIMIT = np.array([1e-6, 1e-3, 1e-3])
CENTRAL_POWERS = np.arange(2, 5)


def linear_modes(n, nu, alpha, gradient, initial=(0.0, 0.0)):
    """Real orthonormal coefficients on a circle, with one Nyquist coordinate.

    Spatial averages of the squares have weight 1/L per real coefficient by
    Parseval. The interior frequencies contribute two independent real modes.
    For the first derivative, Nyquist has no sine partner on the even grid.
    """
    modes = np.arange(n // 2 + 1)
    weights = np.full(modes.size, 2)
    weights[0] = 1
    if n % 2 == 0:
        weights[-1] = 1
    k = np.repeat(modes, weights)
    mean = np.zeros(n)
    mean[0] = np.sqrt(LENGTH) * initial[0]
    mean[1] = np.sqrt(LENGTH / 2) * initial[1]
    weight = (k.astype(float) ** 2 if gradient else np.ones(n)) / LENGTH
    if gradient and n % 2 == 0:
        weight[-1] = 0
    return -nu * k**2, (1.0 + k**2) ** -alpha, weight, mean


def sum_powers(ratio, count):
    """Geometric sums, including the exact unit-root limit."""
    ratio = np.asarray(ratio)
    positive = ratio > 0
    log_ratio = np.log(np.where(positive, ratio, 1))
    stable = count * exprel(count * log_ratio) / exprel(log_ratio)
    ordinary = (1 - ratio**count) / np.where(positive, 1, 1 - ratio)
    return np.where(positive, stable, ordinary)


def linear_step(decay, power, reaction, h):
    """ETDRK1 treats -reaction * X explicitly and the modal diffusion exactly."""
    diffusion = np.exp(h * decay)
    drift = diffusion - reaction * h * exprel(h * decay)
    variance = power * h * exprel(2 * h * decay)
    return diffusion, drift, variance


def linear_single(modes, reaction, h, terminal=T):
    decay, power, weight, initial = modes
    _, drift, kick = linear_step(decay, power, reaction, h)
    count = round(terminal / h)
    mean = drift**count * initial
    variance = kick * sum_powers(drift**2, count)
    return np.sum(weight * (mean**2 + variance)), mean, variance


def linear_exact(modes, reaction, terminal=T):
    decay, power, weight, initial = modes
    z = terminal * (decay - reaction)
    return float(
        np.sum(weight * (np.exp(2 * z) * initial**2 + power * terminal * exprel(2 * z)))
    )


def linear_pair(modes, reaction, h, terminal=T):
    """Joint terminal law from independent fine kicks with coarse weights (e^dh, 1)."""
    decay, power, weight, initial = modes
    diffusion, fine, kick = linear_step(decay, power, reaction, h)
    _, coarse, _ = linear_step(decay, power, reaction, 2 * h)
    count = round(terminal / (2 * h))
    fine_pair = fine**2
    fine_variance = kick * (1 + fine**2) * sum_powers(fine_pair**2, count)
    coarse_variance = kick * (1 + diffusion**2) * sum_powers(coarse**2, count)
    cross = kick * (1 + fine * diffusion) * sum_powers(fine_pair * coarse, count)
    mean = initial[:, None] * np.stack((fine_pair**count, coarse**count), axis=1)
    covariance = np.stack((fine_variance, cross, cross, coarse_variance), axis=-1)
    return mean, covariance.reshape(-1, 2, 2), weight


def quadratic_cumulants(mean, covariance, weight, signs):
    """Cumulants of independent Gaussian quadratic payoffs, one block per mode."""
    a = weight[:, None, None] * np.diag(signs)
    sa = covariance @ a
    power = np.broadcast_to(np.eye(len(signs)), sa.shape)
    result = []
    for order, scale in enumerate((1, 2, 8, 48), 1):
        next_power = power @ sa
        trace = np.trace(next_power, axis1=1, axis2=2)
        shift = np.einsum("ni,nij,nj->n", mean, a @ power, mean)
        result.append(float(scale * np.sum(trace + order * shift)))
        power = next_power
    return result


def scalar_drift(x, h):
    """ETDRK1 includes +X in its exponential and tames the explicit cubic."""
    cube = x**3
    return np.exp(h) * x - np.expm1(h) * cube / (1 + h * np.abs(cube))


def scalar_variance(h):
    return SIGMA**2 * h * exprel(2 * h)


def scalar_levels(radius, step, levels=BASE_LEVELS):
    """Gaussian transition quadrature of the payoff's first four raw moments.

    Each row integrates the normal density with the mean of the tamed step. An
    independent initial row evaluates at 0.7 without interpolating the state grid.
    """
    count = round(2 * radius / step)
    x = np.linspace(-radius, radius, count + 1)
    weights = np.full(x.size, step)
    weights[[0, -1]] *= 0.5
    payoffs = (x[:, None] ** 2) ** np.arange(1, 5)
    moments = []
    for level in levels:
        h = H0 / 2**level
        variance = scalar_variance(h)
        norm = weights / np.sqrt(2 * np.pi * variance)
        kernel = x[None, :] - scalar_drift(x, h)[:, None]
        np.square(kernel, out=kernel)
        kernel *= -0.5 / variance
        np.exp(kernel, out=kernel)
        kernel *= norm
        initial_row = np.exp(-((x - scalar_drift(Y0, h)) ** 2) / (2 * variance)) * norm
        value = payoffs
        for _ in range(round(T / h) - 1):
            value = kernel @ value
        moments.append(initial_row @ value)
    return np.asarray(moments)


def scalar_pair_states(level, correction_mean, radius, n):
    """Backward Gaussian convolutions along (1, 1) and (1, exp(h)).

    This representation uses the fine and coarse states directly. Odd grids
    avoid an ambiguous Nyquist entry in the multiplier of a diagonal Gaussian.
    """
    h = H0 / 2**level
    spacing = 2 * radius / n
    x = -radius + spacing * np.arange(n)
    wave_x = 2 * np.pi * fft.fftfreq(n, spacing)[:, None]
    wave_y = 2 * np.pi * fft.rfftfreq(n, spacing)[None, :]
    variance = scalar_variance(h)
    first = np.exp(-0.5 * variance * (wave_x + np.exp(h) * wave_y) ** 2)
    second = np.exp(-0.5 * variance * (wave_x + wave_y) ** 2)
    fine = (scalar_drift(x, h) + radius) / spacing
    coarse = (scalar_drift(x, 2 * h) + radius) / spacing
    coords_after_b = np.asarray(np.meshgrid(fine, np.arange(n), indexing="ij"))
    coords_at_input = np.asarray(np.meshgrid(fine, coarse, indexing="ij"))
    payoff = x[:, None] ** 2 - x[None, :] ** 2 - correction_mean
    at_initial = np.full((2, 1), (Y0 + radius) / spacing)
    result = []
    for order in CENTRAL_POWERS:
        value = payoff**order
        for _ in range(round(T / (2 * h))):
            after_b = fft.irfft2(fft.rfft2(value) * second, s=value.shape)
            after_drift = map_coordinates(after_b, coords_after_b, order=5)
            after_a = fft.irfft2(fft.rfft2(after_drift) * first, s=value.shape)
            value = map_coordinates(after_a, coords_at_input, order=5)
        result.append(float(map_coordinates(value, at_initial, order=5)[0]))
    return np.asarray(result)


def interpolation_stencil(points, n):
    """Six consecutive nodes of uniform-grid Lagrange interpolation."""
    points = np.asarray(points)
    offsets = np.arange(6)
    start = np.clip(np.floor(points).astype(int) - 2, 0, n - 6)
    nodes = start[..., None] + offsets
    delta = (points[..., None] - start[..., None])[..., None] - offsets
    not_diagonal = ~np.eye(6, dtype=bool)
    numerator = np.prod(np.where(not_diagonal, delta, 1), axis=-1)
    denominator = np.prod(
        np.where(not_diagonal, offsets[:, None] - offsets, 1), axis=-1
    )
    return nodes, numerator / denominator


def scalar_pair_difference(level, mean, radius, spacing, width, degree, quadrature):
    """Backward (fine state, fine minus coarse) transition for centred payoffs.

    Gaussian kick two convolves only the fine-state axis. Gauss–Hermite handles
    kick one, with fifth-order interpolation in the fine state and Chebyshev
    interpolation in the state difference. Both endpoint domains are finite.
    """
    h = H0 / 2**level
    n = round(2 * radius / spacing)
    x = -radius + spacing * np.arange(n)
    angles = np.pi * np.arange(degree + 1) / degree
    d = width * np.cos(angles)
    sigma = np.sqrt(scalar_variance(h))
    nodes, probability = roots_hermitenorm(quadrature)
    kicks = sigma * nodes
    probability /= np.sqrt(2 * np.pi)

    intermediate = scalar_drift(x[:, None], h) + kicks
    fine = scalar_drift(intermediate, h)
    coarse = scalar_drift(x[:, None] - d, 2 * h)
    update = fine[:, :, None] - coarse[:, None, :] - np.exp(h) * kicks[None, :, None]
    x_coordinate = (np.clip(fine, x[0], x[-1]) + radius) / spacing
    x_index, x_weight = interpolation_stencil(x_coordinate, n)
    cheb = np.polynomial.chebyshev.chebvander(update / width, degree)
    cheb *= probability[None, :, None, None]

    wave = 2 * np.pi * fft.rfftfreq(n, spacing)
    diffusion = np.exp(-0.5 * sigma**2 * wave[:, None, None] ** 2)
    node_to_coeff = np.linalg.inv(np.cos(angles[:, None] * np.arange(degree + 1)))
    payoff = d * (2 * x[:, None] - d) - mean
    value = payoff[..., None] ** CENTRAL_POWERS
    for _ in range(round(T / (2 * h))):
        coefficients = np.einsum("ab,kbm->kam", node_to_coeff, value)
        smoothed = fft.irfft(diffusion * fft.rfft(coefficients, axis=0), n, axis=0)
        interpolated = sum(
            x_weight[..., offset, None, None] * smoothed[x_index[..., offset]]
            for offset in range(6)
        )
        value = np.einsum("kqdc,kqcm->kdm", cheb, interpolated, optimize=True)

    index, weights = interpolation_stencil((Y0 + radius) / spacing, n)
    # Odd numbers of Lobatto points include d=0 as the middle node.
    return weights @ value[index, degree // 2]


def scalar_pair_moments(level, mean, refined=False):
    """Variance, skewness and kurtosis of the exact coupled correction."""
    if level <= 2:
        radius = (4, 3)[level - 1]
        size = (641, 901)[level - 1]
        if refined:
            size = (801, 1153)[level - 1]
        central = scalar_pair_states(level, mean, radius, size)
    else:
        spacing = (1 / 128 if level <= 4 else 1 / 200) / (1.25 if refined else 1)
        radius = 3.2 if refined else 3.0
        # Arrange uniform points so the true radius is an integer multiple of dx.
        radius = round(radius / spacing) * spacing
        width = (14 if refined else 12) * H0 / 2**level
        central = scalar_pair_difference(
            level,
            mean,
            radius,
            spacing,
            width,
            18 if refined else 16,
            36 if refined else 24,
        )
    variance, third, fourth = central
    return np.array([variance, third / variance**1.5, fourth / variance**2])


def scalar_kolmogorov(n):
    """Self-adjoint backward generator on the registered sinc grid.

    Conjugating the backward diffusion by exp(V/sigma**2) gives the
    Schrödinger operator with potential (V')**2/(2*sigma**2) - V''/2.
    The second derivatives of the infinite cardinal-sinc basis give the
    symmetric kinetic matrix. The transformed state decays at the ends.
    """
    x = np.linspace(-3, 3, n)
    spacing = x[1] - x[0]
    offset = np.arange(n)[:, None] - np.arange(n)
    denominator = np.where(offset == 0, 1, offset) ** 2
    d2 = -2 * (-1.0) ** offset / denominator
    np.fill_diagonal(d2, -(np.pi**2) / 3)
    potential = (x**3 - x) ** 2 / (2 * SIGMA**2) - (3 * x**2 - 1) / 2
    operator = SIGMA**2 / (2 * spacing**2) * d2 - np.diag(potential)
    values, vectors = eigh(operator, driver="evd")
    v = x**4 / 4 - x**2 / 2
    initial = x**2 * np.exp(-v / SIGMA**2)
    solution = vectors @ (np.exp(T * values) * (vectors.T @ initial))
    sinc = np.sinc((Y0 - x) / spacing)
    v0 = Y0**4 / 4 - Y0**2 / 2
    return float(np.exp(v0 / SIGMA**2) * (sinc @ solution))


def raw_cumulants(raw):
    """Convert the first four raw moments of a payoff to cumulants."""
    m, m2, m3, m4 = raw
    variance = m2 - m**2
    third = m3 - 3 * m * m2 + 2 * m**3
    fourth = m4 - 4 * m * m3 + 6 * m**2 * m2 - 3 * m**4 - 3 * variance**2
    return np.array([m, variance, third, fourth])


def conditional_risk(cumulants, counts, target):
    """Exact conditional sum-of-errors reference for independent level means."""
    cumulants = np.asarray(cumulants, dtype=float)
    counts = np.asarray(counts, dtype=float)
    mean, variance, third, fourth = np.sum(
        cumulants / counts[:, None] ** np.arange(4), axis=0
    )
    bias = mean - target
    expected = bias**2 + variance
    gaussian = 2 * variance**2 + 4 * bias**2 * variance
    return expected, gaussian + 4 * bias * third + fourth, gaussian


def extrapolate(values, levels):
    h = np.asarray([H0 / 2**i for i in levels])
    matrix = np.vander(h / h[0], N=h.size, increasing=True)
    return float(np.linalg.solve(matrix, values[list(levels)])[0])


def public_linear(h):
    return StochasticReactionDiffusion(
        1,
        LENGTH,
        64,
        h,
        reaction=lambda u: -u,
        diffusivity=1.0,
        first_order_coefficient=0.0,
        sigma=1.0,
        noise_alpha=0.0,
        dealiasing_fraction=None,
    )


def public_scalar(h):
    return StochasticAllenCahn(
        1,
        LENGTH,
        8,
        h,
        diffusivity=0.1,
        lambda_=1.0,
        sigma=SIGMA * np.sqrt(LENGTH),
        noise_spectrum=Modes([(0,)]),
        use_taming=True,
        order=1,
    )


def relative(actual, expected):
    error = float(np.max(np.abs(actual - expected)) / np.max(np.abs(expected)))
    if not np.isfinite(error):
        raise FloatingPointError("Non-finite relative reference error.")
    return error


def public_agreement():
    """Probe the public kick map with a deterministic white-grid basis vector."""
    errors = {}

    def record(label, actual, expected):
        errors[label] = max(errors.get(label, 0), relative(actual, expected))

    for level in BASE_LEVELS:
        h = H0 / 2**level
        linear = public_linear(h)
        impulse = jnp.zeros((1, 64)).at[0, 0].set(1)
        mode = np.arange(33)
        diffusion, drift, variance = linear_step(-(mode**2), 1, 1, h)
        with patch.object(jax.random, "normal", return_value=impulse):
            kick = linear.sample_increment(None)
        zero = jnp.zeros_like(kick)
        actual = linear.step_with_increment(jnp.ones_like(kick), zero)
        record("linear_drift", np.asarray(actual)[0], drift)
        record(
            "linear_kick_variance",
            np.abs(np.asarray(kick)[0]) ** 2 * LENGTH / 64,
            variance,
        )
        coarsened = linear.coarsen_increments(jnp.stack((kick, zero)))
        record(
            "linear_coarsening",
            np.asarray(coarsened)[0],
            diffusion * np.asarray(kick)[0],
        )

        scalar = public_scalar(h)
        with patch.object(
            jax.random, "normal", return_value=jnp.ones((1, 8)) / np.sqrt(8)
        ):
            scalar_kick = scalar.sample_increment(None)
        actual_variance = abs(complex(scalar_kick[0, 0]) / 8) ** 2
        record("scalar_kick_variance", actual_variance, scalar_variance(h))
        assert not np.any(np.asarray(scalar_kick)[0, 1:])

        state = np.array([-6.0, -1.5, 0.0, Y0, 1.0, 4.0, 6.0])
        coefficients = jnp.zeros((len(state), 1, 5), dtype=jnp.complex128)
        coefficients = coefficients.at[:, 0, 0].set(8 * state)
        result = jax.vmap(scalar.step_with_increment)(
            coefficients, jnp.zeros_like(coefficients)
        )
        record("scalar_drift", np.asarray(result)[:, 0, 0] / 8, scalar_drift(state, h))
    return errors


def bias_ratios(reference, means):
    corrections = np.diff(means)
    ratios = [
        (
            level,
            float(
                abs(reference - means[level])
                / _weak_tail(corrections[level - 3 : level], (0, 0, 0), 1)[0]
            ),
        )
        for level in range(3, 9)
    ]
    if not all(np.isfinite(ratio) for _, ratio in ratios):
        raise FloatingPointError("Non-finite exact bias ratio.")
    return ratios


def stress_panel():
    initial_values = ((0.0, 0.0), (0.7, 0.2), (0.35, 0.0), (0.0, 1.0))
    parameters = itertools.product(
        (0.1, 1),
        (1, -0.5, 3),
        (32, 64),
        (0, 1, 2),
        (False, True),
        (0.25, 0.125),
        initial_values,
    )
    cases = []
    for nu, c, n, alpha, gradient, h0, initial in parameters:
        modes = linear_modes(n, nu, alpha, gradient, initial)
        exact = linear_exact(modes, c)
        means = [linear_single(modes, c, h0 / 2**level)[0] for level in BASE_LEVELS]
        level, ratio = max(bias_ratios(exact, means), key=lambda item: item[1])
        cases.append(
            {
                "ratio": ratio,
                "level": level,
                "nu": nu,
                "c": c,
                "n": n,
                "alpha": alpha,
                "gradient": gradient,
                "h0": h0,
                "initial": initial,
            }
        )
    cases.sort(key=lambda case: case["ratio"], reverse=True)
    return {
        "fixtures": len(cases),
        "failed": sum(x["ratio"] > 1 for x in cases),
        "worst": cases[:5],
    }


def m1():
    """Run the registered deterministic checks before any random key is constructed."""
    pde = scalar_kolmogorov(161)
    pde_check = scalar_kolmogorov(241)
    c_small = scalar_levels(4, 1 / 128)
    c_large = scalar_levels(8, 1 / 128)
    c_refined = scalar_levels(4, 1 / 192)
    c_means = c_large[:, 0]
    extrapolated = extrapolate(c_means, range(4, 9))
    extrapolation_check = extrapolate(c_means, range(5, 9))
    modes_a, modes_b = (linear_modes(64, 1, 0, gradient) for gradient in (False, True))
    references = (linear_exact(modes_a, 1), linear_exact(modes_b, 1), pde)
    laws = {
        label: np.asarray([linear_single(modes, 1, H0 / 2**i)[0] for i in BASE_LEVELS])
        for label, modes in zip(("A", "B"), (modes_a, modes_b), strict=True)
    }
    laws["C"] = c_means
    table = {}
    passed = True
    for label, target in zip(laws, references, strict=True):
        numbers = np.r_[target, np.diff(laws[label])[:3]]
        expected = np.asarray(TABLE[label])
        relative_errors = np.abs((numbers - expected) / expected)
        limits = np.array([1e-8 if label == "C" else 1e-9, 1e-9, 1e-9, 1e-9])
        row_passed = bool(np.all(relative_errors <= limits))
        passed &= row_passed
        table[label] = {
            "reference": expected.tolist(),
            "computed": numbers.tolist(),
            "relative_errors": relative_errors.tolist(),
            "limits": limits.tolist(),
            "passed": row_passed,
        }
    c_target = TABLE["C"][0]
    extrapolation_errors = [
        relative(value, c_target)
        for value in (pde_check, extrapolated, extrapolation_check)
    ]
    passed &= max(extrapolation_errors) <= 1e-8
    agreement = public_agreement()
    passed &= max(agreement.values()) <= 1e-12
    record = {
        "table": table,
        "scalar_reference": {
            "backward_pde": [pde, pde_check],
            "extrapolations": [extrapolated, extrapolation_check],
            "relative_errors": extrapolation_errors,
            "max_raw_moment_resolution_change": float(
                np.max(abs(c_refined / c_large - 1))
            ),
            "max_domain_change_in_second_moment": float(
                np.max(abs(c_small[:, 0] - c_means))
            ),
        },
        "public_agreement_relative": agreement,
    }
    correction_means = np.diff(c_means)
    low, high = [], []
    for level, mean in enumerate(correction_means[:6], 1):
        low.append(scalar_pair_moments(level, mean))
        high.append(scalar_pair_moments(level, mean, refined=True))
    coarse, fine = np.asarray(low), np.asarray(high)
    resolution = abs(coarse / fine - 1)
    comparison = abs(fine / C_MOMENTS - 1)
    record["scalar_pair_reference"] = {
        "lower_resolution": coarse.tolist(),
        "higher_resolution": fine.tolist(),
        "resolution_relative": resolution.tolist(),
        "table_relative": comparison.tolist(),
        "registered": C_MOMENTS.tolist(),
        "limits": MOMENT_LIMIT.tolist(),
    }
    record["scalar_payoff_raw_moments"] = c_large.tolist()
    ratios = {
        label: bias_ratios(target, laws[label])
        for label, target in zip(laws, references, strict=True)
    }
    study = stress_panel()
    previous_b = np.max(np.abs(np.diff(laws["B"])[:3]) * np.array([0.25, 0.5, 1]))
    record.update(
        exact_bias_ratios=ratios,
        stress=study,
        previous_b_level_three_ratio=float(
            abs(references[1] - laws["B"][3]) / previous_b
        ),
    )
    passed &= bool(np.all(resolution < MOMENT_LIMIT))
    passed &= bool(np.all(comparison <= MOMENT_LIMIT))
    passed &= all(ratio <= 1 for case in ratios.values() for _, ratio in case)
    passed &= study["failed"] == 0
    return record, passed


ROOT_KEY = 169251225
M3_REPETITIONS = 1884
M3_TARGETS = (0.004, 0.04, 0.02)


def study_key(*parts):
    key = jax.random.key(ROOT_KEY)
    for part in parts:
        key = jax.random.fold_in(key, part)
    return key


def fixed_initial(value):
    def initial(_):
        return value

    return initial


def squared_field(u):
    return jnp.mean(u**2)


def squared_gradient(u):
    n = u.shape[-1]
    k = jnp.arange(n // 2 + 1).at[-1].set(0)
    derivative = jnp.fft.irfft(1j * k * jnp.fft.rfft(u), n=n)
    return jnp.mean(derivative**2)


def make_fixture(i):
    if i == 2:
        return public_scalar, fixed_initial(jnp.full((1, 8), Y0)), squared_field
    payoff = squared_field if i == 0 else squared_gradient
    return public_linear, fixed_initial(jnp.zeros((1, 64))), payoff


def run_level(level, calls, paired):
    h = H0 / 2**level
    return driver._kernel(*calls, h, round(T / h), paired)


@cache
def linear_cumulants(i, level, paired):
    modes = linear_modes(64, 1, 0, i == 1)
    h = H0 / 2**level
    if paired:
        mean, covariance, weight = linear_pair(modes, 1, h)
        return quadratic_cumulants(mean, covariance, weight, (1, -1))
    _, mean, variance = linear_single(modes, 1, h)
    return quadratic_cumulants(mean[:, None], variance[:, None, None], modes[2], (1,))


class ExactLaws:
    """Moment data from M1, extended deterministically for higher selected levels."""

    def __init__(self, m1_record):
        self.raw = dict(enumerate(np.asarray(m1_record["scalar_payoff_raw_moments"])))
        self.targets = [m1_record["table"][label]["computed"][0] for label in "ABC"]
        paired = m1_record["scalar_pair_reference"]["higher_resolution"]
        self.pair = dict(enumerate(paired, 1))

    def scalar_raw(self, level):
        if level not in self.raw:
            small = scalar_levels(4, 1 / 192, (level,))[0]
            large = scalar_levels(8, 1 / 192, (level,))[0]
            if relative(small, large) > 1e-8:
                raise RuntimeError(
                    f"Unresolved scalar-payoff moments at level {level}."
                )
            self.raw[level] = large
        return np.asarray(self.raw[level])

    def cumulants(self, i, level, paired):
        if i < 2:
            return linear_cumulants(i, level, paired)
        if not paired:
            return raw_cumulants(self.scalar_raw(level))
        difference = self.scalar_raw(level)[0] - self.scalar_raw(level - 1)[0]
        if level not in self.pair:
            low = scalar_pair_moments(level, difference)
            high = scalar_pair_moments(level, difference, refined=True)
            if np.any(abs(low / high - 1) >= MOMENT_LIMIT):
                raise RuntimeError(
                    f"Unresolved scalar-correction moments on level {level}."
                )
            self.pair[level] = high
        variance, skew, kurtosis = self.pair[level]
        return difference, variance, skew * variance**1.5, (kurtosis - 3) * variance**2

    def risk(self, i, result):
        first = result.coarsest_level
        cumulants = [
            self.cumulants(i, level, level != first)
            for level in range(first, result.finest_level + 1)
        ]
        return conditional_risk(cumulants, result.counts, self.targets[i])


def sample_check(estimated, law, paths):
    reference, variance, _, fourth = law
    mean, sample_variance = estimated
    kurtosis = 3 + fourth / variance**2
    z_mean = (mean - reference) / np.sqrt(variance / paths)
    z_variance = (sample_variance / variance - 1) / np.sqrt((kurtosis - 1) / paths)
    return {
        "mean": mean,
        "variance": sample_variance,
        "exact_mean": reference,
        "exact_variance": variance,
        "exact_kurtosis": kurtosis,
        "z_mean": z_mean,
        "z_variance": z_variance,
        "pass": bool(max(abs(z_mean), abs(z_variance)) <= 4.5),
    }


class UpscaledCoarseKick(StochasticReactionDiffusion):
    def coarsen_increments(self, increments):
        return 1.1 * super().coarsen_increments(increments)


def m2(laws):
    rows = []
    paths = 8192
    for i, label in enumerate("ABC"):
        calls = make_fixture(i)
        single = run_level(0, calls, False)
        base = driver._moments(single, study_key(2, i, 0), paths, 128)
        levels = range(1, 6 if i == 2 else 7)
        pairs = [
            driver._pilot(
                run_level(level, calls, True), study_key(2, i, level), paths, 128
            )
            for level in levels
        ]
        exact = [laws.cumulants(i, level, True) for level in levels]
        checks = [
            sample_check(p.correction, x, paths)
            for p, x in zip(pairs, exact, strict=True)
        ]
        consistency = max(
            driver._consistency(left, right.coarse, paths, right.round_off)
            for left, right in zip(
                [base, *(p.fine for p in pairs[:-1])], pairs, strict=True
            )
        )
        kurtosis = max(p.kurtosis for p in pairs)
        estimated = driver._weak_tail(
            *zip(*(p.correction for p in pairs[-3:]), strict=True), paths
        )
        exact_slopes = -np.polyfit(
            np.arange(3), np.log2(abs(np.asarray(exact[-3:])[:, :2])), 1
        )[0]
        exact_rates = np.maximum(0.5, exact_slopes)
        exact_rates[0] = min(1.0, exact_rates[0])
        base_check = sample_check(base, laws.cumulants(i, 0, False), paths)
        passed = (
            base_check["pass"]
            and all(row["pass"] for row in checks)
            and consistency <= 1
            and kurtosis < 100
        )
        row = dict(
            fixture=label,
            base=base_check,
            comparisons=checks,
            consistency=consistency,
            kurtosis=kurtosis,
            fitted_rates=estimated[1:],
            exact_rates=exact_rates.tolist(),
            exact_uncapped_slopes=exact_slopes.tolist(),
            passed=passed,
        )
        print(json.dumps({"m2_fixture": row}), file=sys.stderr, flush=True)
        rows.append(row)

    def wrong(h):
        return UpscaledCoarseKick(
            1,
            LENGTH,
            64,
            h,
            reaction=lambda u: -u,
            diffusivity=1.0,
            first_order_coefficient=0.0,
            sigma=1.0,
            noise_alpha=0.0,
            dealiasing_fraction=None,
        )

    _, initial, payoff = make_fixture(0)
    control = [
        driver._pilot(
            run_level(level, (wrong, initial, payoff), True),
            study_key(2, 0, level, 1),
            paths,
            128,
        )
        for level in range(1, 7)
    ]
    baseline = driver._moments(
        run_level(0, make_fixture(0), False),
        study_key(2, 0, 0, 1),
        paths,
        128,
    )
    bad = max(
        driver._consistency(prior, pair.coarse, paths, pair.round_off)
        for prior, pair in zip(
            [baseline, *(p.fine for p in control[:-1])], control, strict=True
        )
    )
    return {"fixtures": rows, "enlarged_coarse_kick_consistency": bad}, (
        all(row["passed"] for row in rows) and bad > 1
    )


def m3(laws):
    summaries = []
    for i, target in enumerate(M3_TARGETS):
        calls = make_fixture(i)
        exact = laws.targets[i]
        hits, rows = 0, []
        hierarchies = Counter()
        for run in range(M3_REPETITIONS):
            result = driver.mlmc(
                *calls, t_final=T, h0=H0, target_rmse=target, key=study_key(3, i, run)
            )
            expected, variance, gaussian = laws.risk(i, result)
            observed = (result.estimate - exact) ** 2
            lower, upper = result.interval()
            hits += lower <= exact <= upper
            rows.append((observed, expected, variance, gaussian))
            hierarchies[f"{result.coarsest_level}:{result.finest_level}"] += 1
            if (run + 1) % 256 == 0:
                print(
                    f"M3 {'ABC'[i]}: {run + 1}/{M3_REPETITIONS}",
                    file=sys.stderr,
                    flush=True,
                )
        values = np.asarray(rows)
        observed, expected, exact_variance, gaussian = values.T
        z = float(np.sum(observed - expected) / np.sqrt(np.sum(exact_variance)))
        upper_expected = float(expected.max() / target**2)
        mean_expected = float(expected.mean() / target**2)
        passed = (
            upper_expected <= 1
            and mean_expected <= 0.5
            and abs(z) <= 4.5
            and hits >= 1815
        )
        row = dict(
            fixture="ABC"[i],
            runs=M3_REPETITIONS,
            target=target,
            expected_max=upper_expected,
            expected_mean=mean_expected,
            observed_mean=float(observed.mean() / target**2),
            exact_se=float(
                np.sqrt(exact_variance.sum()) / (M3_REPETITIONS * target**2)
            ),
            observed_z=z,
            exact_over_gaussian=float(exact_variance.sum() / gaussian.sum()),
            covered=int(hits),
            base_finest_counts=dict(sorted(hierarchies.items())),
            coverage_lower=float(beta.ppf(0.01 / 3, hits, M3_REPETITIONS - hits + 1)),
            passed=passed,
        )
        summaries.append(row)
        print(json.dumps({"m3_fixture": row}), file=sys.stderr, flush=True)
    return {"fixtures": summaries}, all(row["passed"] for row in summaries)


def prior_driver():
    """Load the historical driver text from the fixed control revision."""
    priority = "d95d53ff0b5393121f0001e401cf28ce71d79f45"
    source = subprocess.check_output(
        ["git", "show", f"{priority}:exponax_spde/_mlmc.py"], text=True
    )
    module = types.ModuleType("exponax_spde._mlmc_round144_control")
    exec(compile(source, f"{priority}:exponax_spde/_mlmc.py", "exec"), module.__dict__)
    return module


def legacy_control(laws, old):
    i = 1
    target = M3_TARGETS[i]
    hits, expected, errors = 0, [], []
    calls = make_fixture(i)
    for run in range(200):
        result = old.mlmc(
            *calls, t_final=T, h0=H0, target_rmse=target, key=study_key(5, i, run)
        )
        errors.append((result.estimate - laws.targets[i]) ** 2 / target**2)
        expected.append(laws.risk(i, result)[0] / target**2)
        radius = (
            NormalDist().inv_cdf(0.975) * result.standard_error + result.bias_estimate
        )
        hits += abs(result.estimate - laws.targets[i]) <= radius
    return {
        "repetitions": 200,
        "expected_normalised": float(np.mean(expected)),
        "observed_normalised": float(np.mean(errors)),
        "covered": int(hits),
    }, True


def identical_array(left, right):
    left, right = np.asarray(left), np.asarray(right)
    return (
        left.shape == right.shape
        and left.dtype == right.dtype
        and left.tobytes() == right.tobytes()
    )


def m4(old):
    initial = fixed_initial(jnp.full((1, 9), 0.3))

    def diffusion(h):
        return StochasticDiffusion(1, LENGTH, 9, h, diffusivity=0.1, sigma=0.1)

    calls = diffusion, initial, squared_field
    args = dict(
        t_final=H0,
        h0=H0,
        finest_level=3,
        coarsest_level=0,
        target_rmse=0.2,
        key=study_key(4, 0),
        pilot_paths=128,
    )
    observed = {"single_or_estimate": [], "paired_pilot": []}

    def observe(label, routine):
        def measured(kernel, key, paths, batch):
            observed[label].append(tuple(np.asarray(jax.random.key_data(key)).tolist()))
            return routine(kernel, key, paths, batch)

        return measured

    with (
        patch.object(
            driver, "_moments", observe("single_or_estimate", driver._moments)
        ),
        patch.object(driver, "_pilot", observe("paired_pilot", driver._pilot)),
    ):
        actual = driver.mlmc(*calls, **args)
    repeated = driver.mlmc(*calls, **args)
    replay = all(
        identical_array(left, right)
        for left, right in zip(actual, repeated, strict=True)
    )
    exact_step = (
        max(map(abs, actual.level_means[1:])) < 1e-14 and actual.bias_estimate < 1e-14
    )
    pilot_key, choice_key, estimate_key = driver._stage_keys(args["key"])

    def words(key):
        return tuple(np.asarray(jax.random.key_data(key)).tolist())

    base = words(driver._level_key(pilot_key, 0))
    pairs = {words(driver._level_key(choice_key, level)) for level in range(1, 4)}
    # The stage tag separates all estimate paths from the pilots.
    estimate = {words(driver._level_key(estimate_key, level)) for level in range(4)}
    actual_single = observed["single_or_estimate"]
    actual_pair = observed["paired_pilot"]
    separate = (
        set(actual_single) == {base} | estimate
        and set(actual_pair) == pairs
        and len(set(actual_single + actual_pair)) == len(actual_single + actual_pair)
    )
    parity = []
    for i, label in enumerate("ABC"):
        fixture_args = args | {
            "t_final": T,
            "target_rmse": 1.0,
            "key": study_key(4, 2, i),
        }
        fixture = make_fixture(i)
        current = driver.mlmc(*fixture, **fixture_args)
        historical = old.mlmc(*fixture, **fixture_args)
        unequal = [
            field
            for field in historical._fields
            if field != "bias_estimate"
            and not identical_array(getattr(current, field), getattr(historical, field))
        ]
        parity.append({"fixture": label, "unequal": unequal})
    errors = {}

    def record_error(name, arguments, factory):
        try:
            driver.mlmc(factory, initial, squared_field, **arguments)
        except ValueError as exc:
            errors[name] = str(exc)
        else:
            errors[name] = ""

    record_error("finest_level", args | {"finest_level": 2}, diffusion)
    record_error("allocation", args | {"target_rmse": 1e-4, "max_paths": 2}, diffusion)

    def drift(h):
        return StochasticReactionDiffusion(
            1, LENGTH, 9, h, reaction=lambda u: -u, sigma=0.1, diffusivity=0.1
        )

    record_error("unresolved", args | {"target_rmse": 1e-8}, drift)
    error_checks = (
        "finest_level must be" in errors["finest_level"]
        and "max_paths" in errors["allocation"]
        and "weak-tail budget unresolved" in errors["unresolved"]
    )
    globals_ = runpy.run_path("tests/test_estimator_compatibility.py")
    matrix, make_case = globals_["STEPPER_CASES"], globals_["_case"]
    compatibility = []
    for i, entry in enumerate(matrix):
        build, fine, state = make_case(*entry.values)
        result = driver.mlmc(
            build,
            fixed_initial(state),
            squared_field,
            t_final=2 * fine.dt,
            h0=2 * fine.dt,
            finest_level=3,
            coarsest_level=0,
            target_rmse=1.0,
            key=study_key(4, 1, i),
            pilot_paths=128,
        )
        finite = all(np.isfinite(np.asarray(value)).all() for value in result)
        compatibility.append(
            dict(id=entry.id, finite=finite, consistency=result.consistency)
        )
    passed = all(
        (
            not any(row["unequal"] for row in parity),
            replay,
            exact_step,
            separate,
            error_checks,
        )
    ) and all(row["finite"] and row["consistency"] <= 1 for row in compatibility)
    return dict(
        parity=parity,
        replay=replay,
        exact_step=exact_step,
        separate_keys=separate,
        errors=errors,
        configurations=compatibility,
    ), passed


def d1():
    # A proposal h on the registered interval is snapped to a grid dividing T.
    # Reject snaps outside the registered interval or the c*h bound.
    seed = np.asarray(jax.random.key_data(study_key(11))).tolist()
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(1500):
        nu = np.exp(rng.uniform(np.log(0.01), np.log(3.16)))
        c = rng.uniform(-1, 4)
        n = int(rng.integers(16, 97))
        alpha = rng.uniform(0, 2.5)
        gradient = bool(rng.integers(2))
        terminal = rng.uniform(0.5, 2)
        initial = rng.uniform(-1, 1, 2)
        while True:
            h0 = terminal / round(terminal / rng.uniform(0.125, 0.5))
            if 0.125 <= h0 <= 0.5 and c * h0 <= 1:
                break
        modes = linear_modes(n, nu, alpha, gradient, initial)
        exact = linear_exact(modes, c, terminal)
        means = np.array(
            [linear_single(modes, c, h0 / 2**level, terminal)[0] for level in range(10)]
        )
        deltas = np.abs(np.diff(means))
        for level in range(3, 10):
            bias = abs(exact - means[level])
            last_three = deltas[level - 3 : level]
            old = max(last_three * (0.25, 0.5, 1.0))
            slope = -np.polyfit(
                np.arange(level),
                np.log2(np.maximum(deltas[:level], np.finfo(float).tiny)),
                1,
            )[0]
            rate = max(slope, 0.5)
            envelope = max(last_three * 2.0 ** (rate * np.arange(-2, 1)))
            giles = envelope / np.expm1(rate * np.log(2.0))
            new = _weak_tail(last_three, (0, 0, 0), 1)[0]
            values.append(
                [bias / max(b, np.finfo(float).tiny) for b in (old, giles, new)]
            )
    ratios = np.asarray(values)
    names = ("old", "all_level_giles", "current")
    return dict(
        fixtures=1500,
        levels=[3, 9],
        seed=seed,
        generator=type(rng.bit_generator).__name__,
        rules={
            name: dict(
                above_one=float(np.mean(ratio > 1)),
                above_one_point_five=float(np.mean(ratio > 1.5)),
                largest=float(ratio.max()),
            )
            for name, ratio in zip(names, ratios.T, strict=True)
        },
    ), True


def geometric_kurtosis(level, milstein):
    """Gauss–Hermite is exact for each polynomial one-pair moment."""
    nodes, p = roots_hermitenorm(16)
    nodes = nodes.astype(np.longdouble)
    p = (p / np.sqrt(2 * np.pi)).astype(np.longdouble)
    h = np.longdouble(2.0**-level)
    noise = np.longdouble("0.4") * np.sqrt(h) * nodes

    def multiplier(increment, variance):
        correction = (increment**2 - variance) / 2 if milstein else 0
        return 1 + increment + correction

    variance = np.longdouble("0.4") ** 2 * h
    fine = multiplier(noise[:, None], variance) * multiplier(noise[None, :], variance)
    coarse = multiplier(noise[:, None] + noise[None, :], 2 * variance)
    weight = p[:, None] * p[None, :]
    steps = 2 ** (level - 1)
    raw = []
    for moment in range(1, 5):
        raw.append(
            sum(
                (-1) ** (moment - j)
                * comb(moment, j)
                * np.sum(weight * fine ** (2 * j) * coarse ** (2 * (moment - j)))
                ** steps
                for j in range(moment + 1)
            )
        )
    _, variance, _, fourth = raw_cumulants(np.asarray(raw, dtype=np.longdouble))
    return float(3 + fourth / variance**2)


def d2():
    from validation._mlmc import model

    rows = []
    initial = fixed_initial(jnp.ones((1, 8)))
    for i in range(2):

        def factory(h, method=i):
            return model(method, round(-np.log2(h)), False)

        exact = [geometric_kurtosis(level, bool(i)) for level in range(1, 7)]
        for j, target in enumerate((0.02, 0.01)):
            values = []
            for run in range(60):
                result = driver.mlmc(
                    factory,
                    initial,
                    squared_field,
                    t_final=1,
                    h0=1,
                    target_rmse=target,
                    key=study_key(12, i, j, run),
                )
                values.append(result.kurtosis)
            rows.append(
                dict(
                    method=("EM", "Milstein")[i],
                    target=target,
                    runs=len(values),
                    above_100=sum(x > 100 for x in values),
                    exact_kurtosis=exact,
                    observed_max=max(values),
                )
            )
    return {"rows": rows}, True


def pilot_work(result, old):
    finest = result.finest_level
    pair_work = sum(3 * 2 ** (j - 1) for j in range(1, finest + 1))
    single_work = sum(2**j for j in range(finest)) if old else 1
    return (8192 if old else 2048) * (pair_work + single_work)


def d3(old):
    from validation.mlmc_nonlinear import model

    stored = Path(__file__).with_name("mlmc_fine_accuracy.jsonl")
    with stored.open() as stream:
        reference = json.loads(next(stream))
    exact = reference["mean"][0]
    x = 2 * jnp.pi * jnp.arange(64) / 64
    initial = fixed_initial((0.7 + 0.2 * jnp.cos(x))[None, :])
    rows = []
    for i in range(2):

        def factory(h, method=i):
            return model(method, round(-np.log2(h)))

        for j, target in enumerate((0.015, 0.0075)):
            for before, module in ((True, old), (False, driver)):
                result = module.mlmc(
                    factory,
                    initial,
                    squared_field,
                    t_final=1,
                    h0=1,
                    target_rmse=target,
                    key=study_key(13, i, j),
                )
                rows.append(
                    dict(
                        method=("ETDRK1", "corrected ETDRK2")[i],
                        rule="old" if before else "new",
                        target=target,
                        base=result.coarsest_level,
                        finest=result.finest_level,
                        observed_error=abs(result.estimate - exact),
                        standard_error=result.standard_error,
                        pilot_work=pilot_work(result, before),
                        estimate_work=float(
                            np.asarray(result.counts) @ result.level_costs
                        ),
                    )
                )
    return dict(reference=reference, work_unit="step evaluations", rows=rows), True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "gate", choices=("m1", "m2", "m3", "m4", "control", "d1", "d2", "d3")
    )
    parser.add_argument("--m1-record", type=Path)
    args = parser.parse_args()
    if not jax.config.x64_enabled:
        raise RuntimeError("The registered reference check requires JAX_ENABLE_X64=1.")
    start = perf_counter()
    if args.gate == "m1":
        record, passed = m1()
    else:
        if args.m1_record is None:
            parser.error("--m1-record is required after M1")
        prior = json.loads(args.m1_record.read_text())
        if prior["verdict"] != "PASS":
            parser.error("The registered M1 must pass before any sampled run")
        laws = ExactLaws(prior)
        operations = {
            "m2": lambda: m2(laws),
            "m3": lambda: m3(laws),
            "m4": lambda: m4(prior_driver()),
            "control": lambda: legacy_control(laws, prior_driver()),
            "d1": d1,
            "d2": d2,
            "d3": lambda: d3(prior_driver()),
        }
        record, passed = operations[args.gate]()
        record["root_key"] = ROOT_KEY
    record.update(verdict="PASS" if passed else "FAIL", seconds=perf_counter() - start)
    print(json.dumps(record, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
