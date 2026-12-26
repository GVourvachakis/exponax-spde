"""Independent finite-grid references for the registered MLMC gates of #169."""

import argparse
import itertools
import json
from time import perf_counter
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from scipy import fft
from scipy.linalg import expm
from scipy.ndimage import map_coordinates
from scipy.special import exprel

from exponax_spde import StochasticAllenCahn, StochasticReactionDiffusion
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
    "C": (0.8296392151, -0.1646265526, -0.0620656115, -0.0268370647),
}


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


def scalar_levels(radius, step):
    """Backward Gaussian transition quadrature for the second and fourth moments.

    Each row integrates the normal density with the mean of the tamed step. An
    independent initial row evaluates at 0.7 without interpolating the state grid.
    """
    count = round(2 * radius / step)
    x = np.linspace(-radius, radius, count + 1)
    weights = np.full(x.size, step)
    weights[[0, -1]] *= 0.5
    moments = []
    for level in BASE_LEVELS:
        h = H0 / 2**level
        variance = scalar_variance(h)
        norm = weights / np.sqrt(2 * np.pi * variance)
        kernel = x[None, :] - scalar_drift(x, h)[:, None]
        np.square(kernel, out=kernel)
        kernel *= -0.5 / variance
        np.exp(kernel, out=kernel)
        kernel *= norm
        initial_row = np.exp(-((x - scalar_drift(Y0, h)) ** 2) / (2 * variance)) * norm
        second = x**2
        fourth = x**4
        for _ in range(round(T / h) - 1):
            second = kernel @ second
            fourth = kernel @ fourth
        moments.append((initial_row @ second, initial_row @ fourth))
    return np.asarray(moments)


def scalar_pair_moments(level, correction_mean, radius, n):
    """Conditional moments with two rank-one Gaussian convolutions per coarse step.

    With independent fine kicks a and b, the fine state receives a and b in
    succession. The coarse state receives exp(h)*a + b. In the backward
    operator, integrate b along (1, 1), evaluate the second fine drift, integrate
    a along (1, exp(h)), and evaluate the first fine and coarse drifts.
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
    for order in (2, 4):
        value = payoff**order
        for _ in range(round(T / (2 * h))):
            after_b = fft.irfft2(fft.rfft2(value) * second, s=value.shape)
            after_drift = map_coordinates(after_b, coords_after_b, order=5)
            after_a = fft.irfft2(fft.rfft2(after_drift) * first, s=value.shape)
            value = map_coordinates(after_a, coords_at_input, order=5)
        result.append(float(map_coordinates(value, at_initial, order=5)[0]))
    return result[0], result[1] / result[0] ** 2


def scalar_kolmogorov(radius, n):
    """Backward Kolmogorov equation at Chebyshev–Lobatto points.

    Eliminate the two end values by the homogeneous derivative conditions, then
    exponentiate the generator on the interior. Barycentric evaluation uses
    the deterministic Lobatto weights at x = 0.7.
    """
    j = np.arange(n + 1)
    x = radius * np.cos(np.pi * j / n)
    w = (-1.0) ** j
    w[[0, -1]] *= 0.5
    d = (w[None, :] / w[:, None]) / (x[:, None] - x[None, :] + np.eye(n + 1))
    d -= np.diag(np.sum(d, axis=1))
    reconstruct = np.zeros((n + 1, n - 1))
    reconstruct[1:-1] = np.eye(n - 1)
    reconstruct[[0, -1]] = -np.linalg.solve(d[np.ix_([0, n], [0, n])], d[[0, -1], 1:-1])
    generator = (x - x**3)[:, None] * d + 0.5 * SIGMA**2 * (d @ d)
    value = reconstruct @ (expm(T * (generator @ reconstruct)[1:-1]) @ x[1:-1] ** 2)
    v = w / (Y0 - x)
    return float(v @ value / v.sum())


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
    return float(np.max(np.abs(actual - expected)) / np.max(np.abs(expected)))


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
    return [
        (
            level,
            abs(reference - means[level])
            / _weak_tail(corrections[level - 3 : level], (0, 0, 0), 1)[0],
        )
        for level in range(3, 9)
    ]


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
    pde = scalar_kolmogorov(4, 144)
    pde_check = scalar_kolmogorov(8, 192)
    c_small = scalar_levels(4, 1 / 128)
    c_large = scalar_levels(8, 1 / 128)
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
            "max_domain_change_in_second_moment": float(
                np.max(abs(c_small[:, 0] - c_means))
            ),
        },
        "public_agreement_relative": agreement,
    }
    if passed:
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
        passed &= all(ratio <= 1 for case in ratios.values() for _, ratio in case)
        passed &= study["failed"] == 0
    return record, passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gate", choices=("m1",))
    args = parser.parse_args()
    if not jax.config.x64_enabled:
        raise RuntimeError("The registered reference check requires JAX_ENABLE_X64=1.")
    start = perf_counter()
    if args.gate == "m1":
        record, passed = m1()
    record.update(verdict="PASS" if passed else "FAIL", seconds=perf_counter() - start)
    print(json.dumps(record, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
