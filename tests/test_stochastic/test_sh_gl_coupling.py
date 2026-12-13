"""Exact slow-time modal laws for the registered #190b linear control."""

import math
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtri

from validation._sh_gl_coupling import (
    EPSILONS,
    READOUT,
    extract_modes,
    fixture,
    numpy_normals,
)

PATHS = 4096
BATCH = 128
LIMIT = min(5, ndtri(1 - 0.01 / (2 * 220)))
MEMBERS = ("SH", "GL", "SH Re", "SH Im", "GL Re", "GL Im", "cross", "difference")
requires_x64 = pytest.mark.skipif(not jax.config.x64_enabled, reason="Float64 gate.")


def exact_targets(epsilon):
    """Integrate products of the continuum kernels over [0,1] independently."""
    ell = 4 * math.pi
    wavenumber = 1 + epsilon * READOUT / 2
    swift = -((1 - wavenumber**2) ** 2) / epsilon**2 - 1
    amplitude = -4 * (READOUT / 2) ** 2 - 1
    results = []
    errors = []

    def integral(rate):
        return quad(lambda t: math.exp(rate * t), 0, 1, epsabs=1e-15)[0] / ell

    for r, s in zip(swift, amplitude, strict=True):
        sh, gl, cross = integral(2 * r), integral(2 * s), integral(r + s)
        diff = (
            quad(
                lambda t, r=r, s=s: (math.expm1((r - s) * t) * math.exp(s * t)) ** 2,
                0,
                1,
                epsabs=1e-15,
            )[0]
            / ell
        )
        results.append((sh, gl, sh / 2, sh / 2, gl / 2, gl / 2, cross, diff))
        errors.append(
            (
                sh,
                gl,
                sh / math.sqrt(2),
                sh / math.sqrt(2),
                gl / math.sqrt(2),
                gl / math.sqrt(2),
                math.sqrt((sh * gl + cross**2) / 2),
                diff,
            )
        )
    return np.array(results), np.array(errors) / math.sqrt(PATHS)


@pytest.mark.slow
@requires_x64
@pytest.mark.parametrize("index", range(4), ids=["eps20", "eps10", "eps05", "eps025"])
def test_sh_gl_c1_linear_coupling(index):
    """Match both powers, the channel splits, covariance and defect power.

    The normalized SH/epsilon and complex GL Wiener rates are 1/(4π).
    Itô isometry applies to their exponentials on the same Wiener path.
    For the real part of a circular Gaussian conjugate product, Isserlis'
    identity gives marginal product variance (v*w + c²)/2.
    """
    epsilon = EPSILONS[index]
    setup = fixture(epsilon, nu=-1)
    sh, gl = setup.steppers(nonlinear=False)
    initial = setup.kicks(1 - setup.duration)
    final = setup.kicks(setup.duration)

    @jax.jit
    def advance(first, second):
        a, b = initial(first)
        c, d = final(second)
        swift = jax.vmap(sh.step_with_increment)(a, c)
        amplitude = jax.vmap(gl.step_with_increment)(b, d)
        return extract_modes(swift, amplitude, setup)

    rng = np.random.default_rng(np.random.SeedSequence([104190101, index]))
    shape = (BATCH, setup.carrier, setup.swift_points, setup.amplitude_points)
    stats = []
    scale = carrier_defect = 0.0
    for _ in range(PATHS // BATCH):
        a, b = map(
            np.asarray, advance(numpy_normals(rng, *shape), numpy_normals(rng, *shape))
        )
        diff = a - b
        scale = max(scale, np.max(np.abs(b[:, 0])))
        carrier_defect = max(carrier_defect, np.max(np.abs(diff[:, 0])))
        stats.append(
            np.stack(
                (
                    abs(a) ** 2,
                    abs(b) ** 2,
                    a.real**2,
                    a.imag**2,
                    b.real**2,
                    b.imag**2,
                    (a * b.conj()).real,
                    abs(diff) ** 2,
                ),
                axis=-1,
            )
        )
    data = np.concatenate(stats)
    estimate = data.mean(axis=0)
    se = data.std(axis=0, ddof=1) / math.sqrt(PATHS)
    target, predicted_se = exact_targets(epsilon)
    select = target > 0
    z = (estimate[select] - target[select]) / predicted_se[select]
    rse = se[select] / abs(estimate[select])
    relative_defect = carrier_defect / scale
    print(
        f"C1 epsilon={epsilon}, paths={PATHS}, max |z|={max(abs(z)):.6f}/{LIMIT:.6f}, "
        f"max RSE={max(rse):.6%}, K=0 relative defect={relative_defect:.6g}"
    )
    for k, member in zip(*np.where(select), strict=True):
        print(
            f"C1 K={READOUT[k]:+d} {MEMBERS[member]}: "
            f"estimate={estimate[k, member]:.12g}, "
            f"target={target[k, member]:.12g}, SE={se[k, member]:.8g}, "
            f"reference SE={predicted_se[k, member]:.8g}"
        )
    assert np.count_nonzero(select) == 55
    assert np.max(np.abs(z)) <= LIMIT
    assert np.max(rse) <= 0.04
    assert relative_defect <= 1e-12


@requires_x64
def test_sh_gl_coupled_raw_replay():
    """Both real Fourier contracts support exact replay and OU coarsening."""
    setup = fixture(0.2, nu=-1)
    sh, gl = setup.steppers(nonlinear=False)
    coarse_sh, coarse_gl = replace(setup, duration=2 * setup.duration).steppers(
        nonlinear=False
    )
    rng = np.random.default_rng(np.random.SeedSequence([104190102, 0]))
    kick = setup.kicks(setup.duration)
    innovations = numpy_normals(
        rng,
        2,
        setup.carrier,
        setup.swift_points,
        setup.amplitude_points,
    )
    for fast, coarse, supplied in zip(
        (sh, gl), (coarse_sh, coarse_gl), kick(innovations), strict=True
    ):
        assert np.all(np.asarray(supplied[..., [0, -1]].imag) == 0)

        def compiled(stepper):
            return jax.jit(lambda state, draw: stepper.step_with_increment(state, draw))

        advance, advance_coarse = compiled(fast), compiled(coarse)
        initial = jnp.zeros_like(supplied[0])
        midpoint = advance(initial, supplied[0])
        np.testing.assert_array_equal(midpoint, advance(initial, supplied[0]))
        expected = advance(midpoint, supplied[1])
        actual = advance_coarse(initial, fast.coarsen_increments(supplied))
        absolute = np.max(np.abs(np.asarray(expected - actual)))
        assert absolute <= 1e-12 * np.max(np.abs(np.asarray(expected)))


@requires_x64
@pytest.mark.parametrize("epsilon", EPSILONS)
def test_sh_gl_s0_propagators(epsilon):
    """S0. Exponentiate both independently derived diagonal symbols.

    SH wavenumber mε/2 becomes 1+εK/2 when m=Nε+K. Dividing
    (1−(1+εK/2)²)² by ε² gives (K+εK²/4)² in slow time.
    GL wavenumber K/2 and diffusion 4 give K². Include the extreme
    Fourier modes in the max-norm test, even when their exponentials
    underflow.
    """
    for nu in (-1, 1):
        setup = fixture(epsilon, nu=nu)
        swift, amplitude = setup.steppers(nonlinear=False)
        offset = np.arange(setup.swift_points // 2 + 1) - setup.carrier
        k = np.arange(setup.amplitude_points // 2 + 1)
        r_sh = nu - (offset + epsilon * offset**2 / 4) ** 2
        swift_expected = np.exp(setup.duration * r_sh)
        gl_expected = np.exp(setup.duration * (nu - k**2))

        def compare(stepper, expected, channels):
            target = np.broadcast_to(expected, (channels, len(expected)))
            state = jnp.ones(target.shape, dtype=jnp.complex128)
            advance = jax.jit(lambda u, kick: stepper.step_with_increment(u, kick))
            output = np.asarray(advance(state, jnp.zeros_like(state)))
            absolute = float(np.max(np.abs(output - target)))
            relative = absolute / float(np.max(np.abs(target)))
            return absolute, relative

        swift_absolute, swift_relative = compare(swift, swift_expected, 1)
        gl_absolute, gl_relative = compare(amplitude, gl_expected, 2)
        print(
            f"S0 ε={epsilon}, ν={nu:+}, "
            f"SH abs={swift_absolute:.16g} rel={swift_relative:.16g}, "
            f"GL abs={gl_absolute:.16g} rel={gl_relative:.16g}"
        )
        assert swift_relative <= 1e-12
        assert gl_relative <= 1e-12
