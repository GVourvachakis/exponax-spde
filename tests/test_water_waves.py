"""Registered W1–W5 checks on deterministic water-wave helpers."""

import jax
import jax.numpy as jnp
import mpmath
import numpy as np
import pytest

import exponax_spde as spde
from exponax_spde import water_waves as waves


def _kdv(x, m, length, mean=0):
    return waves.kdv_cnoidal_wave(
        x, m, length, convection_scale=1.5, dispersivity=1 / 6, mean=mean
    )


def test_w1_elliptic_quantities_against_mpmath():
    """Recover A and E/K from u(0) and u(L/2), and K from A."""
    ctx = mpmath.mp.clone()
    ctx.dps = 50
    parameters = np.r_[
        np.geomspace(1e-6, 0.1, 20),
        np.linspace(0.15, 0.95, 19),
        1 - 10.0 ** (-np.arange(2, 13)),
    ]
    length = 7.0
    positions = np.linspace(-0.75 * length, 0.75 * length, 33)
    evaluate = jax.jit(lambda m, x: _kdv(x, m, length)[0])
    errors = []
    for m in parameters:
        crest, trough, *profile = np.asarray(
            evaluate(m, np.r_[0, length / 2, positions])
        )
        amplitude = crest - trough
        kappa = np.sqrt(amplitude * 1.5 / (12 * m * (1 / 6)))
        K = kappa * length / 2
        ratio = 1 - m - m * trough / amplitude
        cn_squared = (np.asarray(profile) - trough) / amplitude
        parameter = ctx.mpf(float(m))
        K_ref = ctx.ellipk(parameter)
        ratio_ref = ctx.ellipe(parameter) / K_ref
        expected = np.array(
            [
                float(
                    ctx.ellipfun(
                        "cn", 2 * K_ref * ctx.mpf(float(x)) / length, parameter
                    )
                    ** 2
                )
                for x in positions
            ]
        )
        errors.append(
            [
                max(abs(cn_squared - expected)),
                abs(K / float(K_ref) - 1),
                abs(ratio - float(ratio_ref)),
            ]
        )
    maxima = np.max(errors, axis=0)
    print(f"W1 cn², K, E/K errors={maxima.tolist()}")
    assert np.max(maxima) <= 1e-14


def test_w2_williams_heights():
    """Compare Fenton's fit to the registered tabulated heights."""
    data = np.fromstring(
        """
        0.032378 0.78591   0.040606 0.77545   0.048871 0.76546   0.057167 0.75585
        0.065487 0.74651   0.073826 0.73732   0.082176 0.72813   0.098895 0.70931
        0.115609 0.68940   0.132290 0.66822   0.148920 0.64593   0.165486 0.62284
        0.198411 0.57582   0.231071 0.52986   0.263505 0.48677   0.29576  0.44746
        0.32789  0.41218   0.40787  0.34044   0.56723  0.24816   0.80599  0.17500
        """,
        sep=" ",
    ).reshape(-1, 2)
    ratio, reference = data.T
    fenton = np.asarray(waves.limiting_height(1 / ratio, 1)) / reference - 1
    miche = np.asarray(waves.limiting_height(1 / ratio, 1, criterion="miche"))
    discrepancy = miche / reference - 1
    print(
        f"W2 Fenton max relative={np.max(abs(fenton)):.16g} "
        f"Miche signed range=[{discrepancy.min():.16g}, {discrepancy.max():.16g}]"
    )
    assert np.max(abs(fenton)) <= 0.005


def test_w3_cnoidal_ursell_number():
    """For b=3/2, d=1/6, A L² = 16 m K²/3 in unit depth."""
    length = 7.0
    ctx = mpmath.mp.clone()
    ctx.dps = 50
    errors = []
    for m in (0.01, 0.4, 0.9, 0.9995):
        (crest, trough), _ = _kdv(jnp.array([0, length / 2]), m, length)
        number = float(waves.ursell_number(crest - trough, length, 1))
        expected = float((ctx.mpf(16) / 3) * m * ctx.ellipk(m) ** 2)
        errors.append(abs(number / expected - 1))
    print(f"W3 relative errors={errors}")
    assert max(errors) <= 1e-12


@pytest.mark.parametrize(
    "model,m,length,mean",
    [
        ("kdv", 0.9, 7, 0),
        ("kdv", 0.9995, 25, 0.1),
        ("bbm", 0.6, 9, 0),
        ("bbm", 0.99, 22, 0),
        ("bbm", 0.9, 15, 0.2),
    ],
)
def test_w4_cnoidal_wave_returns(model, m, length, mean):
    """Evolve exactly one wave period with the corresponding package stepper."""
    points, steps = 161, 8192
    x = jnp.arange(points) * length / points
    position = jnp.r_[x, length / 2]
    options = dict(convection_scale=1.5)
    if model == "kdv":
        constructor = spde.StochasticKortewegDeVries
        options["dispersivity"] = 1 / 6
        profile, speed = waves.kdv_cnoidal_wave(
            position, m, length, mean=mean, **options
        )
        options.update(diffusivity=0, hyper_diffusivity=0)
    else:
        constructor = spde.StochasticBenjaminBonaMahony
        options.update(regularization=1 / 6, velocity=1)
        profile, speed = waves.bbm_cnoidal_wave(
            position, m, length, mean=mean, **options
        )
    dt = length / (steps * abs(float(speed)))
    stepper = constructor(1, length, points, dt, order=4, sigma=0, **options)
    initial = profile[:-1]

    @jax.jit
    def advance(values):
        state = jnp.fft.rfft(values[None])
        kick = jnp.zeros_like(state)
        final = jax.lax.fori_loop(
            0, steps, lambda _, u: stepper.step_with_increment(u, kick), state
        )
        return jnp.fft.irfft(final, n=points)[0]

    error = float(
        jnp.max(jnp.abs(advance(initial) - initial)) / abs(profile[0] - profile[-1])
    )
    print(f"W4 {model} {m=:g} {length=:g} {mean=:g} {speed=:.8g} {error=:.9g}")
    assert error <= 1e-8


def test_w5_periodic_wave_measurement():
    """Linear-interpolated crossings delimit all waves, including the seam."""
    length, points, harmonic, amplitude = 9, 161, 3, 2.3
    x = length * np.arange(points) / points
    k = 2 * np.pi * harmonic / length
    minimum = 2 * amplitude * np.cos(k * length / (2 * points))
    maximum = 2 * amplitude
    results = []
    for phase in (0, 0.37, 1.6):
        heights, lengths = waves.individual_waves(
            x, amplitude * np.cos(k * x + phase), period=length
        )
        assert len(heights) == len(lengths) == harmonic
        assert abs(lengths.sum() - length) <= 1e-12
        assert np.all(heights >= minimum - 1e-12)
        assert np.all(heights <= maximum + 1e-12)
        results.append((heights.tolist(), lengths.sum()))
    assert all(
        not a.size for a in waves.individual_waves(x, np.ones(points), period=length)
    )
    assert all(not a.size for a in waves.individual_waves([0], [1], period=length))
    print(
        f"W5 heights, total lengths={results!r}, height interval=[{minimum}, {maximum}]"
    )
