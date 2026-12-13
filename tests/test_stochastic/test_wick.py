"""Finite-lattice, Gaussian contraction and shifted ETDRK checks for Wick drift."""

import math
from dataclasses import FrozenInstanceError
from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import hyp1f1, ndtri
from test_block_linear import LENGTH, normwise, requires_x64

import exponax_spde as spde
from exponax_spde.noise import Matern, Modes

CLASSES = (
    spde.StochasticAllenCahn,
    spde.StochasticRealGinzburgLandau,
    spde.StochasticComplexGinzburgLandau,
)
MODELS = ("allen-cahn", "real-amplitude", "complex-amplitude")
PATHS, BATCH = 131_072, 256
Z_LIMIT = min(5, ndtri(1 - 0.01 / 40))


def _wave_squared(d, n, length, *, compressed=False):
    axis = 2 * np.pi * np.fft.fftfreq(n, length / n)
    last = 2 * np.pi * np.fft.rfftfreq(n, length / n) if compressed else axis
    return sum(np.ix_(*((axis**2,) * (d - 1)), last**2))


@pytest.mark.parametrize("d", [1, 2, 3])
@pytest.mark.parametrize("n", [7, 8])
@requires_x64
def test_lattice_sum(d, n):
    """W1. Full signed Fourier enumeration counts each real coordinate once."""
    length, nu, mass, sigma = 5, 0.75, 0.6, 0.4
    indices = ((0,) * d, (1,) * d, (n // 2,) * d)
    weights = (0.75, 1, 1.25)
    spectra = (Matern(0.7, length_scale=0.8), Modes(indices, weights, reflect=False))
    wave = _wave_squared(d, n, length)
    powers = [(1 + 0.8**2 * wave) ** -0.7, np.zeros_like(wave)]
    for mode, value in zip(indices, weights, strict=True):
        powers[1][tuple(k % n for k in mode)] = value
        powers[1][tuple(-k % n for k in mode)] = value
    for spectrum, q in zip(spectra, powers, strict=True):
        for mean_noise in (True, False):
            power = q.copy()
            if not mean_noise:
                power[(0,) * d] = 0
            expected = (sigma**2 / length**d) * np.sum(power / (2 * (mass + nu * wave)))
            result = spde.experimental.lattice_counterterm(
                diffusivity=nu,
                mass=mass,
                num_spatial_dims=d,
                domain_extent=length,
                num_points=n,
                sigma=sigma,
                noise_spectrum=spectrum,
                mean_noise=mean_noise,
            )
            step = spde.StochasticDiffusion(
                d,
                length,
                n,
                0.1,
                sigma=sigma,
                noise_spectrum=spectrum,
                mean_noise=mean_noise,
                diffusivity=nu,
            )
            from_step = spde.experimental.lattice_counterterm(
                step, diffusivity=nu, mass=mass
            )
            assert result == from_step
            with pytest.raises(FrozenInstanceError):
                result.variance = 0
            assert result.noise_profile.mean_noise == mean_noise
            assert result.noise_profile.sigma == sigma
            assert result.volume == length**d
            assert result.cutoff == (range(-(n // 2), (n + 1) // 2),) * d
            assert sum(result.rfft_multiplicities) == n
            assert result.rfft_multiplicities[0] == 1
            assert result.rfft_multiplicities[-1] == (1 if n % 2 == 0 else 2)
            error = normwise(result.variance, expected, 1e-13)
            if d == 3:
                assert result.divergent_part is None
                assert result.finite_part is None
            else:
                assert result.divergent_part == 0.0
                assert result.finite_part == result.variance
            print(
                f"W1 d={d} N={n} {type(spectrum).__name__} DC={mean_noise}: "
                f"c_N {result.variance:.9g}, relative error {error:.6g}"
            )


def _stationary_step(d, n, case, mass, sigma, spectrum):
    options = dict(mean_noise=True, noise_spectrum=spectrum)
    if case == 0:
        return spde.StochasticReactionDiffusion(
            d,
            LENGTH,
            n,
            1 / 4,
            first_order_coefficient=-mass,
            diffusivity=1,
            reaction=jnp.zeros_like,
            sigma=sigma,
            **options,
        )
    if case == 1:
        return spde.StochasticRealGinzburgLandau(
            d,
            LENGTH,
            n,
            1 / 4,
            mu=-mass,
            diffusivity=1,
            g=0,
            noise_factor=np.eye(2) * sigma / math.sqrt(2),
            **options,
        )
    return spde.StochasticComplexGinzburgLandau(
        d,
        LENGTH,
        n,
        1 / 4,
        mu=-mass,
        alpha=0.35,
        g=0,
        sigma=sigma,
        **options,
    )


@pytest.mark.slow
@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("case", [0, 1, 2], ids=["real", "real-amplitude", "complex"])
@requires_x64
def test_stationary_wick_contractions(d, case):
    r"""W2–W3. Compare finite-grid power and Wick contractions to Gaussian laws.

    Each orthonormal mode has power σ²q_k/[2(|k|²+m)] in total.
    Multiplication by 1/dx^d converts the variance for an FFT of
    unit spatial white noise, with half the total power per channel
    in the complex cases. The modal powers sum to L^d c. For X real
    Gaussian, E[X^(2j)]=(2j−1)!! c^j. For a circular complex
    Gaussian, S=|A|² is exponential with E[S^j]=j! c^j.
    """
    n = 6 + d
    mass, sigma = 0.75, 0.5
    spectrum = Matern(0.5)
    step = _stationary_step(d, n, case, mass, sigma, spectrum)
    c = spde.experimental.lattice_counterterm(
        num_spatial_dims=d,
        domain_extent=LENGTH,
        num_points=n,
        diffusivity=1,
        mass=mass,
        sigma=sigma,
        noise_spectrum=spectrum,
    ).variance
    wave = _wave_squared(d, n, LENGTH, compressed=True)
    physical_filter = np.sqrt(
        sigma**2
        * (1 + wave) ** -0.5
        / (2 * (wave + mass) * (LENGTH / n) ** d * step.num_channels)
    )
    rng = np.random.default_rng(np.random.SeedSequence([980201, d, case]))
    key = jax.random.fold_in(jax.random.fold_in(jax.random.key(980202), d), case)
    origin = (slice(None),) + (0,) * d
    axes = tuple(range(-d, 0))

    @jax.jit
    @jax.vmap
    def advance(state, path):
        return step(state, key=jax.random.fold_in(key, path))[origin]

    if case == 0:
        names = (
            "W2 real power",
            "W3 real fourth",
            "W3 real contraction",
            "W3 real cubic",
        )
        targets = np.array([c, 3 * c**2, 0, 0])
        variances = np.array([2 * c**2, 96 * c**4, 42 * c**4, 6 * c**3])
    else:
        names = ("W2 complex power", "W3 complex fourth", "W3 complex contraction")
        targets = np.array([c, 2 * c**2, 0])
        variances = np.array([c**2, 20 * c**4, 8 * c**4])

    total, squares = np.zeros_like(targets), np.zeros_like(targets)
    for offset in range(0, PATHS, BATCH):
        initial = rng.standard_normal((BATCH, step.num_channels) + (n,) * d)
        filtered = np.fft.irfftn(
            np.fft.rfftn(initial, axes=axes) * physical_filter, s=(n,) * d, axes=axes
        )
        final = np.asarray(advance(filtered, jnp.arange(offset, offset + BATCH)))
        power = np.sum(final**2, axis=1)
        if case == 0:
            x = final[:, 0]
            wick = (power - 3 * c) * x
            values = np.column_stack((power, power**2, x * wick, wick))
        else:
            values = np.column_stack((power, power**2, (power - 2 * c) * power))
        total += values.sum(axis=0)
        squares += (values**2).sum(axis=0)

    estimate = total / PATHS
    standard_error = np.sqrt(variances / PATHS)
    observed_se = np.sqrt((squares / PATHS - estimate**2) / (PATHS - 1))
    z = (estimate - targets) / standard_error
    nonzero = targets != 0
    rse = observed_se[nonzero] / np.abs(estimate[nonzero])
    print(f"d={d} case={case}: limit {Z_LIMIT:.6f}, max RSE {max(rse):.3%}")
    for name, value, target, se, measured, zk in zip(
        names, estimate, targets, standard_error, observed_se, z, strict=True
    ):
        print(
            f"{name}: {value:.9g}, target {target:.9g}, SE {se:.6g}, "
            f"observed SE {measured:.6g}, z {zk:+.6f}"
        )
    assert max(np.abs(z)) <= Z_LIMIT
    assert max(rse) <= 0.04


def _initial(d, case):
    x = np.ix_(*((LENGTH * np.arange(12) / 12,) * d))
    phase = sum(x)
    real = 0.2 + 0.12 * np.cos(phase) + 0.04 * np.sin(4 * x[0])
    imag = 0.1 + 0.1 * np.sin(phase) - 0.03 * np.cos(4 * x[0])
    return real if case == 0 else real + 1j * imag


def _channels(amplitude, case):
    return amplitude[None] if case == 0 else np.stack((amplitude.real, amplitude.imag))


def _model(d, order, case, **kwargs):
    common = dict(
        order=order,
        dealiasing_fraction=0.5,
        **kwargs,
    )
    if case == 0:
        return CLASSES[0](
            d,
            LENGTH,
            12,
            1 / 16,
            diffusivity=0.5,
            lambda_=0.65,
            use_taming=False,
            **common,
        )
    if case == 1:
        return CLASSES[1](
            d, LENGTH, 12, 1 / 16, diffusivity=0.5, mu=-0.5, g=1.5, **common
        )
    return CLASSES[2](
        d,
        LENGTH,
        12,
        1 / 16,
        mu=-0.5,
        alpha=0.35,
        beta=0.4,
        g=1.5,
        **common,
    )


def _shifted_etdrk(initial, order, degree, symbol):
    h = 1 / 16
    k = np.rint(np.fft.fftfreq(12, 1 / 12))
    mask = np.logical_and.reduce(
        np.broadcast_arrays(
            *(np.abs(axis) <= 2 for axis in np.ix_(*((k,) * initial.ndim)))
        )
    )

    def drift(fourier):
        a = np.fft.ifftn(fourier * mask)
        return mask * np.fft.fftn(-degree * np.abs(a) ** 2 * a)

    def phi(j, z):
        return h * hyp1f1(1, j + 1, z) / math.factorial(j)

    z = h * symbol
    y = np.fft.fftn(initial)
    force = drift(y)
    propagated = np.exp(z) * y
    w1, w2, w3 = (phi(j, z) for j in (1, 2, 3))
    first = propagated + w1 * force
    if order == 1:
        return np.fft.ifftn(first)
    if order == 2:
        return np.fft.ifftn(first + w2 * (drift(first) - force))

    ehalf, whalf = np.exp(z / 2), phi(1, z / 2) / 2
    stage = ehalf * y + whalf * force
    mid = drift(stage)
    if order == 3:
        last = propagated + w1 * (2 * mid - force)
        middle_sum = 2 * mid
    else:
        extra = drift(ehalf * y + whalf * mid)
        last = ehalf * stage + whalf * (2 * extra - force)
        middle_sum = mid + extra
    return np.fft.ifftn(
        propagated
        + (w1 - 3 * w2 + 4 * w3) * force
        + (2 * w2 - 4 * w3) * middle_sum
        + (4 * w3 - w2) * drift(last)
    )


@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("order", [1, 2, 3, 4])
@pytest.mark.parametrize("case", [0, 1, 2], ids=MODELS)
@requires_x64
def test_wick_shifted_step(d, order, case):
    """W4. The Wick step uses the plain cubic and its shifted linear symbol."""
    c = 1 / 8
    step = _model(d, order, case, wick_variance=c)
    initial = _initial(d, case)
    k_sq = _wave_squared(d, 12, LENGTH)
    if case == 0:
        degree = 0.65
        symbol = -0.5 * k_sq + degree + 3 * degree * c
    elif case == 1:
        degree = 1.5
        symbol = -0.5 * k_sq - 0.5 + 2 * degree * c
    else:
        degree = 1.5 * (1 + 0.4j)
        symbol = -(1 + 0.35j) * k_sq - 0.5 + 2 * degree * c
    reference = _shifted_etdrk(initial, order, degree, symbol)
    phase = sum(np.ix_(*((LENGTH * np.arange(12) / 12,) * d)))
    kick = _channels(0.01 * np.cos(phase) + 0.02j * np.sin(phase), 1)
    if case == 0:
        kick = kick[:1]
        reference = reference.real
    axes = tuple(range(-d, 0))
    advance = jax.jit(lambda u, z: step.step_with_increment(u, z))
    actual = advance(
        np.fft.rfftn(_channels(initial, case), axes=axes),
        np.fft.rfftn(kick, axes=axes),
    )
    target = np.fft.rfftn(_channels(reference, case) + kick, axes=axes)
    error = normwise(actual, target, 1e-12)
    print(f"W4 {MODELS[case]} d={d} order={order}: relative error {error:.6g}")


def _default_step(d, order, case, **kwargs):
    step = _model(d, order, case, **kwargs)
    key = jax.random.fold_in(jax.random.fold_in(jax.random.key(980203), d), order)
    advance = jax.jit(lambda u, k: step(u, key=k))
    return np.asarray(advance(_channels(_initial(d, case), case), key))


@pytest.mark.slow
@pytest.mark.parametrize("case", [0, 1, 2], ids=MODELS)
@requires_x64
def test_wick_default_path(case):
    """W5. Explicit None and the omitted keyword take the same step."""
    for d in (1, 2):
        for order in (1, 2, 3, 4):
            expected = _default_step(d, order, case)
            np.testing.assert_array_equal(
                _default_step(d, order, case, wick_variance=None), expected
            )
    print(f"W5 {MODELS[case]}: eight exact default comparisons")


def test_wick_scope():
    """W6. Forbid unvalidated schemes and the singular drift configurations."""
    forcing = (
        {"use_taming": True},
        {"scheme": "lie"},
        {"scheme": "strang"},
        {"scheme": "etdrk_taylor", "order": 2},
        {"noise_type": "multiplicative"},
        {"scheme": "ewp", "noise_type": "multiplicative"},
        {"scheme": "erkm15", "noise_type": "multiplicative"},
        {"noise_type": "multiplicative", "use_milstein": True},
        {"order": 0},
    )
    for options in forcing:
        with pytest.raises(
            ValueError, match=r"\[not yet validated\].*untamed additive"
        ):
            spde.StochasticAllenCahn(1, LENGTH, 8, 0.1, wick_variance=0.0, **options)
    for cls in CLASSES:
        with pytest.raises(ValueError, match=r"\[mathematical\].*ordering alone"):
            cls(3, LENGTH, 8, 0.1, wick_variance=0.1)
    with pytest.raises(ValueError, match=r"\[mathematical\].*degenerate roll"):
        spde.StochasticNewellWhiteheadSegel(2, LENGTH, 8, 0.1, wick_variance=0.1)
    for value in (-1, float("inf"), float("nan"), [0.1]):
        with pytest.raises(ValueError, match="finite non-negative real scalar"):
            spde.StochasticComplexGinzburgLandau(1, LENGTH, 8, 0.1, wick_variance=value)


@requires_x64
def test_lattice_growth_diagnostic():
    """Report the unsubtracted ladders and the two-dimensional finite part."""
    for d, nu, sigma in ((1, 1, 1), (2, 1, 1), (2, 0.5, 0.3), (3, 1, 1)):
        sizes = (8, 16, 32, 64, 128) if d == 3 else (16, 32, 64, 128, 256)
        last = None
        for n in sizes:
            result = spde.experimental.lattice_counterterm(
                num_spatial_dims=d,
                domain_extent=LENGTH,
                num_points=n,
                sigma=sigma,
                diffusivity=nu,
                mass=1,
                mean_noise=False,
            )
            increment = "—" if last is None else f"{result.variance - last:.9g}"
            last = result.variance
            finite = (
                "None" if result.finite_part is None else f"{result.finite_part:.9g}"
            )
            print(
                f"d={d} nu={nu:g} sigma={sigma:g} N={n}: c_N {last:.9g}, "
                f"doubling {increment}, finite part {finite}, "
                f"c_N/N {last / n:.9g}"
            )


@cache
def _wick_endpoint_statistics(n):
    """Share the registered per-grid sample across adjacent comparisons."""
    result = spde.experimental.lattice_counterterm(
        num_spatial_dims=2,
        domain_extent=LENGTH,
        num_points=n,
        sigma=0.3,
        diffusivity=0.5,
        mass=1,
        mean_noise=False,
    )
    options = dict(
        diffusivity=0.5,
        sigma=0.3,
        use_taming=False,
        order=2,
        noise_alpha=0.0,
        dealiasing_fraction=0.5,
        mean_noise=False,
    )
    with pytest.warns(spde.NoiseRegularityWarning):
        plain = spde.StochasticAllenCahn(2, LENGTH, n, 1 / 32, **options)
        wick = spde.StochasticAllenCahn(
            2, LENGTH, n, 1 / 32, wick_variance=result.variance, **options
        )
    run_plain = spde.stochastic_rollout(plain, 16, include_init=False)
    run_wick = spde.stochastic_rollout(wick, 16, include_init=False)
    initial = jnp.full((1, n, n), 0.2)
    if n == 64:
        key = jax.random.key(990301)
    else:
        key = jax.random.split(jax.random.key(980204), 2)[int(n == 32)]

    @jax.jit
    @jax.vmap
    def paired(path):
        draw = jax.random.fold_in(key, path)
        a = jnp.mean(run_plain(initial, draw)[-1] ** 2)
        b = jnp.mean(run_wick(initial, draw)[-1] ** 2)
        return jnp.array((a, b, b - a))

    values = np.concatenate(
        [np.asarray(paired(jnp.arange(i, i + 32))) for i in range(0, 128, 32)]
    )
    means = values.mean(axis=0)
    se = values.std(axis=0, ddof=1) / math.sqrt(len(values))
    return result.variance, means, se


@pytest.mark.parametrize("n", [16, 32, pytest.param(64, marks=pytest.mark.slow)])
@requires_x64
def test_nonlinear_wick_comparison_diagnostic(n):
    """Pair treatments within each grid and compare independent grid means."""
    variance, means, se = _wick_endpoint_statistics(n)
    print(
        f"N={n}: c_N {variance:.9g}, plain {means[0]:.9g} (SE {se[0]:.6g}), "
        f"Wick {means[1]:.9g} (SE {se[1]:.6g}), "
        f"paired difference {means[2]:+.9g} (SE {se[2]:.6g})"
    )
    square = means[:2] - variance
    print(
        f"N={n}: renormalised square plain {square[0]:+.9g} "
        f"(SE {se[0]:.6g}), Wick {square[1]:+.9g} (SE {se[1]:.6g})"
    )
    if n > 16:
        previous_n = n // 2
        previous_variance, previous_means, previous_se = _wick_endpoint_statistics(
            previous_n
        )
        change = square - (previous_means[:2] - previous_variance)
        change_se = np.hypot(se[:2], previous_se[:2])
        print(
            f"N={previous_n}→{n}: renormalised square change plain {change[0]:+.9g} "
            f"(SE {change_se[0]:.6g}), Wick {change[1]:+.9g} (SE {change_se[1]:.6g})"
        )
