"""Independent modal laws for the diagonal multi-field convolution."""

import math
import warnings

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import ndtri

import exponax_spde as spde
from exponax_spde.noise import Conservative, Matern, Modes

LENGTH = 2 * math.pi
H = 0.25
PATHS = 8192
BOUND = 1e-13
Z_LIMIT = min(5, ndtri(1 - 0.01 / (2 * 512)))
NU = np.array([0.25, 0.125])
SHIFT = np.array([-0.5, -0.5])
B = ((1,), (-1,))
WEIGHTS = (0.75, 0.5, 1.25)
requires_x64 = pytest.mark.skipif(not jax.config.x64_enabled, reason="Float64 gate.")


def grid_state(d, n, c):
    x = jnp.arange(n) * (LENGTH / n)
    grids = jnp.meshgrid(*([x] * d), indexing="ij")
    wave = jnp.sum(jnp.stack(grids), axis=0)
    return jnp.stack([0.5 + 0.125 * jnp.cos(wave + i) for i in range(c)])


def gray_reaction(u):
    x, y = u
    xy2 = x * y**2
    return jnp.stack((0.04 * (1 - x) - xy2, -(0.04 + 0.06) * y + xy2))


def compile_call(method):
    # A bound Equinox method hashes its array-bearing instance under jax.jit.
    return jax.jit(lambda *args, **kwargs: method(*args, **kwargs))


def normwise(actual, expected, limit=BOUND):
    actual, expected = np.asarray(actual), np.asarray(expected)
    error = np.max(np.abs(actual - expected))
    scale = np.max(np.abs(expected))
    assert error <= limit * scale
    return error / scale if scale else error


@pytest.mark.parametrize(
    "d,order", [(d, p) for d in (1, 2) for p in (1, 2, 3, 4)] + [(3, 2)]
)
@requires_x64
def test_zero_noise_bitwise_parity(d, order):
    """Keyed zero-noise presets invoke the stock step, without drawing a kick."""
    key = jax.random.fold_in(jax.random.key(70000), 4 * d + order)
    args = (d, LENGTH, 8, 0.125)
    for cls, stock, c in (
        (spde.StochasticGrayScott, ex.stepper.reaction.GrayScott, 2),
        (spde.StochasticFisherKPP, ex.stepper.reaction.FisherKPP, 1),
    ):
        step = cls(*args, order=order, sigma=(0,) * c)
        ref = stock(*args, order=order)
        state = grid_state(d, 8, c)
        np.testing.assert_array_equal(
            compile_call(step.step)(state, key=key), compile_call(ref.step)(state)
        )
        if c == 2:
            system = spde.StochasticReactionDiffusionSystem(
                *args,
                order=order,
                diffusivity=(2e-5, 1e-5),
                reaction=gray_reaction,
                sigma=(0, 0),
            )
            np.testing.assert_array_equal(
                compile_call(system.step)(state, key=key),
                compile_call(step.step)(state, key=key),
            )
    print("Both presets and the general Gray–Scott split: bitwise equal.")


@pytest.mark.parametrize("d", [1, 2])
def test_supplied_increment_oracle(d):
    """The inverse raw rFFT converts the supplied kick back to physical units."""
    n = 8
    for cls, stock, c in (
        (spde.StochasticGrayScott, ex.stepper.reaction.GrayScott, 2),
        (spde.StochasticFisherKPP, ex.stepper.reaction.FisherKPP, 1),
    ):
        args = (d, LENGTH, n, 0.125)
        step = cls(*args, sigma=(0.1,) * c)
        ref = stock(*args)
        u = grid_state(d, n, c)
        axes = tuple(range(1, d + 1))
        u_hat = ex.fft(u, num_spatial_dims=d)
        kick = jnp.asarray(
            np.fft.rfftn(np.asarray(u) * 0.125, axes=axes), dtype=u_hat.dtype
        )
        actual = np.fft.irfftn(
            np.asarray(compile_call(step.step_with_increment)(u_hat, kick)),
            s=(n,) * d,
            axes=axes,
        )
        expected = np.asarray(ref.step(u)) + np.fft.irfftn(
            np.asarray(kick), s=(n,) * d, axes=axes
        )
        limit = BOUND if jax.config.x64_enabled else 1e-5
        print(
            f"{cls.__name__}: relative error {normwise(actual, expected, limit):.3e}."
        )


def modes(d, n):
    return ((0,), (1,), (n // 2,)) if d == 1 else ((0, 0), (1, 0), (n // 2, n // 2))


def zero(u):
    return jnp.zeros_like(u)


def linear(
    d, n, h=H, mean=(True, True), independent=False, *, nu=NU, shift=SHIFT, mixing=B
):
    spectrum = Modes(modes(d, n), WEIGHTS, reflect=False)
    spec = (
        dict(sigma=(1, 0.5), noise_spectrum=(spectrum, spectrum))
        if independent
        else dict(noise_factor=mixing, noise_spectrum=spectrum)
    )
    return spde.StochasticReactionDiffusionSystem(
        d,
        LENGTH,
        n,
        h,
        order=1,
        diffusivity=nu,
        first_order_coefficient=shift,
        reaction=zero,
        mean_noise=mean,
        **spec,
    )


def expected_covariance(
    k, weight, mean, independent=False, *, horizon=H, stationary=False
):
    lam = SHIFT - NU * sum(i * i for i in k)
    rates = lam[:, None] + lam[None, :]
    power = np.diag([1, 0.25]) if independent else np.array(B) @ np.array(B).T
    if not any(k):
        power = power * np.outer(mean, mean)
    return (
        weight
        * power
        * (-1 / rates if stationary else np.expm1(horizon * rates) / rates)
    )


def batch_draw(fn, key, paths=PATHS):
    draw = jax.jit(jax.vmap(fn))
    return np.concatenate(
        [
            np.asarray(
                draw(
                    jax.vmap(lambda i: jax.random.fold_in(key, i))(
                        jnp.arange(b, b + 256)
                    )
                )
            )
            for b in range(0, paths, 256)
        ]
    )


def real_coordinates(draws, mode, d, n):
    """Unnormalised FFT: self modes have P^2/V power, pairs half per part."""
    k = tuple(i % n for i in mode)
    coeff = draws[(slice(None), slice(None), *k)]
    self_conjugate = all((2 * i) % n == 0 for i in k)
    scale = LENGTH ** (d / 2) / n**d
    if self_conjugate:
        if d == 1:
            assert np.all(coeff.imag == 0)
        return coeff.real * scale
    # The listed modes contain just one representative of each pair.
    return np.concatenate((coeff.real, -coeff.imag), axis=1) * (scale * math.sqrt(2))


def check_law(draws, d, n, mean, independent=False, *, horizon=H, stationary=False):
    results = []
    for mode, weight in zip(modes(d, n), WEIGHTS, strict=True):
        x = real_coordinates(draws, mode, d, n)
        cov = expected_covariance(
            mode, weight, mean, independent, horizon=horizon, stationary=stationary
        )
        if x.shape[1] == 4:
            cov = np.kron(np.eye(2), cov)
        for i in range(cov.shape[0]):
            if cov[i, i] == 0:
                assert np.all(x[:, i] == 0)
                continue
            for j in range(i + 1):
                if cov[j, j] == 0:
                    continue
                product = x[:, i] * x[:, j]
                observed = np.mean(product)
                target = cov[i, j]
                exact_se = np.sqrt((cov[i, i] * cov[j, j] + target**2) / len(x))
                z = abs(observed - target) / exact_se
                rse = (
                    np.std(product, ddof=1) / (np.sqrt(len(x)) * abs(observed))
                    if target
                    else 0
                )
                assert z <= Z_LIMIT, (mode, i, j, z, Z_LIMIT)
                assert rse <= 0.04
                results.append((z, rse))
    zero_mode = (2,) if d == 1 else (0, 1)
    assert np.all(draws[(slice(None), slice(None), *zero_mode)] == 0)
    z, rse = np.max(results, axis=0)
    print(
        f"Modal family: {len(results)} comparisons, max |z|={z:.4f}, "
        f"max RSE={100 * rse:.3f}%."
    )


@pytest.mark.parametrize(
    "case,d,n,mean,independent,coarse",
    [
        (0, 1, 6, (True, True), False, False),
        (1, 1, 7, (False, True), False, False),
        (2, 2, 6, (True, False), False, False),
        (3, 1, 6, (False, False), True, False),
        (4, 1, 6, (True, True), False, True),
    ],
)
@requires_x64
def test_kick_covariance(case, d, n, mean, independent, coarse):
    """Real L2 coordinates use h*phi1((lambda_i+lambda_j)*h), no time factor twice."""
    step = linear(d, n, mean=mean, independent=independent)
    key = (
        jax.random.key(71200)
        if d == 2
        else jax.random.fold_in(jax.random.key(70100), case)
    )
    if coarse:

        def sample(key):
            kicks = jax.vmap(step.sample_increment)(jax.random.split(key, 2))
            return step.coarsen_increments(kicks)
    else:
        sample = step.sample_increment
    check_law(
        batch_draw(sample, key), d, n, mean, independent, horizon=2 * H if coarse else H
    )


@pytest.mark.parametrize("zero_row", [False, True])
def test_2d_kick_structure_float32_and_float64(zero_row):
    """Round 71 D5: conjugate partners can round differently in the real FFT."""
    n = 6
    x64 = jax.config.x64_enabled
    dtol = BOUND if x64 else 1e-5
    step = linear(2, n, mean=(True, zero_row), mixing=((1,), (0,)) if zero_row else B)
    key = jax.random.fold_in(jax.random.key(71100 if x64 else 71101), int(zero_row))
    draws = batch_draw(step.sample_increment, key)
    assert draws.dtype == (np.complex128 if x64 else np.complex64)
    k = np.arange(n)
    faces = draws[..., (0, n // 2)]
    partners = faces[..., -k % n, :].conj()
    self_conjugate = (2 * k % n) == 0
    scale = np.max(np.abs(draws))
    error = np.max(np.abs((faces - partners)[..., ~self_conjugate, :]))
    imag = np.max(np.abs(faces[..., self_conjugate, :].imag))
    assert error <= dtol * scale
    assert imag <= dtol * scale

    active = np.zeros((n, n // 2 + 1), dtype=bool)
    for i, j in modes(2, n):
        active[i, j] = active[-i % n, j] = True
    assert np.all(draws[..., ~active] == 0)
    if zero_row:
        assert np.all(draws[:, 1] == 0)
    else:
        assert np.all(draws[:, 1, 0, 0] == 0)
    print(
        f"scale={scale:.6g}; conjugacy {error:.3e} ({error / scale:.3e} relative); "
        f"self imaginary {imag:.3e} ({imag / scale:.3e} relative); zero factors exact."
    )


@pytest.mark.parametrize("same,channels", [(False, 2), (True, 2), (False, 3)])
@requires_x64
def test_deterministic_factor_rank(same, channels):
    """Recover the modal linear map from public samples with known white inputs."""
    nu = (0.25, 0.25 if same else 0.125, 0.0625)[:channels]
    shift = (-0.5,) * channels
    mixing = ((1,), (-1,), (1,))[:channels]
    step = linear(1, 6, mean=True, nu=nu, shift=shift, mixing=mixing)
    keys = jax.random.split(
        jax.random.fold_in(jax.random.key(70400), channels + same), 8
    )
    white = jax.vmap(lambda k: jax.random.normal(k, (channels, 6), dtype=jnp.float64))(
        keys
    )
    w_hat = np.fft.rfft(np.asarray(white), axis=-1)
    kicks = np.asarray(jax.vmap(step.sample_increment)(keys))
    for k, rank in ((0, 1), (1, 1 if same else channels), (2, 0)):
        factor = np.linalg.lstsq(w_hat[:, :, k], kicks[:, :, k], rcond=None)[0]
        if rank == 0:
            assert np.all(factor == 0)
            continue
        singular = np.linalg.svd(factor, compute_uv=False)
        assert np.count_nonzero(singular > 1e-12 * singular[0]) == rank
        lam = -0.5 - np.asarray(nu) * k**2
        rates = lam[:, None] + lam[None, :]
        expected = (
            WEIGHTS[k]
            * (np.array(mixing) @ np.array(mixing).T)
            * np.expm1(H * rates)
            / (rates * (LENGTH / 6))
        )
        normwise(factor.T @ factor.conj(), expected)
        print(f"k={k}: factor rank {rank}, singular values {singular}.")


def stationary_start():
    """Independent NumPy initial states in real Fourier coordinates."""
    rng = np.random.default_rng(70200)
    state = np.zeros((PATHS, 2, 4), dtype=complex)
    for (k,), weight in zip(modes(1, 6), WEIGHTS, strict=True):
        cov = expected_covariance((k,), weight, (True, True), stationary=True)
        a = rng.multivariate_normal(np.zeros(2), cov, size=PATHS)
        scale = 6 / math.sqrt(LENGTH)
        if k not in (0, 3):
            b = rng.multivariate_normal(np.zeros(2), cov, size=PATHS)
            a = (a - 1j * b) / math.sqrt(2)
        state[:, :, k] = a * scale
    return state


@pytest.mark.parametrize("stationary", [False, True])
@requires_x64
def test_linear_modal_laws(stationary):
    """Exact finite covariance or invariant Lyapunov covariance in L2 coordinates."""
    step = linear(1, 6)
    initial = (
        stationary_start() if stationary else np.zeros((PATHS, 2, 4), dtype=complex)
    )
    key = jax.random.fold_in(jax.random.key(70200), int(stationary))

    def advance(i, u):
        first, second = jax.random.split(jax.random.fold_in(key, i))
        return step.step_fourier(step.step_fourier(u, key=first), key=second)

    run = jax.jit(jax.vmap(advance))
    final = np.concatenate(
        [
            np.asarray(run(jnp.arange(i, i + 256), initial[i : i + 256]))
            for i in range(0, PATHS, 256)
        ]
    )
    check_law(final, 1, 6, (True, True), horizon=2 * H, stationary=stationary)


@requires_x64
def test_coarse_fine_replay_and_consumers():
    """Coarsening retains the same Brownian path and channel propagation."""
    fine, coarse = linear(1, 6), linear(1, 6, 2 * H)
    u = grid_state(1, 6, 2)
    u_hat = ex.fft(u, num_spatial_dims=1)
    key = jax.random.fold_in(jax.random.key(70100), 5)
    kicks = jax.vmap(fine.sample_increment)(jax.random.split(key, 2))
    combine = compile_call(fine.coarsen_increments)(kicks)
    fine_step = compile_call(fine.step_with_increment)
    a = fine_step(fine_step(u_hat, kicks[0]), kicks[1])
    coarse_step = compile_call(coarse.step_with_increment)
    b = coarse_step(u_hat, combine)
    error = normwise(a, b)
    np.testing.assert_array_equal(b, coarse_step(u_hat, combine))
    trajectory = spde.stochastic_rollout(fine, 2, include_init=False)(u, key)
    assert trajectory.shape == (2, *u.shape)
    result = spde.richardson_weak_extrapolation(
        coarse,
        fine,
        u,
        1,
        key,
        num_samples=4,
        coupled=True,
        observable=lambda x: jnp.mean(x**2),
    )
    normwise(result["mean_fine"], result["mean_coarse"])
    print(f"Two-step linear path coarsening: normwise {error:.3e}.")


def test_validate_noise_parameters_and_screen():
    common = dict(diffusivity=(0.25, 0), reaction=zero)
    args = (2, LENGTH, 6, H)
    ctor = spde.StochasticReactionDiffusionSystem
    with pytest.warns(spde.NoiseRegularityWarning, match="Channel 0"):
        ctor(*args, sigma=(0.1, 0), noise_alpha=(0, 0), **common)
    with pytest.warns(spde.NoiseRegularityWarning, match="Channel 1"):
        ctor(*args, sigma=(0, 0.1), noise_alpha=(1, 1), **common)
    with pytest.warns(spde.NoiseRegularityWarning, match="Channel 0"):
        ctor(
            *args,
            sigma=(0.1, 0),
            noise_spectrum=(Conservative(Matern(1)), Matern(2)),
            **common,
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error", spde.NoiseRegularityWarning)
        ctor(*args, sigma=(0.1, 0), noise_alpha=(0.1, 0), **common)
    with pytest.raises(ValueError, match="excludes sigma"):
        ctor(*args, sigma=(0, 0), noise_factor=B, noise_spectrum=Matern(2), **common)
    with pytest.raises(ValueError, match="2 rows"):
        ctor(*args, noise_factor=((1,),), noise_spectrum=Matern(2), **common)
    with pytest.raises(ValueError, match="noise_alpha or noise_spectrum"):
        ctor(*args, noise_alpha=(1, 1), noise_spectrum=(Matern(2), Matern(2)), **common)
    with pytest.raises(ValueError, match="mean_noise"):
        ctor(*args, mean_noise=(True,), **common)
    print("Regularity boundary, conservative shift, silent inactive channels.")


@pytest.mark.slow
@requires_x64
def test_grayscott_coupled_refinement_diagnostic():
    """Independent paths couple every ETDRK2 level by exact linear coarsening."""
    n = 16
    steps = (8, 16, 32, 64, 256)
    steppers = tuple(
        spde.StochasticGrayScott(
            1,
            LENGTH,
            n,
            1 / count,
            order=2,
            noise_alpha=(3, 3),
            sigma=(0.1, 0.07),
        )
        for count in steps
    )
    fine = steppers[-1]
    x = jnp.arange(n) * (LENGTH / n)
    initial = ex.fft(
        jnp.stack((0.8 + 0.1 * jnp.cos(x), 0.2 + 0.05 * jnp.sin(x))), num_spatial_dims=1
    )

    def simulate(key):
        kicks = jax.vmap(fine.sample_increment)(jax.random.split(key, steps[-1]))

        def evolve(stepper, inputs):
            return jax.lax.scan(
                lambda u, kick: (stepper.step_with_increment(u, kick), None),
                initial,
                inputs,
            )[0]

        reference = evolve(fine, kicks)
        errors = []
        for count, stepper in zip(steps[:-1], steppers[:-1], strict=True):
            grouped = kicks.reshape(count, steps[-1] // count, *kicks.shape[1:])
            coarse = jax.vmap(fine.coarsen_increments)(grouped)
            error = ex.ifft(
                evolve(stepper, coarse) - reference, num_spatial_dims=1, num_points=n
            )
            errors.append(LENGTH * jnp.sum(error**2) / n)
        return jnp.stack(errors)

    squared = batch_draw(simulate, jax.random.key(70300), paths=1024)
    rms = np.sqrt(squared.mean(axis=0))
    se = squared.std(axis=0, ddof=1) / (2 * rms * np.sqrt(len(squared)))
    h = 1 / np.array(steps[:-1])
    slope = np.polyfit(np.log(h), np.log(rms), 1)[0]
    print(
        f"DIAGNOSTIC RMS {rms.tolist()}, SE {se.tolist()}, fit {slope:.4f}, "
        f"local {(-np.diff(np.log2(rms))).tolist()}."
    )
    assert np.isfinite(rms).all()
