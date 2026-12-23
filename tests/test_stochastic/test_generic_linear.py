"""Independent raw-rFFT and real orthonormal Gaussian references."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from exponax.stepper import Diffusion
from exponax.stepper.generic import GeneralLinearStepper
from scipy.stats import chi2, norm

from exponax_spde import StochasticGenericStepper, wrap_additive
from exponax_spde.noise import Modes

L = 2 * np.pi
H = 1 / 8
SIGMA = 0.7
PATHS = 4096
BATCH = 256
FAMILY = 92


def precision(enabled):
    if hasattr(jax, "enable_x64"):
        return jax.enable_x64(enabled)
    return jax.experimental.enable_x64(enabled)


def independent_symbol(d, n, coefficients):
    a0, a1, a2 = coefficients
    wave = [np.fft.fftfreq(n, L / n)] * (d - 1) + [np.fft.rfftfreq(n, L / n)]
    wave = [2j * np.pi * k for k in np.meshgrid(*wave, indexing="ij", sparse=True)]
    return (d * a0 + sum(a1 * k + a2 * k**2 for k in wave))[None]


def compare(actual, expected, tolerance=1e-13):
    actual, expected = np.asarray(actual), np.asarray(expected)
    error = float(np.max(np.abs(actual - expected)))
    scale = float(np.max(np.abs(expected)))
    assert error <= tolerance * scale
    return error / scale if scale else 0.0


@pytest.mark.parametrize("d", [1, 2, 3])
@pytest.mark.parametrize("n", [6, 7])
def test_generic_symbol_all_modes(d, n):
    coefficients = (-0.2, 0.3 if n % 2 else 0.0, 0.1)
    deterministic = GeneralLinearStepper(d, L, n, H, linear_coefficients=coefficients)
    check_symbol(deterministic, coefficients, wrap_additive)


def check_symbol(deterministic, coefficients, wrap):
    d, n = deterministic.num_spatial_dims, deterministic.num_points
    wrapper = wrap(deterministic, sigma=SIGMA, mean_noise=True)
    symbol = independent_symbol(d, n, coefficients)
    shape = symbol.shape
    modes = jnp.eye(symbol.size, dtype=jnp.complex128).reshape((-1, *shape))
    stock = jax.jit(jax.vmap(deterministic.step_fourier))(modes)
    # With a zero second kick, the wrapper transports the first by exp(h A).
    weights = jax.jit(
        jax.vmap(
            lambda a: wrapper.coarsen_increments(jnp.stack([a, jnp.zeros_like(a)]))
        )
    )(modes)
    reference = np.exp(H * symbol) * np.asarray(modes)
    assert not np.asarray(stock)[reference == 0].any()
    assert not np.asarray(weights)[reference == 0].any()
    errors = [
        max(compare(x, y) for x, y in zip(pair[0], pair[1], strict=True))
        for pair in ((stock, reference), (weights, reference), (stock, weights))
    ]
    print(
        f"symbol d={d} n={n}: stock={errors[0]:.8e}, wrapper={errors[1]:.8e}, "
        f"agreement={errors[2]:.8e}"
    )


def test_generic_zero_symbol_propagator():
    model = GeneralLinearStepper(1, L, 7, H, linear_coefficients=(0.0,))
    wrapper = wrap_additive(model, sigma=SIGMA, mean_noise=False)
    mode = jnp.zeros((1, 4), dtype=jnp.complex128).at[0, 1].set(1 + 2j)
    compare(jax.jit(lambda u: model.step_fourier(u))(mode), mode)
    compare(wrapper.coarsen_increments(jnp.stack((mode, jnp.zeros_like(mode)))), mode)


def test_generic_replay_and_coarsening():
    d, n, coefficients = 2, 7, (-0.2, 0.3, 0.1)
    model = GeneralLinearStepper(d, L, n, H, linear_coefficients=coefficients)
    wrapper = wrap_additive(model, sigma=SIGMA, mean_noise=True)
    assert isinstance(wrapper, StochasticGenericStepper)
    key = jax.random.key(641101)
    phi = independent_symbol(d, n, coefficients)
    physical = jax.random.normal(jax.random.fold_in(key, 0), (1, n, n))
    state = jnp.fft.rfftn(physical, axes=(-2, -1))
    keys = jax.random.split(key, 4)
    fine = jax.jit(jax.vmap(wrapper.sample_increment))(keys)

    @jax.jit
    def replay(state, key):
        kick = wrapper.sample_increment(key)
        return wrapper.step_fourier(state, key=key), wrapper.step_with_increment(
            state, kick
        )

    keyed, supplied = replay(state, keys[0])
    assert np.asarray(keyed).tobytes() == np.asarray(supplied).tobytes()
    compare(keyed, np.exp(H * phi) * np.asarray(state) + np.asarray(fine[0]))
    compare(
        wrapper.step(physical, key=keys[0]),
        np.fft.irfftn(np.asarray(keyed), s=(n, n), axes=(-2, -1)),
    )
    for m in (2, 4):
        coarse = wrap_additive(
            GeneralLinearStepper(d, L, n, m * H, linear_coefficients=coefficients),
            sigma=SIGMA,
            mean_noise=True,
        )
        weights = np.exp(H * np.arange(m - 1, -1, -1)[:, None, None, None] * phi)
        combined = jax.jit(lambda x: wrapper.coarsen_increments(x))(fine[:m])
        propagated = state
        for kick in fine[:m]:
            propagated = wrapper.step_with_increment(propagated, kick)
        kick_error = compare(combined, (weights * np.asarray(fine[:m])).sum(axis=0))
        endpoint_error = compare(
            coarse.step_with_increment(state, combined), propagated
        )
        print(f"coarsen m={m}: kick={kick_error:.8e}, endpoint={endpoint_error:.8e}")


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_generic_zero_noise_is_same_path(dtype):
    n = 7
    with precision(dtype == jnp.float64):
        deterministic = GeneralLinearStepper(1, L, n, H, linear_coefficients=(0.0,))
        wrapper = wrap_additive(deterministic, sigma=0.0, mean_noise=False)
        key = jax.random.key(641102)
        u = jnp.asarray([[-0.0, 0.0, -0.5, 0.25, 0.0, 0.0, 1.0]], dtype=dtype)
        u_hat = jnp.fft.rfft(u).at[0, 0].set(complex(-0.0, -0.0))

        @jax.jit
        def both(u, u_hat):
            return (
                wrapper.step(u, key=key),
                deterministic.step(u),
                wrapper.step_fourier(u_hat, key=key),
                deterministic.step_fourier(u_hat),
            )

        a, b, c, d = both(u, u_hat)
        assert np.asarray(a).dtype == np.asarray(b).dtype == dtype
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
        assert np.asarray(c).tobytes() == np.asarray(d).tobytes()
        kick = wrapper.sample_increment(key)
        assert kick.dtype == u_hat.dtype and not np.asarray(kick).any()
        compare(wrapper.step_with_increment(u_hat, jnp.ones_like(kick)), d + 1)


def test_generic_rejected_configurations_and_explicit_symbol():
    coefficients = (-0.2, 0.0, 0.1)
    model = GeneralLinearStepper(2, L, 6, H, linear_coefficients=coefficients)
    symbol = independent_symbol(2, 6, coefficients)

    def make(**kwargs):
        return wrap_additive(model, sigma=SIGMA, mean_noise=True, **kwargs)

    wrapper = make(linear_symbol=symbol.real)
    for wrong, match in (
        (symbol[0], "shape"),
        (symbol.astype(np.complex64), "dtype"),
        (symbol * np.nan, "finite"),
        (symbol + 1, "coefficients"),
        (symbol + 1j * (np.indices(symbol.shape)[2] == 3), "Hermitian"),
    ):
        with pytest.raises(ValueError, match=match):
            make(linear_symbol=wrong)
    for nyquist_face in (0, 3):
        wrong = symbol.copy()
        wrong[0, 1, nyquist_face] += 1j
        with pytest.raises(ValueError, match="Hermitian"):
            make(linear_symbol=wrong)
    with pytest.raises(ValueError, match="odd grid"):
        wrap_additive(GeneralLinearStepper(2, L, 6, H), sigma=SIGMA, mean_noise=True)
    with pytest.raises(ValueError, match="GeneralLinearStepper"):
        wrap_additive(Diffusion(2, L, 6, H), sigma=SIGMA, mean_noise=True)
    with pytest.raises(TypeError, match="mean_noise"):
        wrap_additive(model, sigma=SIGMA)
    key = jax.random.key(641102)
    kick = wrapper.sample_increment(key)
    for state in (kick[0], kick.astype(jnp.complex64)):
        with pytest.raises(ValueError, match="state"):
            wrapper.step_fourier(state, key=key)
    for wrong in (kick[0], kick.astype(jnp.complex64)):
        with pytest.raises(ValueError, match="increment"):
            wrapper.step_with_increment(kick, wrong)
    with pytest.raises(ValueError, match="r >= 2"):
        wrapper.coarsen_increments(kick[None])
    with pytest.raises(ValueError, match="state"):
        wrapper.step(jnp.zeros((1, 6, 6), dtype=jnp.float32), key=key)
    object.__setattr__(model, "num_channels", 2)
    with pytest.raises(ValueError, match="one channel"):
        make()


def test_generic_float32_kick_and_1d_directional_support():
    """Same supplied kick as the real-dtype-independent advection oracle."""
    dt = H
    with precision(False):
        model = GeneralLinearStepper(1, L, 7, dt)
        wrapper = wrap_additive(
            model,
            sigma=SIGMA,
            mean_noise=False,
            noise_spectrum=Modes([(1,)], reflect=False),
        )
        state = jnp.ones((1, 4), dtype=jnp.complex64)
        kick = wrapper.sample_increment(jax.random.key(641102))
        actual = wrapper.step_with_increment(state, kick)
    assert actual.dtype == kick.dtype == jnp.complex64
    assert np.array_equal(np.flatnonzero(kick), [1])
    compare(
        actual, np.exp(dt * independent_symbol(1, 7, (0.0, -0.1, 0.01))) + kick, 1e-5
    )


LAW_CASES = (
    (
        2,
        6,
        (-0.2, 0.0, 0.1),
        ((0, 0), (1, 0), (0, 3), (1, 3)),
        (0.7, 1.3, 1.1, 0.9),
        True,
        True,
    ),
    (1, 7, (0.0, 0.0, 0.0), ((0,), (1,)), (0.7, 1.3), False, True),
    (2, 7, (-0.2, 0.3, 0.1), ((1, 2), (2, 0)), (0.7, 1.3), False, False),
)


def law_coordinates(d, n, modes, powers, dc):
    indices, components, scale, q = [], [], [], []
    initial = np.zeros((1,) + (n,) * (d - 1) + (n // 2 + 1,), np.complex128)
    touched = np.zeros(initial.shape, bool)
    for k, power in zip(modes, powers, strict=True):
        if not dc and not any(k):
            continue
        index = (0, *k)
        nyquist_or_zero = k[-1] == 0 or (n % 2 == 0 and k[-1] == n // 2)
        antipode = (0, *[(-i) % n for i in k[:-1]], k[-1])
        real_only = nyquist_or_zero and antipode == index
        initial[index] = (1 + sum(k) / 2) * (1 if real_only else 1 - 0.5j)
        touched[index] = True
        if nyquist_or_zero:
            initial[antipode] = initial[index].conjugate()
            touched[antipode] = True
        for c in range(1 if real_only else 2):
            indices.append(index)
            components.append(c)
            scale.append(np.sqrt((1 if real_only else 2) * L**d) / n**d)
            q.append(power)
    return (
        initial,
        touched,
        indices,
        np.asarray(components),
        np.asarray(scale),
        np.asarray(q),
    )


def central_gate(label, residual, variance):
    count = residual.shape[0]
    means = residual.mean(axis=0)
    powers = (residual**2).mean(axis=0)
    mean_z = means / np.sqrt(variance / count)
    power_z = (powers / variance - 1) * np.sqrt(count / 2)
    quantile = count * powers / variance
    power_p = 2 * np.minimum(chi2.cdf(quantile, count), chi2.sf(quantile, count))
    mean_p = 2 * norm.sf(np.abs(mean_z))
    cross = []
    for i, j in zip(*np.triu_indices(variance.size, 1), strict=True):
        a, b = residual[:, i], residual[:, j]
        cross.append(float(np.dot(a, b) / np.sqrt(variance[j] * np.dot(a, a))))
    cross = np.asarray(cross)
    cross_p = 2 * norm.sf(np.abs(cross))
    rse = (residual**2).std(axis=0, ddof=1) / (np.sqrt(count) * powers)
    for i in range(variance.size):
        print(
            f"{label} coordinate {i}: expected variance={variance[i]:.8g}, "
            f"variance ratio={powers[i] / variance[i]:.8g}, mean z={mean_z[i]:.6g}, "
            f"power z={power_z[i]:.6g}, RSE={rse[i]:.5%}"
        )
    print(
        f"{label} cross z={np.array2string(cross, precision=6)}; "
        f"min p={np.min(np.r_[power_p, mean_p, cross_p]):.8g}"
    )
    assert np.max(np.abs(np.r_[power_z, mean_z, cross])) <= 5
    assert np.min(np.r_[power_p, mean_p, cross_p]) >= 0.01 / FAMILY
    assert rse.max() <= 0.04


@pytest.mark.parametrize(
    "case", range(len(LAW_CASES)), ids=["damped", "zero", "rotating"]
)
def test_generic_exact_modal_laws(case):
    """Modal raw variance is M sigma² q/dx^d times the OU time integral.

    Real orthonormal coefficients multiply a raw rFFT coordinate by sqrt(L^d)/M
    at DC and Nyquist, and sqrt(2 L^d)/M on a conjugate pair. Their variance is
    then sigma² q times the same integral, including the zero-symbol limit.
    """
    check_modal_laws(case, GeneralLinearStepper, 641100, wrap_additive)


def check_modal_laws(case, make_stepper, namespace, wrap):
    d, n, coefficients, modes, weights, dc, reflect = LAW_CASES[case]
    initial, allowed, indices, component, scale, q = law_coordinates(
        d, n, modes, weights, dc
    )
    a = independent_symbol(d, n, coefficients)
    spectrum = Modes(modes, weights, reflect=reflect)
    fine, wide = (
        wrap(
            make_stepper(d, L, n, m * H, linear_coefficients=coefficients),
            sigma=SIGMA,
            mean_noise=dc,
            noise_spectrum=spectrum,
        )
        for m in (1, 4)
    )
    initial_jax = jnp.asarray(initial)
    root = jax.random.fold_in(jax.random.key(namespace), case)

    def trial(i):
        key = jax.random.fold_in(root, i)
        kicks = jax.vmap(fine.sample_increment)(
            jax.vmap(lambda j: jax.random.fold_in(key, j))(jnp.arange(4))
        )
        coarse = fine.coarsen_increments(kicks)
        return (
            kicks,
            coarse,
            fine.step_with_increment(initial_jax, kicks[0]),
            wide.step_with_increment(initial_jax, coarse),
        )

    batch = jax.jit(jax.vmap(trial))
    pick = tuple(zip(*indices, strict=True))
    selected_a = a[pick]
    summaries = [[], []]
    for offset in range(0, PATHS, BATCH):
        kicks, coarse, a1, a4 = map(
            np.asarray, batch(jnp.arange(offset, offset + BATCH))
        )
        assert not kicks[..., ~allowed].any()
        assert not coarse[..., ~allowed].any()
        for k in indices:
            self_conjugate = all(2 * f % n == 0 for f in k[1:])
            if self_conjugate:
                assert not kicks[(slice(None), slice(None), *k)].imag.any()
                assert not coarse[(slice(None), *k)].imag.any()
        for b, m, store in zip((a1, a4), (1, 4), summaries, strict=True):
            mean = np.exp(m * H * selected_a) * initial[pick]
            residual = b[(slice(None), *pick)] - mean
            store.append(scale * np.where(component == 0, residual.real, residual.imag))
    for m, samples in zip((1, 4), summaries, strict=True):
        decay = 2 * selected_a.real
        integral = np.full_like(decay, m * H)
        np.divide(np.expm1(m * H * decay), decay, where=decay != 0, out=integral)
        central_gate(
            f"case {case}, m={m}", np.concatenate(samples), SIGMA**2 * q * integral
        )
