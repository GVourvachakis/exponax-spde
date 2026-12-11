"""Registered finite-grid Itô Euler–Maruyama checks for #174 PR-2."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import chi2, norm, t
from test_reaction_diffusion_lie import bootstrap, normwise_error, squared_wavenumbers

from exponax_spde import StochasticAllenCahn, StochasticReactionDiffusion
from exponax_spde.noise import Modes

LENGTH = 2 * np.pi
N, NU, C, B = 32, 0.05, 0.3, 0.4
LEVELS = (3, 4, 5, 6, 7)
PATHS, BATCH = 8192, 256
BOUND = 1e-13
DIAGONAL_SIGMA = B * math.sqrt(LENGTH)
requires_x64 = pytest.mark.skipif(not jax.config.x64_enabled, reason="Float64 gate.")


def zero_reaction(u):
    return jnp.zeros_like(u)


def cubic(u):
    return -1.8 * u**3


def em(d, n, h, **kwargs):
    config = dict(
        scheme="etdrk",
        order=1,
        noise_type="multiplicative",
        reaction=zero_reaction,
        diffusivity=NU,
        first_order_coefficient=C,
    )
    return StochasticReactionDiffusion(d, LENGTH, n, h, **(config | kwargs))


def diagonal(h, sigma=DIAGONAL_SIGMA):
    return em(
        1,
        N,
        h,
        sigma=sigma,
        noise_spectrum=Modes([(0,)], (1,), reflect=False),
        mean_noise=True,
    )


def initial_hat():
    x = LENGTH * np.arange(N) / N
    field = (
        0.35
        + 0.20 * np.cos(x)
        + 0.10 * np.sin(x)
        + 0.07 * np.cos(2 * x)
        - 0.05 * np.sin(2 * x)
        + 0.04 * np.cos(3 * x)
        + 0.03 * np.sin(3 * x)
    )
    return np.fft.rfft(field[None])


def sample_batches(function, key, paths=PATHS):
    """Keep only one 256-path solver batch and the host summaries."""
    chunks = []
    for start in range(0, paths, BATCH):
        keys = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(
            key, jnp.arange(start, start + BATCH)
        )
        chunks.append(np.asarray(function(keys)))
    return np.concatenate(chunks)


def family(samples, target):
    observed = samples.mean(axis=0)
    se = samples.std(axis=0, ddof=1) / np.sqrt(len(samples))
    return observed, (observed - target) / se, se / abs(observed)


def check_family(z, relative_se, comparisons, exact_p=1.0, *, paths=PATHS):
    max_z, max_rse = np.max(np.abs(z)), np.max(relative_se)
    cutoff = min(5.0, t.ppf(1 - 0.01 / (2 * comparisons), paths - 1))
    print(
        f"family={comparisons}, max |z|={max_z:.9g} (limit {cutoff:.9g}), "
        f"max RSE={max_rse:.9g}; min exact p where applicable={exact_p:.9g}"
    )
    if not np.isfinite([max_z, max_rse, exact_p]).all():
        pytest.fail("FAIL: nonfinite family result")
    if max_z > cutoff or exact_p < 0.01 / comparisons:
        pytest.fail("FAIL: the registered family tolerance was exceeded")
    if max_rse > 0.04:
        pytest.fail("INCONCLUSIVE: measured relative SE exceeded 4%")


def real_modes(states):
    raw = states[..., 0, :4]
    pairs = np.stack((raw[..., 1:].real, -raw[..., 1:].imag), axis=-1)
    pairs = pairs.reshape((*raw.shape[:-1], 6))
    return (
        np.concatenate(
            (raw[..., :1].real * np.sqrt(LENGTH), pairs * np.sqrt(2 * LENGTH)), axis=-1
        )
        / N
    )


@requires_x64
@pytest.mark.slow
def test_em_diagonal_chain_moments():
    """A raw DC draw of variance N*h/dx gives physical variance h/L.

    With sigma=b*sqrt(L), each real coefficient advances by
    exp(h*A_k)*(1+b*dW), with dW of variance h. The expected product and
    its square after n steps are 1 and (1+b^2*h)^n. Use the orthonormal real
    coefficients of modes 0–3, then the joint 70-comparison correction.
    """
    start = initial_hat()
    wave = np.repeat(np.arange(4), (1, 2, 2, 2))
    names = ("DC", "cos1", "sin1", "cos2", "sin2", "cos3", "sin3")
    mean = np.exp(C - NU * wave**2) * real_modes(start)
    z, rse, off_support = [], [], []
    for level in LEVELS:
        model = diagonal(2.0**-level)

        def one(key, model=model, steps=2**level):
            def advance(carry, i):
                state, support_error = carry
                raw = model.sample_increment(jax.random.fold_in(key, i))
                support_error = jnp.maximum(
                    support_error, jnp.max(jnp.abs(raw[..., 1:]))
                )
                return (model.step_with_increment(state, raw), support_error), None

            initial = (jnp.asarray(start), jnp.asarray(0.0))
            state, support_error = jax.lax.scan(advance, initial, jnp.arange(steps))[0]
            return jnp.concatenate((state[0, :4], jnp.asarray([support_error])))

        root = jax.random.fold_in(jax.random.key(782201), level)
        raw = sample_batches(jax.jit(jax.vmap(one)), root)
        off_support.append(np.max(np.abs(raw[:, 4])))
        modes = real_modes(raw[:, None, :4])
        power = mean**2 * (1 + B**2 * model.dt) ** (2**level)
        for label, sample, target in (
            ("mean", modes, mean),
            ("second", modes**2, power),
        ):
            observed, stat, precision = family(sample, target)
            z.extend(stat)
            rse.extend(precision)
            for name, result, exact, zv, se in zip(
                names, observed, target, stat, precision, strict=True
            ):
                print(
                    f"j={level} {name} {label}: {result:.9g}/{exact:.9g}, "
                    f"z={zv:.7g}, RSE={se:.7g}"
                )
    print(f"max off-support raw Wiener coefficient={max(off_support):.9g}")
    check_family(z, rse, 70)
    assert np.all(np.asarray(off_support) == 0)


@requires_x64
@pytest.mark.slow
def test_em_diagonal_paired_strong_order():
    """Pair all widths with one scalar Brownian path and the exact Itô field.

    Summing the raw fine DC kicks and multiplying by sqrt(L)/N recovers W_T.
    The same increments go through the public coarsener and supplied-step API.
    Compare physical L2 errors (dx * sum of squared grid errors) and resample
    whole paths to get the equal-tailed 99% interval of the fitted slope.
    """
    start = initial_hat()
    models = tuple(diagonal(2.0**-level) for level in LEVELS)
    fine = models[-1]
    substeps = 2 ** (LEVELS[-1] - LEVELS[0])
    counts = tuple(2 ** (LEVELS[-1] - level) for level in LEVELS)

    def one(key):
        def block(carry, block_index):
            states, brownian = carry
            indices = substeps * block_index + jnp.arange(substeps)
            keys = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(key, indices)
            raw = jax.vmap(fine.sample_increment)(keys)
            updated = []
            for state, model, count in zip(states, models, counts, strict=True):
                if count != 1:
                    grouped = raw.reshape(-1, count, 1, N // 2 + 1)
                    kicks = jax.vmap(fine.coarsen_increments)(grouped)
                else:
                    kicks = raw

                def advance(u, kick, model=model):
                    return model.step_with_increment(u, kick), None

                updated.append(jax.lax.scan(advance, state, kicks)[0])
            return (tuple(updated), brownian + raw[:, 0, 0].real.sum()), None

        initial = (tuple(jnp.asarray(start) for _ in models), jnp.asarray(0.0))
        (states, brownian), _ = jax.lax.scan(block, initial, jnp.arange(2 ** LEVELS[0]))
        return jnp.stack(states)[..., 0, :], brownian * np.sqrt(LENGTH) / N

    @jax.jit
    def batch(keys):
        fields, brownian = jax.vmap(one)(keys)
        step = jnp.exp(C - NU * jnp.arange(N // 2 + 1) ** 2)
        target = step * start[0] * jnp.exp(B * brownian[:, None] - B**2 / 2)
        error = jnp.fft.irfft(fields - target[:, None, :], n=N)
        return (LENGTH / N) * jnp.sum(error**2, axis=-1)

    squared = sample_batches(batch, jax.random.key(782202))
    rms = np.sqrt(squared.mean(axis=0))
    relative_se = squared.std(axis=0, ddof=1) / (2 * np.sqrt(PATHS) * rms**2)
    log_h = -np.log(2) * np.asarray(LEVELS)
    weights = (log_h - log_h.mean()) / np.sum((log_h - log_h.mean()) ** 2)
    slope = float(np.log(rms) @ weights)
    fits = bootstrap(
        squared, 782203, 4000, lambda v: (0.5 * np.log(v.mean(axis=1))) @ weights
    )
    low, high = np.quantile(fits, (0.005, 0.995))
    print(
        f"RMS={rms.tolist()}, RSE={relative_se.tolist()}, slope={slope:.9g}, "
        f"99% CI=[{low:.9g}, {high:.9g}]"
    )
    if not np.isfinite([*rms, *relative_se, slope, low, high]).all():
        pytest.fail("FAIL: nonfinite order result")
    if not 0.40 <= slope <= 0.60:
        pytest.fail("FAIL: the fitted slope is outside [0.40, 0.60]")
    if not (0.40 <= low <= high <= 0.60) or relative_se.max() > 0.04:
        pytest.fail("INCONCLUSIVE: slope interval or relative SE")


@requires_x64
def test_em_diagonal_supplied_and_zero_intensity():
    """Raw DC=N*dW/sqrt(L), and sigma=0 discards a nonzero supplied draw."""
    h, start = 1 / 8, initial_hat()
    beta = np.random.default_rng(782204).normal(0, np.sqrt(h), size=8)
    raw = np.broadcast_to(np.zeros_like(start), (len(beta), *start.shape)).copy()
    raw[..., 0] = (N * beta / np.sqrt(LENGTH))[:, None]
    drift = np.exp(h * (C - NU * np.arange(N // 2 + 1) ** 2)) * start
    discrepancies = []
    for sigma, factors in ((B * np.sqrt(LENGTH), 1 + B * beta), (0, np.ones(8))):
        model = diagonal(h, sigma)
        advance = jax.jit(
            jax.vmap(lambda inc, model=model: model.step_with_increment(start, inc))
        )
        discrepancies.append(
            normwise_error(advance(raw), factors[:, None, None] * drift)
        )
    print(
        f"seed=782204 8 draws; supplied={discrepancies[0]:.9g}, "
        f"sigma=0={discrepancies[1]:.9g}; "
        f"sign-flip probability at h=1/8: {norm.sf(1 / (B * np.sqrt(h))):.9g}"
    )
    assert max(discrepancies) <= BOUND


@requires_x64
@pytest.mark.parametrize("d", [1, 2])
def test_em_allen_cahn_parity(d):
    """Generic and Allen–Cahn ETDRK1 share a kick with no drift projection."""
    n, h, rate = 16, 1 / 16, 1.8
    config = dict(
        scheme="etdrk",
        order=1,
        diffusivity=NU,
        noise_type="multiplicative",
        sigma=0.2,
        noise_alpha=4,
        mean_noise=True,
        dealiasing_fraction=0.5,
    )
    stock = StochasticAllenCahn(
        d, LENGTH, n, h, lambda_=rate, use_taming=False, use_milstein=False, **config
    )
    generic = em(d, n, h, reaction=cubic, first_order_coefficient=rate, **config)
    x = LENGTH * np.arange(n) / n
    initial = 0.3 + 0.4 * np.cos(x) + 0.1 * np.cos(5 * x)
    if d == 2:
        initial = initial[:, None] + (0.15 * np.sin(x) - 0.08 * np.sin(5 * x))[None, :]
    axes = tuple(range(-d, 0))
    state = np.fft.rfftn(initial[None], axes=axes)
    root = jax.random.fold_in(jax.random.key(802101), d)
    keys = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(root, jnp.arange(8))
    supplied = jax.jit(jax.vmap(stock.sample_increment))(keys)

    def apply(model):
        return np.asarray(
            jax.jit(jax.vmap(lambda inc: model.step_with_increment(state, inc)))(
                supplied
            )
        )

    wave = [np.fft.fftfreq(n, 1 / n)] * (d - 1) + [np.fft.rfftfreq(n, 1 / n)]
    mask = np.logical_and.reduce(
        [abs(k) <= 3 for k in np.meshgrid(*wave, indexing="ij")]
    )
    exp_arg = h * (rate - NU * squared_wavenumbers(d, n))
    phi = np.divide(
        np.expm1(exp_arg), exp_arg, out=np.ones_like(exp_arg), where=exp_arg != 0
    )
    pre = np.fft.irfftn(mask * state, s=(n,) * d, axes=axes)
    drift = np.exp(exp_arg) * state + h * phi * mask * np.fft.rfftn(
        -rate * pre**3, axes=axes
    )
    dw = np.fft.irfftn(np.asarray(supplied), s=(n,) * d, axes=axes)
    expected = drift + np.exp(exp_arg) * np.fft.rfftn(0.2 * initial * dw, axes=axes)
    actual = apply(generic)
    previous = apply(stock)

    def error(ref):
        return max(normwise_error(a, b) for a, b in zip(actual, ref, strict=True))

    discrepancies = error(previous), error(expected)
    print(
        f"d={d} key=802101 eight supplied draws; "
        f"generic/Allen–Cahn={discrepancies[0]:.9g}, "
        f"generic/NumPy={discrepancies[1]:.9g}"
    )
    assert max(discrepancies) <= BOUND


def spatial():
    return em(
        1,
        N,
        1 / 8,
        sigma=0.4,
        noise_spectrum=Modes([(1,)], (1,), reflect=False),
        mean_noise=False,
    )


@requires_x64
@pytest.mark.slow
def test_em_spatial_kick_covariance():
    """The unit-power real sine/cosine pair each has norm factor sqrt(2/L).

    The constant state leaves the supplied pair unchanged in the collocation
    kick, then exp(h*A_1) propagates both. Thus the product at x,y has
    expectation sigma^2*h*(2/L)*exp(2*h*A_1)*cos(x-y). At 3*pi/4 the
    signed cross-product CV is sqrt(3). The known mean kick is zero.
    """
    model, h = spatial(), 1 / 8
    start = jnp.fft.rfft(jnp.ones((1, N)))
    deterministic = jnp.exp(h * C)
    support = np.arange(N // 2 + 1) != 1

    def observe(key):
        raw = model.sample_increment(key)
        updated = model.step_with_increment(start, raw)
        kick = jnp.fft.irfft(updated, n=N)[0] - deterministic
        a, b = kick[0], kick[3 * N // 8]
        off_support = jnp.max(jnp.abs(jnp.where(support, raw, 0)))
        return jnp.stack((a * a, b * b, a * b, off_support))

    drawn = sample_batches(jax.jit(jax.vmap(observe)), jax.random.key(782205))
    var = 0.4**2 * h * (2 / LENGTH) * np.exp(2 * h * (C - NU))
    target = np.asarray((var, var, var * np.cos(3 * np.pi / 4)))
    observed, z, relative_se = family(drawn[:, :3], target)
    q = PATHS * observed[:2] / var
    min_p = float((2 * np.minimum(chi2.cdf(q, PATHS), chi2.sf(q, PATHS))).min())
    print(
        f"key=782205 n={PATHS}; moments={observed.tolist()}, "
        f"targets={target.tolist()}, z={z.tolist()}, RSE={relative_se.tolist()}; "
        f"max off-support={drawn[:, 3].max():.9g}"
    )
    check_family(z, relative_se, 3, min_p)
    assert np.all(drawn[:, 3] == 0)


@requires_x64
def test_em_spatial_fields_and_projection():
    """Recover the diffusion fields through supplied steps before propagation.

    The commutator is zero for sigma*g_j*u since the pointwise products
    commute. Projecting each multiplication onto modes |k|<=1 generally
    destroys commutativity: B_s cos(x)=0, B_c cos(x)=sigma*sqrt(2/L)/2
    in the projected basis, so [B_c,B_s] cos(x)=−sigma² sin(x)/L.
    """
    model, sigma = spatial(), 0.4
    h = model.dt
    x = LENGTH * np.arange(N) / N
    bases = np.sqrt(2 / LENGTH) * np.asarray((np.cos(x), np.sin(x)))
    symbols = C - NU * np.arange(N // 2 + 1) ** 2
    inverse_propagator = np.exp(-h * symbols)
    supplied = np.fft.rfft(bases[:, None, :])
    mask = np.arange(N // 2 + 1) <= 1

    def project(field):
        return jnp.fft.irfft(mask * jnp.fft.rfft(field), n=N)

    def fields(u, inc):
        state = jnp.fft.rfft(u[None])
        y = model.step_with_increment(state, inc)
        drift = model.step_with_increment(state, jnp.zeros_like(inc))
        return jnp.fft.irfft(inverse_propagator * (y - drift), n=N)[0]

    @jax.jit
    def measure(u, v):
        def bc(x):
            return fields(x, supplied[0])

        def bs(x):
            return fields(x, supplied[1])

        terms = (bc(u), bs(u))
        derivatives = tuple(jax.jvp(field, (u,), (v,))[1] for field in (bc, bs))
        cross = (jax.jvp(bc, (u,), (terms[1],))[1], jax.jvp(bs, (u,), (terms[0],))[1])
        correction = (
            sum(
                jax.jvp(field, (u,), (term,))[1]
                for field, term in zip((bc, bs), terms, strict=True)
            )
            / 2
        )
        projected = project(bc(project(bs(project(u))))) - project(
            bs(project(bc(project(u))))
        )
        return (
            jnp.stack(terms),
            jnp.stack(derivatives),
            jnp.stack(cross),
            correction,
            projected,
        )

    fields_case = (1 + 0.2 * np.cos(2 * x), np.cos(x))
    gates = []
    for index, (u, v) in enumerate(
        zip(fields_case, reversed(fields_case), strict=True)
    ):
        value, derivative, cross, correction, projected = map(np.asarray, measure(u, v))
        reference_cross = sigma**2 * bases[0] * bases[1] * u
        crosses = normwise_error(cross, np.stack((reference_cross, reference_cross)))
        commutes = float(np.max(np.abs(cross[0] - cross[1])) / np.max(np.abs(cross)))
        metrics = (
            normwise_error(value, sigma * bases * u),
            normwise_error(derivative, sigma * bases * v),
            crosses,
            commutes,
            normwise_error(correction, sigma**2 * u / LENGTH),
        )
        gates.extend(metrics)
        print(
            f"field fixture {index + 1}: "
            f"value, jvp, composition, commute, correction={metrics}"
        )
        if index == 1:
            projected_error = normwise_error(
                projected, -(sigma**2 / LENGTH) * np.sin(x)
            )
            gates.append(projected_error)
            print(
                f"projected counterexample: norm={np.max(abs(projected)):.9g}, "
                f"error={projected_error:.9g}"
            )
    assert max(gates) <= BOUND


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"scheme": "lie"}, "requires additive noise"),
        ({"scheme": "ewp"}, "requires additive noise"),
        ({"scheme": "ewp_ou"}, "requires additive noise"),
        ({"scheme": "etdrk_taylor"}, "requires additive noise"),
        pytest.param(
            {"noise_symmetry": "even"},
            "noise_symmetry=None",
            id="kwargs5-noise_symmetry=None",
        ),
        pytest.param(
            {"boundary": "dirichlet"},
            "periodic boundary",
            id="kwargs6-periodic boundary",
        ),
        pytest.param({"use_taming": True}, "use_taming", id="kwargs7-use_taming"),
    ],
)
def test_em_rejects_unsupported_options(kwargs, message):
    with pytest.raises((ValueError, TypeError), match=message):
        em(1, N, 1 / 8, **kwargs)


@pytest.mark.skipif(jax.config.x64_enabled, reason="Float32 CI smoke.")
def test_float32_em_replay_and_coarsening():
    """Physical product and unweighted sum on the raw Wiener contract."""
    model = spatial()
    x = (LENGTH / N) * jnp.arange(N, dtype=jnp.float32)
    u = (1.0 + 0.2 * jnp.cos(2 * x))[None]
    state = jnp.fft.rfft(u)
    keys = jax.random.split(jax.random.key(802201), 4)
    draws = jax.jit(jax.vmap(model.sample_increment))(keys)
    replayed = jax.jit(lambda u, inc: model.step_with_increment(u, inc))(
        state, draws[0]
    )
    keyed = jax.jit(lambda u, key: model.step_fourier(u, key=key))(state, keys[0])
    dw = np.fft.irfft(np.asarray(draws[0]), n=N)
    propagator = np.exp(model.dt * (C - NU * np.arange(N // 2 + 1) ** 2))
    oracle = propagator * np.fft.rfft(np.asarray(u) * (1 + 0.4 * dw))
    coarse = jax.jit(lambda raw: model.coarsen_increments(raw))(draws)
    assert replayed.dtype == jnp.complex64
    assert normwise_error(replayed, keyed) <= 2e-6
    assert normwise_error(replayed, oracle) <= 2e-6
    assert normwise_error(coarse, np.asarray(draws).sum(axis=0)) <= 2e-6
