"""Frozen #178 smooth-noise gates. The three-way comparison is diagnostic."""

from itertools import combinations_with_replacement

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm
from scipy.stats import t
from test_reaction_diffusion_lie import bootstrap

from exponax_spde import (
    StochasticBurgers,
    StochasticKuramotoSivashinsky,
    StochasticReactionDiffusion,
)
from exponax_spde.noise import Modes

L, END, NU, GAMMA = 2 * np.pi, 0.5, 0.05, 0.5
LEVELS = np.arange(3, 8)
FINE, BATCH = 1024, 256
DELTA = END / FINE
WAVE = 2
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not jax.config.x64_enabled, reason="Registered float64 results"),
]


def fixture(n):
    x = L * np.arange(n) / n
    phase = WAVE * x
    height = 0.15 * np.cos(phase) + 0.07 * np.sin(phase)
    basis = np.sqrt(2 / L) * np.stack((np.cos(phase), np.sin(phase)))
    return height, basis


def symbol(n):
    return -NU * np.fft.fftfreq(n, 1 / n) ** 2


def heat_map(n, h):
    """NumPy-only spectral heat matrix, including the even-grid Nyquist."""
    return np.fft.ifft(
        np.exp(h * symbol(n))[:, None] * np.fft.fft(np.eye(n), axis=0), axis=0
    ).real


def she(n, h):
    return StochasticReactionDiffusion(
        1,
        L,
        n,
        h,
        scheme="etdrk",
        order=1,
        diffusivity=NU,
        noise_type="multiplicative",
        sigma=GAMMA,
        first_order_coefficient=0,
        reaction=jnp.zeros_like,
        dealiasing_fraction=None,
        noise_spectrum=Modes([(WAVE,)], weights=(1,), reflect=False),
        mean_noise=False,
    )


def batches(draw, key, paths):
    for start in range(0, paths, BATCH):
        keys = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(
            key, jnp.arange(start, start + BATCH)
        )
        yield draw(keys)


def advance(model, initial, increments):
    """Advance a batch and track the running minimum and first invalid log."""
    n = model.num_points
    count, paths = increments.shape[:2]
    first = jnp.full((paths,), count + 1)

    def update(carry, pair):
        states, minimum, first = carry
        i, raw = pair
        states = jax.vmap(model.step_with_increment)(states, raw)
        lower = jnp.min(jnp.fft.irfft(states, n=n), axis=(-2, -1))
        first = jnp.where(lower <= 0, jnp.minimum(first, i + 1), first)
        return (states, jnp.minimum(minimum, lower), first), None

    states = jnp.broadcast_to(initial, (paths, *initial.shape))
    minimum = jnp.broadcast_to(jnp.min(jnp.fft.irfft(initial, n=n)), (paths,))
    return jax.lax.scan(
        update, (states, minimum, first), (jnp.arange(count), increments)
    )[0]


def fine_bank(keys, *, by_driver=False, bridge=False):
    """Generate a chunk of signed independent real-coefficient increments."""

    def one(key):
        keys = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(key, jnp.arange(FINE))
        if by_driver:
            normals = jax.vmap(
                lambda k: jax.vmap(
                    lambda d: jax.random.normal(jax.random.fold_in(k, d), ())
                )(jnp.arange(2))
            )(keys)
        else:
            normals = jax.vmap(lambda k: jax.random.normal(k, (2,)))(keys)
        return normals if bridge else normals * np.sqrt(DELTA)

    return jax.vmap(one)(keys)


def raw_blocks(bank, n, count, a=0.0, multiplier=1.0):
    """Embed a sine/cosine pair as raw rFFT, with weighted OU coarsening."""
    width = FINE // count
    weights = np.exp(a * DELTA * np.arange(width - 1, -1, -1))
    groups = bank.reshape(-1, count, width, 2)
    beta = jnp.einsum("ptwd,w->tpd", groups, weights)
    coeff = multiplier * n / np.sqrt(2 * L) * (beta[..., 0] - 1j * beta[..., 1])
    return (
        jnp.zeros((*coeff.shape, 1, n // 2 + 1), dtype=coeff.dtype)
        .at[..., 0, WAVE]
        .set(coeff)
    )


def moment_targets(n):
    height, basis = fixture(n)
    z = np.exp(height)
    q = basis.T @ basis
    steps, h = 8, END / 8
    heat = heat_map(n, h)
    mean, tensor = z, np.outer(z, z)
    for _ in range(steps):
        mean = heat @ mean
        tensor = heat @ (tensor + h * GAMMA**2 * q * tensor) @ heat.T
    a = np.fft.ifft(symbol(n)[:, None] * np.fft.fft(np.eye(n), axis=0), axis=0).real
    generator = np.kron(a, np.eye(n)) + np.kron(np.eye(n), a)
    generator += GAMMA**2 * np.diag(q.ravel())
    continuous = (expm(END * generator) @ np.outer(z, z).ravel()).reshape(n, n)
    return mean, tensor, continuous


def test_cole_hopf_chain_moment_family():
    """Mean E_h z and M -> E_h(M+h gamma² Q*M) E_h.T follow by independence.

    A real pair of basis functions of amplitude sqrt(2/L) has Q=(2/L)cos(2(x-y)).
    This fixes the dx and Fourier factors. Gate the time-discrete chain law,
    not the independent continuous fixed-grid second moment printed alongside.
    """
    paths = 16384
    limit = min(5.0, t.ppf(1 - 0.01 / 36, paths - 1))
    comparisons, precisions = [], []
    for n in (8, 16):
        model = she(n, END / 8)
        start = np.fft.rfft(np.exp(fixture(n)[0]))[None]
        indices = np.array([0, n // 8, n // 4])
        pairs = tuple(combinations_with_replacement(indices, 2))
        left, right = np.array(pairs).T
        means, second, continuous = moment_targets(n)

        def one(key, model=model, n=n, start=start):
            def step(value, step_index):
                key_i = jax.random.fold_in(key, step_index)
                return model.step_fourier(value, key=key_i), None

            final, _ = jax.lax.scan(step, jnp.asarray(start), jnp.arange(8))
            return jnp.fft.irfft(final, n=n)[0]

        root = jax.random.fold_in(jax.random.key(812101), n)
        draws = np.concatenate(
            [np.asarray(x) for x in batches(jax.jit(jax.vmap(one)), root, paths)]
        )
        values = np.column_stack((draws[:, indices], draws[:, left] * draws[:, right]))
        expected = np.concatenate((means[indices], second[left, right]))
        observed = values.mean(axis=0)
        se = values.std(axis=0, ddof=1) / np.sqrt(paths)
        z = (observed - expected) / se
        rse = se / np.abs(observed)
        comparisons.extend(z)
        precisions.extend(rse)
        print(
            f"N={n}: terminal minimum Z={draws.min():.9g}, "
            f"nonpositive paths={np.any(draws <= 0, axis=1).sum()}"
        )
        for i, label in enumerate(
            [f"mean[{x}]" for x in indices] + [f"M[{a},{b}]" for a, b in pairs]
        ):
            print(
                f"N={n} {label}: {observed[i]:.9g}/{expected[i]:.9g}, "
                f"SE={se[i]:.6g}, z={z[i]:.6g}, RSE={rse[i]:.6g}"
            )
        gap = np.abs(second[left, right] / continuous[left, right] - 1)
        print(
            f"DIAGNOSTIC N={n}: chain/continuous relative gaps={gap.tolist()}; "
            f"max={gap.max():.9g}"
        )
    print(
        f"family=18 max |z|={np.max(np.abs(comparisons)):.9g}, "
        f"limit={limit:.9g}, max RSE={max(precisions):.9g}"
    )
    assert np.isfinite([*comparisons, *precisions]).all(), (
        "FAIL: missing or nonfinite statistic"
    )
    assert np.max(np.abs(comparisons)) <= limit, "FAIL: moment tolerance exceeded"
    assert max(precisions) <= 0.04, "INCONCLUSIVE: moment RSE above 4%"


def test_cole_hopf_z_paired_strong_order():
    """Compare Z at fixed N with an independent, same-path NumPy fine chain."""
    paths, n = 8192, 8
    height, basis = fixture(n)
    initial = np.exp(height)
    raw_initial = np.fft.rfft(initial)[None]
    counts = 2**LEVELS
    models = tuple(she(n, END / int(count)) for count in counts)
    heat = heat_map(n, DELTA)

    @jax.jit
    def draw(keys):
        fine = fine_bank(keys)
        return fine, tuple(
            advance(model, raw_initial, raw_blocks(fine, n, int(count)))
            for model, count in zip(models, counts, strict=True)
        )

    chunks = []
    minimum, bad = np.full(6, np.inf), np.zeros(6, dtype=int)
    for fine, coarse in batches(draw, jax.random.key(812102), paths):
        target = np.broadcast_to(initial, (BATCH, n))
        lo = np.full(BATCH, initial.min())
        for beta in np.swapaxes(np.asarray(fine), 0, 1):
            target = (target * (1 + GAMMA * (beta @ basis))) @ heat.T
            lo = np.minimum(lo, target.min(axis=1))
        errs = []
        for k, (terminal, lows, _) in enumerate(coarse):
            field = np.fft.irfft(np.asarray(terminal), n=n)[:, 0, :]
            errs.append((L / n) * np.sum((field - target) ** 2, axis=-1))
            lows = np.asarray(lows)
            minimum[k] = min(minimum[k], lows.min())
            bad[k] += int(np.sum(lows <= 0))
        minimum[-1] = min(minimum[-1], lo.min())
        bad[-1] += int(np.sum(lo <= 0))
        chunks.append(np.stack(errs, axis=-1))
    squared = np.concatenate(chunks)
    rms = np.sqrt(squared.mean(axis=0))
    rse = squared.std(axis=0, ddof=1) / (2 * np.sqrt(paths) * rms**2)
    x = np.log(END / counts)
    weights = (x - x.mean()) / np.sum((x - x.mean()) ** 2)
    slope = float(np.log(rms) @ weights)
    boots = bootstrap(
        squared, 812105, 4000, lambda v: (0.5 * np.log(v.mean(axis=1))) @ weights
    )
    low, high = np.quantile(boots, [0.005, 0.995])
    print(
        f"RMS={rms.tolist()}, RSE={rse.tolist()}, slope={slope:.9g}, "
        f"99% CI=[{low:.9g}, {high:.9g}]"
    )
    print(
        f"DIAGNOSTIC coarse levels then reference: minimum Z={minimum.tolist()}, "
        f"nonpositive paths={bad.tolist()}"
    )
    assert np.isfinite([*rms, *rse, slope, low, high]).all(), (
        "FAIL: nonfinite slope statistic"
    )
    assert 0.40 <= slope <= 0.60, "FAIL: slope outside registered band"
    assert 0.40 <= low <= high <= 0.60 and rse.max() <= 0.04, (
        "INCONCLUSIVE: interval or RSE"
    )


def _three_way(n, j, bank, heat_bank):
    count = 2**j
    h = END / count
    height, _ = fixture(n)
    height_hat = np.fft.rfft(height)[None]
    k = np.arange(n // 2 + 1)
    derivative = 1j * k
    derivative[-1] = 0
    mask = k <= (2 / 3) * (n // 2) - 1
    velocity_hat = -2 * NU * derivative * height_hat
    initial = np.fft.rfft(np.exp(height))[None]
    height_model = StochasticKuramotoSivashinsky(
        1,
        L,
        n,
        h,
        second_order_scale=-NU,
        fourth_order_scale=0,
        gradient_norm_scale=-2 * NU,
        sigma=GAMMA,
        order=2,
        dealiasing_fraction=2 / 3,
        mean_noise=False,
    )
    velocity_model = StochasticBurgers(
        1,
        L,
        n,
        h,
        diffusivity=NU,
        convection_scale=1,
        conservative=True,
        sigma=2 * NU * GAMMA,
        order=2,
        dealiasing_fraction=2 / 3,
        mean_noise=False,
    )
    a = -NU * WAVE**2
    z_model = she(n, h)

    @jax.jit
    def run(bank, heat_bank):
        z, minimum, first = advance(z_model, initial, raw_blocks(bank, n, count))
        height_raw = raw_blocks(heat_bank, n, count, a, GAMMA)
        velocity_raw = -2 * NU * derivative * height_raw
        hp, _, _ = advance(height_model, mask * height_hat, height_raw)
        up, _, _ = advance(velocity_model, mask * velocity_hat, velocity_raw)
        return z, minimum, first, hp, up

    z, minimum, first, hp, up = map(np.asarray, run(bank, heat_bank))
    projection = (
        np.sqrt(L / n) * np.linalg.norm(np.fft.irfft((1 - mask) * height_hat)),
        np.sqrt(L / n) * np.linalg.norm(np.fft.irfft((1 - mask) * velocity_hat)),
    )
    nonpositive = np.count_nonzero(first <= count)
    print(
        f"N={n} j={j}: minimum Z={minimum.min():.9g}; nonpositive paths={nonpositive}; "
        f"initial projection L2={projection}"
    )
    assert np.isfinite(minimum).all(), "FAIL: nonfinite positivity diagnostic"
    if nonpositive:
        print(
            f"N={n} j={j}: full-ensemble log unavailable; first t={h * first.min():.9g}"
        )
        return
    log = np.log(np.fft.irfft(z, n=n))
    hp, up = np.fft.irfft(hp, n=n), np.fft.irfft(up, n=n)
    log -= log.mean(axis=-1, keepdims=True)
    hp -= hp.mean(axis=-1, keepdims=True)
    velocity = np.fft.irfft(-2 * NU * derivative * np.fft.rfft(log), n=n)

    def rms(delta):
        return np.sqrt((L / n) * np.mean(np.sum(delta**2, axis=-1)))

    results = rms(log - hp), rms(velocity - up)
    print(f"N={n} j={j}: centred H RMS={results[0]:.9g}; velocity RMS={results[1]:.9g}")
    assert np.isfinite(results).all(), "FAIL: nonfinite three-way diagnostic"


def test_cole_hopf_three_way_diagnostic():
    """Share signed increments and exact conditional heat convolutions."""
    idx = jnp.arange(BATCH)
    primary = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(
        jax.random.key(812103), idx
    )
    secondary = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(
        jax.random.key(812104), idx
    )
    bank = jax.jit(fine_bank, static_argnames=("by_driver", "bridge"))(
        primary, by_driver=True
    )
    normals = jax.jit(fine_bank, static_argnames=("by_driver", "bridge"))(
        secondary, by_driver=True, bridge=True
    )
    a = -NU * WAVE**2
    covariance = np.expm1(a * DELTA) / a
    variance = np.expm1(2 * a * DELTA) / (2 * a)
    heat_bank = (
        covariance / DELTA * bank + np.sqrt(variance - covariance**2 / DELTA) * normals
    )
    for j in (5, 6, 7, 8):
        _three_way(32, j, bank, heat_bank)
    for n in (16, 32, 64):
        _three_way(n, 9, bank, heat_bank)
