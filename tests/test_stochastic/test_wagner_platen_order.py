"""Frozen temporal refinements for the additive periodic sine reaction."""

from functools import lru_cache
from math import hypot
from statistics import NormalDist

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_independent_order import independent_level_order
from test_reaction_diffusion import LENGTH

from exponax_spde import StochasticReactionDiffusion

LEVELS = (3, 4, 5, 6, 7)
HS = 2.0 ** -np.asarray(LEVELS)
BATCH = 64
CASES = (
    ("A64", 64, 0.05, 4, ("ewp", "ewp_ou", "etdrk1", "etdrk2")),
    ("A128", 128, 0.05, 4, ("ewp", "ewp_ou", "etdrk1", "etdrk2")),
    ("B64", 64, 2, 1.5, ("ewp", "ewp_ou", "etdrk1")),
    ("B128", 128, 2, 1.5, ("ewp_ou",)),
)
PATHS = (1024, 1088, 3008, 1024)
BANDS = {"ewp": (1.3, 1.7), "ewp_ou": (1.3, 1.7), "etdrk1": (0.85, 1.15)}

# Primary estimates and bootstrap SEs from test_additive_wagner_platen_order
# at 84c6c84 (production key 4421, bootstrap key 4422, 4,000 resamples).
PAIRED_ESTIMATES = {
    (0, "ewp"): (1.4933673739750195, 0.008928735390898902),
    (0, "ewp_ou"): (1.4900019124050701, 0.009175388002019842),
    (0, "etdrk1"): (0.9947326501826975, 0.006480606343764874),
    (1, "ewp"): (1.4870992355530694, 0.009542583618149738),
    (1, "ewp_ou"): (1.4850784865967497, 0.009790438723986493),
    (1, "etdrk1"): (0.9960571620988743, 0.006323127321740947),
    (2, "ewp_ou"): (1.5207531055610493, 0.004874757965426167),
    (2, "etdrk1"): (0.992485115903808, 0.0038647413735912574),
}


def band(case, method):
    if case == "B128" or (case == "B64" and method == "ewp"):
        return None
    return BANDS.get(method)


def model_for(case, method, level, sigma=2):
    _, n, nu, alpha, _ = case
    scheme = "etdrk" if method.startswith("etdrk") else method
    if method.startswith("taylor"):
        scheme = "etdrk_taylor"
    return StochasticReactionDiffusion(
        1,
        LENGTH,
        n,
        2.0**-level,
        reaction=jnp.sin,
        first_order_coefficient=-1,
        diffusivity=nu,
        noise_alpha=alpha,
        sigma=sigma,
        scheme=scheme,
        order=int(method[-1]) if method.startswith(("etdrk", "taylor")) else 1,
    )


@lru_cache(maxsize=12)
def build_coupled(
    case,
    levels,
    sigma=2,
    *,
    measure_refinement=True,
    factory=model_for,
    reference="ewp_ou",
    mixed_initial=False,
):
    """Stream blocks of 16 fine increments and retain only terminal errors."""
    _, n, _, _, methods = case
    fine = factory(case, reference, 11, sigma)
    medium = factory(case, reference, 10, sigma)
    block = factory(case, reference, 7, sigma)
    advance_fine = jax.vmap(fine.step_with_increment)
    advance_medium = jax.vmap(medium.step_with_increment)
    coarsen_pair = jax.vmap(fine.coarsen_increments, in_axes=1)
    coarsen_block = jax.vmap(medium.coarsen_increments, in_axes=1)
    append_block = jax.vmap(block.coarsen_increments, in_axes=1)
    candidates = tuple(
        tuple(
            jax.vmap(factory(case, method, level, sigma).step_with_increment)
            for method in methods
        )
        for level in levels
    )
    x = jnp.arange(n) * (LENGTH / n)
    initial = ex.fft(jnp.cos(x)[None])
    if mixed_initial:
        initial = ex.fft((0.5 * jnp.sin(x) + 0.125 * jnp.cos(2 * x))[None])
        initial = initial.at[0, 0].set(0)
    zero = jax.tree_util.tree_map(
        lambda v: jnp.zeros((BATCH, *v.shape), v.dtype),
        fine.sample_increment(jax.random.key(0)),
    )

    def stack(a, b):
        return jax.tree_util.tree_map(lambda x, y: jnp.stack((x, y)), a, b)

    @jax.jit
    def run(keys):
        start = jnp.broadcast_to(initial, (BATCH, *initial.shape))
        starts = tuple(tuple(start for _ in methods) for _ in levels)

        def one_block(carry, index):
            fine_state, medium_state, states, pending = carry

            def two_increments(references, subindex):
                f_state, m_state = references
                index_fine = 16 * index + 2 * subindex

                def draw(k):
                    return fine.sample_increment(jax.random.fold_in(k, index_fine))

                def next_draw(k):
                    return fine.sample_increment(jax.random.fold_in(k, index_fine + 1))

                first, second = jax.vmap(draw)(keys), jax.vmap(next_draw)(keys)
                f_new = advance_fine(advance_fine(f_state, first), second)
                pair = coarsen_pair(stack(first, second))
                m_new = advance_medium(m_state, pair) if measure_refinement else m_state
                return (f_new, m_new), pair

            (f_next, m_next), pairs = jax.lax.scan(
                two_increments, (fine_state, medium_state), jnp.arange(8)
            )
            block_draw = coarsen_block(pairs)
            next_states, next_pending = [], []
            for level, old, partial, steppers in zip(
                levels, states, pending, candidates, strict=True
            ):
                full = append_block(stack(partial, block_draw))
                stride = 2 ** (7 - level)

                def advance(operand, steppers=steppers):
                    fields, draw = operand
                    updated = []
                    for method, step, field in zip(
                        methods, steppers, fields, strict=True
                    ):
                        if method == "ewp":
                            # Construct the public pair type alongside the model.
                            supplied = pair_type(draw.delta_w, draw.time_integral)
                        elif method == "ewp_ou" or method.startswith("taylor"):
                            supplied = draw
                        else:
                            supplied = draw.convolution
                        updated.append(step(field, supplied))
                    return tuple(updated), zero

                updated, remainder = jax.lax.cond(
                    (index + 1) % stride == 0,
                    advance,
                    lambda operand: operand,
                    (old, full),
                )
                next_states.append(updated)
                next_pending.append(remainder)
            return (f_next, m_next, tuple(next_states), tuple(next_pending)), None

        (reference, mid, estimates, _), _ = jax.lax.scan(
            one_block, (start, start, starts, (zero,) * len(levels)), jnp.arange(128)
        )
        estimates = jnp.stack(tuple(jnp.stack(row) for row in estimates))
        # Parseval in raw rFFT units: dx/N times the Hermitian-weighted sum.
        weights = jnp.full(n // 2 + 1, 2).at[0].set(1).at[-1].set(1)
        scale = weights * (LENGTH / n**2)
        modal = jnp.abs(estimates[..., 0, :] - reference[..., 0, :]) ** 2 * scale
        ref_sq = jnp.sum(
            jnp.abs(mid[..., 0, :] - reference[..., 0, :]) ** 2 * scale, axis=-1
        )
        return jnp.sum(modal, axis=-1), jnp.sum(modal, axis=-2), ref_sq

    pair_type = (
        type(factory(case, "ewp", 7, sigma).sample_increment(jax.random.key(0)))
        if "ewp" in methods
        else None
    )
    return run


def collect(case, levels, key, paths, sigma=2, **options):
    simulate = build_coupled(case, levels, sigma, **options)
    squares, refinement = [], []
    modal = 0.0
    for keys in jax.random.split(key, paths).reshape(-1, BATCH):
        sq, spec, ref = jax.device_get(simulate(keys))
        squares.append(sq)
        modal = modal + spec
        refinement.append(ref)
    return np.concatenate(squares, axis=-1), modal / paths, np.concatenate(refinement)


def bootstrap_slopes(squared, *, seed=4422):
    size = squared.shape[-1]
    rng = np.random.default_rng(seed)
    logh = np.log(HS)
    weights = (logh - logh.mean()) / ((logh - logh.mean()) ** 2).sum()
    primary, local = [], []
    for _ in range(40):
        paths = rng.integers(size, size=(100, size))
        logs = np.log(squared[:, paths].mean(axis=-1)) / 2
        primary.extend(weights @ logs)
        local.extend((np.diff(logs, axis=0) / np.diff(logh)[:, None]).T)
    return np.asarray(primary), np.asarray(local)


def statistics(squared):
    rms = np.sqrt(squared.mean(axis=1))
    rse = squared.std(axis=1, ddof=1) / (2 * np.sqrt(squared.shape[1]) * rms**2)
    return rms, rse


def display(values):
    return ",".join(f"{value:.8g}" for value in np.ravel(values))


def failure_details(case, key, modal):
    for method, modes in zip(case[-1], modal.transpose(1, 0, 2), strict=True):
        for level, row in zip(LEVELS, modes, strict=True):
            print(f"{method} j={level} weighted squared error by mode [{display(row)}]")
    squared, _, _ = collect(case, LEVELS, key, BATCH, sigma=0)
    for method, values in zip(case[-1], squared.transpose(1, 0, 2), strict=True):
        print(f"{method} sigma=0 RMS [{display(np.sqrt(values.mean(axis=-1)))}]")


@pytest.mark.slow
@pytest.mark.parametrize("index", range(len(CASES)), ids=[case[0] for case in CASES])
def test_additive_wagner_platen_order(index):
    """Compare same-path terminal L² error via exact joint coarsening."""
    case = CASES[index]
    name, _, _, _, methods = case
    count = PATHS[index]
    shared_key = jax.random.fold_in(jax.random.key(4421), index)
    squared, modal, ref = collect(case, LEVELS, shared_key, count)
    print(
        f"{name} M={count}; h=2^-3,…,2^-7; 2^-10 vs 2^-11 RMS {np.sqrt(ref.mean()):.8g}"
    )
    failed = []
    for i, method in enumerate(methods):
        errors = squared[:, i]
        rms, rse = statistics(errors)
        fitted = np.polyfit(np.log(HS), np.log(rms), 1)[0]
        slopes, local = bootstrap_slopes(errors)
        ci = np.quantile(slopes, [0.005, 0.995])
        adjacent = np.diff(np.log(rms)) / np.diff(np.log(HS))
        local_ci = np.quantile(local, [0.005, 0.995], axis=0).T
        interval = band(name, method)
        if interval is None:
            verdict = "DIAGNOSTIC"
        elif not interval[0] <= fitted <= interval[1]:
            verdict = "FAIL"
        elif not (
            interval[0] <= ci[0] and ci[1] <= interval[1] and np.max(rse) <= 0.04
        ):
            verdict = "INCONCLUSIVE"
        else:
            verdict = "PASS"
        print(
            f"{name} {method} {verdict} paired p={fitted:.17g} 99% CI [{display(ci)}]; "
            f"paired SE {slopes.std(ddof=1):.17g}; "
            f"RSEs [{display(rse)}]; RMS [{display(rms)}]; "
            f"local [{display(adjacent)}] 99% intervals [{display(local_ci)}]"
        )
        if verdict in ("FAIL", "INCONCLUSIVE"):
            failed.append(f"{method} {verdict}")
    if failed:
        failure_details(case, shared_key, modal)
        pytest.fail("; ".join(failed))


@pytest.mark.slow
@pytest.mark.parametrize(
    ("index", "method"),
    PAIRED_ESTIMATES,
    ids=[f"{CASES[index][0]}-{method}" for index, method in PAIRED_ESTIMATES],
)
def test_independent_wagner_platen_order(index, method):
    """Cross-check a frozen paired slope on fresh Brownian paths at each level."""
    name, n, nu, alpha, _ = CASES[index]
    case = (name, n, nu, alpha, (method,))
    key = jax.random.fold_in(jax.random.key(4431), index)
    samples = []

    def sample(level_key, level):
        squared, _, _ = collect(
            case, (level,), level_key, PATHS[index], measure_refinement=False
        )
        samples.append(squared[0, 0])
        return samples[-1]

    result, max_rse = independent_level_order(
        HS, LEVELS, key, sample, 1.0 if method == "etdrk1" else 1.5, band(name, method)
    )
    rms, rse = statistics(np.stack(samples))
    local = np.diff(np.log(rms)) / np.diff(np.log(HS))
    paired, paired_se = PAIRED_ESTIMATES[index, method]
    half = NormalDist().inv_cdf(0.995) * result.fitted_se
    z = abs(result.fitted - paired) / hypot(result.fitted_se, paired_se)
    print(
        f"{name} {method} {result.status} independent p={result.fitted:.9g} "
        f"99% CI [{result.fitted - half:.9g},{result.fitted + half:.9g}]; "
        f"z={z:.9g}; maxRSE={max_rse:.9g}; RSEs [{display(rse)}]; "
        f"RMS [{display(rms)}]; local [{display(local)}]"
    )
    assert result.status == "PASS", result.message
    assert max_rse <= 0.04
    assert z <= 3
