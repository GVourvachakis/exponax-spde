"""Preregistered Brusselator checks and separate diagnostic ladders."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.special import ndtri

import exponax_spde as spde
from exponax_spde.noise import Modes

N = 16
LENGTH = 2 * math.pi
A, B = 1.0, 11 / 8
NU = (1 / 8, 2.0)
MODES = ((0, 0), (1, 0), (1, 1))
BATCH = 128
BOUND = 1e-13
Z_LIMIT = min(5, ndtri(1 - 0.01 / (2 * 64)))
Q = np.diag((1.0, 0.0))
X64 = pytest.mark.skipif(not jax.config.x64_enabled, reason="Float64 gate.")

FORCED = np.zeros((N, N // 2 + 1), dtype=bool)
for _i, _j in (*MODES, (N - 1, 0)):
    FORCED[_i, _j] = True
_integer_k = np.minimum(np.arange(N), N - np.arange(N))
RETAINED = (_integer_k[:, None] <= 3) & (np.arange(N // 2 + 1) <= 3)


def preset(h, *, d=2, n=N, **options):
    return spde.StochasticBrusselator(
        d,
        LENGTH,
        n,
        h,
        **(dict(a=A, b=B, diffusivity_1=NU[0], diffusivity_2=NU[1]) | options),
    )


def jacobian(b):
    return np.array([[b - 1, A**2], [-b, -(A**2)]])


def linear_stepper(h, b, *, noisy):
    matrix = jnp.asarray(jacobian(b))

    def linear_reaction(state):
        return jnp.einsum("ij,j...->i...", matrix, state)

    noise = (
        dict(noise_factor=((1,), (0,)), noise_spectrum=Modes(MODES, reflect=False))
        if noisy
        else dict(sigma=(0, 0))
    )
    return spde.StochasticReactionDiffusionSystem(
        2,
        LENGTH,
        N,
        h,
        diffusivity=NU,
        order=1,
        dealiasing_fraction=0.5,
        mean_noise=(True, True),
        reaction=linear_reaction,
        **noise,
    )


def test_brusselator_bitwise_system_parity_float32_and_float64():
    """Both public constructors use the same diagonal update and raw FFT kick."""
    h = 1 / 8

    def reaction(state):
        u, v = state
        cubic = u**2 * v
        return jnp.stack((A - (B + 1) * u + cubic, B * u - cubic))

    x = 2 * jnp.pi * jnp.arange(N) / N
    initial = jnp.stack(
        (0.9 + 0.1 * jnp.cos(x[:, None] + x), 1.6 + 0.1 * jnp.sin(x[:, None] + x))
    )
    key = jax.random.key(72001)
    for noise in (
        dict(sigma=(0, 0)),
        dict(
            noise_factor=((1 / 16,), (0,)),
            noise_spectrum=Modes(MODES, reflect=False),
        ),
    ):
        step = preset(h, **noise)
        ref = spde.StochasticReactionDiffusionSystem(
            2,
            LENGTH,
            N,
            h,
            diffusivity=NU,
            reaction=reaction,
            **noise,
        )
        actual = jax.jit(lambda u, model=step: model(u, key=key))(initial)
        expected = jax.jit(lambda u, model=ref: model(u, key=key))(initial)
        assert np.isfinite(np.asarray(actual)).all()
        np.testing.assert_array_equal(actual, expected)
    print(
        "Noise-free and keyed rank-one forcing are bitwise equal to the general system."
    )


def test_brusselator_parameter_validation():
    for name in ("a", "b", "diffusivity_1", "diffusivity_2"):
        for value in (float("nan"), float("inf"), -0.5):
            with pytest.raises(
                ValueError, match=f"{name} must be" if len(name) == 1 else "diffusivity"
            ):
                preset(1 / 8, **{name: value})
    for name in ("a", "b"):
        with pytest.raises(ValueError, match=f"{name} must be"):
            preset(1 / 8, **{name: 0})
    preset(1 / 8, diffusivity_1=0, diffusivity_2=0, sigma=(0, 0))
    with pytest.raises(ValueError, match="excludes sigma"):
        preset(
            1 / 8,
            sigma=(0.1, 0.1),
            noise_factor=((1,), (0,)),
            noise_spectrum=Modes(MODES),
        )
    print("Invalid parameters and mixed forcing rejected. Zero diffusion accepted.")


@X64
def test_brusselator_homogeneous_order():
    """The constant mode reduces to the autonomous reaction ODE."""
    start = np.array([0.9, 1.6])

    def ode(_, state):
        x, y = state
        return (A - (B + 1) * x + x**2 * y, B * x - x**2 * y)

    def reference(max_step):
        sol = solve_ivp(
            ode,
            (0, 1),
            start,
            method="DOP853",
            rtol=2e-14,
            atol=2e-15,
            max_step=max_step,
        )
        assert sol.success
        return sol.y[:, -1]

    ref, check = reference(np.inf), reference(2**-10)
    precision_error = np.max(np.abs(ref - check))
    steps = 2.0 ** -np.arange(3, 7)
    errors = []
    for h in steps:
        step = preset(h, d=1, n=8, order=2, sigma=(0, 0))
        initial = jnp.broadcast_to(jnp.asarray(start)[:, None], (2, 8))
        tail = jax.jit(spde.stochastic_rollout(step, int(1 / h), stride=int(1 / h)))(
            initial,
            jax.random.key(72002),
        )[-1]
        errors.append(float(np.max(np.abs(np.asarray(tail) - ref[:, None]))))
    order = np.polyfit(np.log(steps), np.log(errors), 1)[0]
    print(
        f"DOP853 terminal state {ref.tolist()}, "
        f"independent discrepancy {precision_error:.6e}."
    )
    print(f"ODE max errors {errors}; fitted order {order:.8f}.")
    assert precision_error < 0.01 * errors[-1]
    assert 1.85 <= order <= 2.15


def integrated_rate(rate, h):
    """Integral of exp(t * rate) over one step."""
    integral = np.full_like(rate, h)
    return np.divide(np.expm1(h * rate), rate, out=integral, where=rate != 0)


def discrete_map(h, s, b=B):
    linear = -s * np.array(NU)
    m = np.diag(np.exp(h * linear)) + integrated_rate(linear, h)[:, None] * jacobian(b)
    sigma = Q * integrated_rate(linear[:, None] + linear[None, :], h)
    return m, sigma


@pytest.mark.parametrize("b", [3 / 2, 13 / 8])
@X64
def test_brusselator_modal_map_and_onset(b):
    """The half-rule masks the linearised reaction, so M=E+PJ on retained modes.

    All forced modes, (0,0), (1,0) and (1,1), and the (2,0) check mode
    are retained on the registered N=16 grid.
    """
    h = 2**-6
    step = linear_stepper(h, b, noisy=False)
    advance = jax.jit(lambda u: step.step_with_increment(u, jnp.zeros_like(u)))
    for i, j in (*MODES, (2, 0)):
        s = i**2 + j**2
        expected, _ = discrete_map(h, s, b)
        data = np.zeros((2, 2, N, N // 2 + 1), dtype=complex)
        data[:, :, i, j] = np.eye(2)
        if i and not j:
            data[:, :, -i, j] = np.eye(2)
        output = np.asarray(jax.vmap(advance)(data))[:, :, i, j].T
        error = np.max(np.abs(output - expected)) / np.max(np.abs(expected))
        growth = np.log(np.max(np.abs(np.linalg.eigvals(output)))) / h
        analytic = np.max(
            np.linalg.eigvals(jacobian(b) - np.diag(s * np.array(NU))).real
        )
        print(
            f"b={b:g} s={s}: rel={error:.3e}, log(rho)/h={growth:.8f}, "
            f"max Re(J)={analytic:.8f}"
        )
        assert error <= BOUND
        unstable = s == 2 and b == 13 / 8
        assert (growth > 0) == unstable and (analytic > 0) == unstable
        assert growth != 0 and analytic != 0


def stationary(h, mode):
    m, sigma = discrete_map(h, sum(k**2 for k in mode))
    radius = np.max(np.abs(np.linalg.eigvals(m)))
    assert radius < 1
    cov = np.linalg.solve(np.eye(4) - np.kron(m, m), sigma.ravel()).reshape(2, 2)
    return cov, radius


def initial_batch(seed, level, before, covs):
    """Draw independent real L2 Fourier states with the NumPy reference covariance."""
    normals = np.stack(
        [
            np.random.default_rng(
                np.random.SeedSequence([seed, level, i])
            ).standard_normal((5, 2))
            for i in range(before, before + BATCH)
        ]
    )
    raw = np.zeros((BATCH, 2, N, N // 2 + 1), dtype=complex)
    offset = 0
    for (i, j), cov in zip(MODES, covs, strict=True):
        factor = np.linalg.cholesky(cov)
        real = normals[:, offset] @ factor.T
        coeff = real * (N**2 / LENGTH)
        offset += 1
        if i or j:
            imag = normals[:, offset] @ factor.T
            coeff = (real - 1j * imag) * (N**2 / (math.sqrt(2) * LENGTH))
            offset += 1
        raw[:, :, i, j] = coeff
        if i and not j:
            raw[:, :, -i, j] = coeff.conj()
    return raw


def real_coordinates(final, mode):
    """DC scales by sqrt(volume)/N^2; paired coordinates gain sqrt(2)."""
    i, j = mode
    coeff = final[:, :, i, j]
    scale = LENGTH / N**2
    if mode == (0, 0):
        return coeff.real * scale
    return np.concatenate((coeff.real, -coeff.imag), axis=1) * (math.sqrt(2) * scale)


def trajectory(step, steps, seed, level, *, check_support):
    root = jax.random.fold_in(jax.random.key(seed), level)
    zero_kicks = jnp.asarray(np.stack((~FORCED, np.ones_like(FORCED))))

    def path(state, i):
        key = jax.random.fold_in(root, i)

        def update(t, carry):
            u, violated = carry
            kick = step.sample_increment(jax.random.fold_in(key, t))
            if check_support:
                violated |= jnp.any((kick != 0) & zero_kicks)
            return step.step_with_increment(u, kick), violated

        return jax.lax.fori_loop(0, steps, update, (state, False))

    return jax.jit(jax.vmap(path))


@pytest.mark.slow
@pytest.mark.parametrize("level", [3, 5])
@X64
def test_brusselator_discrete_lyapunov(level):
    """ETDRK1 linearised reaction passes through the half-rule mask.

    E+PJ applies only on retained modes, including (0,0), (1,0), (1,1)
    at N=16. In the real L2 basis the kick uses the integrated Sigma.
    Raw grid FFT maps real coefficients by N²/L for DC and N²/(sqrt(2)L)
    for each part of a pair. Var(X_i X_j) = C_ii C_jj + C_ij².
    """
    h = 2.0**-level
    paths = 32768
    covs, radii = zip(*(stationary(h, mode) for mode in MODES), strict=True)
    ideals = [covs[0], *(np.kron(np.eye(2), c) for c in covs[1:])]
    indices = [np.tril_indices(len(c)) for c in ideals]
    targets = np.concatenate([c[ij] for c, ij in zip(ideals, indices, strict=True)])
    variance = np.concatenate(
        [
            (np.outer(c.diagonal(), c.diagonal()) + c**2)[ij]
            for c, ij in zip(ideals, indices, strict=True)
        ]
    )
    se = np.sqrt(variance / paths)
    nonzero = targets != 0
    prediction = np.max(se[nonzero] / np.abs(targets[nonzero]))
    sums, sumsq = np.zeros_like(targets), np.zeros_like(targets)
    scale = unforced = partner = self_im = 0.0
    k = np.arange(N)
    self_modes = (2 * k % N) == 0
    advance = trajectory(
        linear_stepper(h, B, noisy=True), 64, 72200, level, check_support=True
    )
    for before in range(0, paths, BATCH):
        final, invalid = advance(
            initial_batch(72100, level, before, covs),
            jnp.arange(before, before + BATCH),
        )
        final = np.asarray(final)
        assert not np.any(np.asarray(invalid))
        assert np.all(final[..., ~RETAINED] == 0)
        scale = max(scale, np.max(np.abs(final)))
        unforced = max(unforced, np.max(np.abs(final[..., RETAINED & ~FORCED])))
        faces = final[..., (0, N // 2)]
        partner = max(partner, np.max(np.abs(faces - faces[..., -k % N, :].conj())))
        self_im = max(self_im, np.max(np.abs(faces[..., self_modes, :].imag)))
        products = []
        for mode, (i, j) in zip(MODES, indices, strict=True):
            x = real_coordinates(final, mode)
            products.append(x[:, i] * x[:, j])
        values = np.concatenate(products, axis=1)
        sums += values.sum(axis=0)
        sumsq += (values**2).sum(axis=0)
    mean = sums / paths
    z = np.abs(mean - targets) / se
    empirical_se = np.sqrt(np.maximum(sumsq - paths * mean**2, 0) / (paths - 1) / paths)
    rse = empirical_se[nonzero] / np.abs(mean[nonzero])
    print(
        f"h={h:g}, stable radii={radii}, comparisons={len(z)}, max |z|={z.max():.6f} "
        f"(limit {Z_LIMIT:.6f}), max RSE={100 * rse.max():.4f}% "
        f"(Gaussian planning {100 * prediction:.4f}%)."
    )
    print(
        f"raw scale={scale:.6g}, round-off ratios partner={partner / scale:.3e}, "
        f"self_im={self_im / scale:.3e}, retained unforced={unforced / scale:.3e}; "
        "exact support passed."
    )
    print(
        f"mode-wise triangular targets={targets.tolist()}, estimates={mean.tolist()}."
    )
    assert max(unforced, partner, self_im) <= BOUND * scale
    assert z.max() <= Z_LIMIT
    assert rse.max() <= 0.04


def test_brusselator_continuum_ladder_diagnostic():
    """The discrete covariance approaches a continuous Lyapunov solution."""
    steps = 2.0 ** -np.arange(3, 8)
    for mode in MODES:
        j = jacobian(B) - np.diag(sum(k**2 for k in mode) * np.array(NU))
        op = np.kron(j, np.eye(2)) + np.kron(np.eye(2), j)
        target = np.linalg.solve(op, -Q.ravel()).reshape(2, 2)
        bias = np.asarray([stationary(h, mode)[0] - target for h in steps])
        relative = np.max(np.abs(bias), axis=(1, 2)) / np.max(np.abs(target))
        fit = np.polyfit(np.log(steps), np.log(relative), 1)[0]
        print(
            f"mode={mode} target={target.tolist()} relative={relative.tolist()} "
            f"slope={fit:.6f}"
        )
        print(f"mode={mode} C_h-C={bias.tolist()}")


@pytest.mark.slow
@pytest.mark.parametrize("level", [4, 5, 6])
@X64
def test_brusselator_nonlinear_spectrum_diagnostic(level):
    """Compare small-noise nonlinear endpoint spectra with scheme-exact linear ones."""
    eps, h = 2.0**-level, 2**-6
    paths = 4096
    covs = [stationary(h, mode)[0] for mode in MODES]
    step = preset(
        h,
        order=1,
        mean_noise=(True, True),
        noise_factor=((eps,), (0,)),
        noise_spectrum=Modes(MODES, reflect=False),
    )
    advance = trajectory(step, int(8 / h), 72300, level, check_support=False)
    batch_covs = []
    failures = 0
    for before in range(0, paths, BATCH):
        initial = eps * initial_batch(72400, level, before, covs)
        initial[:, :, 0, 0] += N**2 * np.array([A, B / A])
        final, _ = advance(initial, jnp.arange(before, before + BATCH))
        final = np.asarray(final).copy()
        failures += int(np.count_nonzero(~np.isfinite(final).all(axis=(1, 2, 3))))
        final[:, :, 0, 0] -= N**2 * np.array([A, B / A])
        blocks = []
        for mode in MODES:
            x = real_coordinates(final, mode) / eps
            c = np.cov(x, rowvar=False)
            blocks.append(c if mode == (0, 0) else (c[:2, :2] + c[2:, 2:]) / 2)
        batch_covs.append(blocks)
    print(f"epsilon={eps:g} failures={failures}/{paths}; no path filtering.")
    values = np.asarray(batch_covs)
    for i, mode in enumerate(MODES):
        ij = np.tril_indices(2)
        observed = values[:, i].mean(axis=0)[ij]
        se = values[:, i].std(axis=0, ddof=1)[ij] / math.sqrt(len(values))
        target = covs[i][ij]
        print(
            f"mode={mode} cov/eps²={observed.tolist()}, SE={se.tolist()}, "
            f"bias={(observed - target).tolist()}, "
            f"relative={((observed - target) / target).tolist()}"
        )
