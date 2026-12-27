"""Verification of multilevel Monte Carlo and its public increment pairing."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import exponax_spde as spde
from exponax_spde import MLMCResult, _mlmc, mlmc
from validation._mlmc import LENGTH, Y0, N, exact_mean, model


def ou_stepper(dt):
    return model(2, round(-math.log2(dt)), exact=True)


def taylor_ou_stepper(dt):
    return model(3, round(-math.log2(dt)), exact=True)


def cosine():
    return jnp.cos(2 * jnp.pi * jnp.arange(N) / N)


def initial(key):
    del key
    return (Y0 * jnp.sqrt(2 / LENGTH) * cosine())[None, :]


def power(u):
    return (jnp.sqrt(2 * LENGTH) * jnp.mean(u * cosine())) ** 2


def test_mlmc_reproducible_count_costs_and_disjoint_actual_keys(monkeypatch):
    seen = []
    batches = _mlmc._batches

    def capture(kernel, used, *args):
        seen.append(tuple(map(int, jax.random.key_data(used))))
        return batches(kernel, used, *args)

    def unexpected_timing(*args):
        pytest.fail("the default cost must not measure time")

    monkeypatch.setattr(_mlmc, "_batches", capture)
    monkeypatch.setattr(_mlmc, "_measure_cost", unexpected_timing)
    key = jax.random.key(583001)
    kwargs = dict(
        t_final=1,
        h0=1,
        target_rmse=0.1,
        key=key,
        pilot_paths=32,
        batch=16,
    )
    a = mlmc(ou_stepper, initial, power, **kwargs)
    recorded = set(seen)
    assert len(recorded) == len(seen)
    pilot, choice, estimate = _mlmc._stage_keys(key)
    expected = {
        tuple(map(int, jax.random.key_data(_mlmc._level_key(root, i))))
        for root, levels in (
            (pilot, range(1)),
            (choice, range(1, 4)),
            (estimate, range(a.coarsest_level, 4)),
        )
        for i in levels
    }
    assert recorded == expected
    seen.clear()
    b = mlmc(ou_stepper, initial, power, **kwargs)
    assert isinstance(a, MLMCResult) and a.finest_level == 3
    assert a == b and set(seen) == recorded
    first = a.coarsest_level
    assert a.level_costs == (2**first,) + tuple(
        3 * 2 ** (j - 1) for j in range(first + 1, 4)
    )


@pytest.mark.parametrize(
    ("coarsest", "finest", "levels"),
    [(None, 3, (0, 1, 2, 3)), (0, 4, (0, 1, 2, 3, 4)), (2, 3, (2, 1, 2, 3))],
)
def test_mlmc_pilot_cost_counts_every_pilot_path(monkeypatch, coarsest, finest, levels):
    """One batch of single paths on the base level, then pairs down to L-2."""
    steps = []
    kernel = _mlmc._kernel

    def record(*args):
        *_, count, paired = args
        steps.append(count + paired * count // 2)
        return kernel(*args)

    monkeypatch.setattr(_mlmc, "_kernel", record)
    result = mlmc(
        ou_stepper,
        initial,
        power,
        t_final=1,
        h0=1,
        target_rmse=0.5,
        key=jax.random.key(583003),
        coarsest_level=coarsest,
        finest_level=finest,
        pilot_paths=32,
        batch=16,
    )
    single, *pairs = levels
    work = 2**single + sum(3 * 2 ** (j - 1) for j in pairs)
    assert result.pilot_cost == 32 * work
    assert set(steps) >= {2**single, *(3 * 2 ** (j - 1) for j in pairs)}


def test_mlmc_allocation_and_tie_break():
    variance = np.asarray([1.0, 0.125])
    cost = np.asarray([1.0, 3.0])
    counts = _mlmc._allocation(variance, cost, 0.01, 16, 2000)
    assert np.all(np.asarray(counts) % 16 == 0)
    assert float(np.sum(variance / counts)) <= 0.01
    with pytest.raises(ValueError, match="max_paths"):
        _mlmc._allocation(variance, cost, 0.01, 16, 32)
    assert _mlmc._coarsest_level([1.0, 2.0], [0.0, 1.0, 0.5]) == 0
    assert _mlmc._coarsest_level([1.0, 1.5], [0.0, 1.0, 0.5]) == 1


@pytest.mark.parametrize(
    "factory",
    [ou_stepper, taylor_ou_stepper],
    ids=("array", "joint"),
)
def test_mlmc_exact_linear_ou_mean(factory):
    """The squared cosine coordinate has mean (E a)^2 + Var(a).

    Its OU rate is .2+.5=.7 and the L2-orthonormal forcing is SIGMA, so
    Var(a)=SIGMA**2*(1-exp(-1.4))/(1.4) at T=1. Each coupled OU pair is
    pathwise equal at the terminal time, even with the joint Taylor draws.
    """
    result = mlmc(
        factory,
        initial,
        power,
        t_final=1,
        h0=1,
        target_rmse=0.0125,
        key=jax.random.key(583002),
        coarsest_level=0,
        finest_level=3,
        pilot_paths=1024,
        batch=128,
    )
    expected = exact_mean(2)
    assert abs(result.estimate - expected) <= 5 * result.standard_error
    assert result.standard_error / expected <= 0.04
    assert result.bias_estimate < 1e-14
    assert max(map(abs, result.level_means[1:])) < 1e-14
    assert max(result.level_variances[1:]) < 1e-28
    # Corrections at round-off level say nothing about tails or the coupling.
    assert result.kurtosis == 0 and result.consistency <= 1


@pytest.mark.parametrize(
    ("corrections", "bias", "rate"),
    [
        # Order one, and rate about 0.43: the mean of u and of u_x squared under
        # space-time white noise at steps 1/8 to 1/32, with their exact bias.
        ((-1.61573e-2, -7.80965e-3, -3.89928e-3), 3.97406e-3, (0.95, 1.0)),
        ((-2.29661e-2, -1.71140e-2, -1.28201e-2), 2.95583e-2, (0.5, 0.5)),
        # Order two, where the rate is capped.
        ((1.6e-2, 4e-3, 1e-3), 1e-3 / 3, (1.0, 1.0)),
        # Error terms h and -4 h**2 cancel in part at the finest step 1/8.
        ((-1 / 2 + 3, -1 / 4 + 3 / 4, -1 / 8 + 3 / 16), 1 / 8 - 1 / 16, (1.0, 1.0)),
    ],
    ids=("order one", "white-noise gradient", "order two", "cancellation"),
)
def test_mlmc_weak_tail_covers_known_bias(corrections, bias, rate):
    estimate, weak, _ = _mlmc._weak_tail(corrections, np.zeros(3), 8192)
    assert rate[0] <= weak <= rate[1]
    assert bias <= estimate
    margin, _, _ = _mlmc._weak_tail(corrections, np.ones(3), 8192)
    assert margin > estimate


def test_mlmc_weak_tail_accepts_zero_corrections():
    assert _mlmc._weak_tail(np.zeros(3), np.zeros(3), 8192)[0] < 1e-300


class WrongCoupling(eqx.Module):
    """A stepper whose coarse increments are too large."""

    stepper: eqx.Module
    num_spatial_dims: int = 1
    num_points: int = N

    def sample_increment(self, key):
        return self.stepper.sample_increment(key)

    def step_with_increment(self, state, increment):
        return self.stepper.step_with_increment(state, increment)

    def coarsen_increments(self, increments):
        coarse = self.stepper.coarsen_increments(increments)
        return jax.tree.map(lambda kick: 1.2 * kick, coarse)


def test_mlmc_reports_interval_and_refuses_wrong_coupling():
    kwargs = dict(
        t_final=1,
        h0=1,
        target_rmse=1.0,
        key=jax.random.key(583003),
        coarsest_level=0,
        finest_level=3,
        pilot_paths=2048,
    )
    result = mlmc(ou_stepper, initial, power, **kwargs)
    low, high = result.interval()
    assert (low + high) / 2 == pytest.approx(result.estimate)
    half_width = 1.959964 * result.standard_error + result.bias_estimate
    assert (high - low) / 2 == pytest.approx(half_width)
    assert result.interval(0.99)[0] < low
    assert np.isfinite(result.interval(np.nextafter(1.0, 0.0))).all()
    with pytest.raises(ValueError, match="between 0 and 1"):
        result.interval(1.0)
    assert result.consistency <= 1
    del kwargs["finest_level"]
    for fixed in ({}, {"finest_level": 3}):
        with pytest.raises(ValueError, match="do not share a law"):
            mlmc(
                lambda h: WrongCoupling(ou_stepper(h)),
                initial,
                power,
                **kwargs,
                **fixed,
            )


def test_mlmc_warns_about_consistency(monkeypatch):
    monkeypatch.setattr(_mlmc, "_consistency", lambda *args: 1.5)
    with pytest.warns(RuntimeWarning, match="consistency value 1.5"):
        mlmc(
            ou_stepper,
            initial,
            power,
            t_final=1,
            h0=1,
            target_rmse=1.0,
            key=jax.random.key(583003),
            pilot_paths=64,
        )


def test_mlmc_variance_floor():
    """A variance follows the decay of the coarser levels to within a factor of two."""
    np.testing.assert_allclose(_mlmc._floor([1, 0.25, 0]), [1, 0.25, 1 / 32])
    np.testing.assert_allclose(_mlmc._floor([1, 0.25, 1 / 16]), [1, 0.25, 1 / 16])
    np.testing.assert_allclose(_mlmc._floor([1, 0]), [1, 2**-1.5])
    np.testing.assert_array_equal(_mlmc._floor([1, 2, 4]), [1, 2, 4])
    np.testing.assert_array_equal(_mlmc._floor([0, 0, 0]), np.zeros(3))


def test_mlmc_adds_paths_when_pilots_underestimate_the_variance(monkeypatch):
    kwargs = dict(
        t_final=1,
        h0=0.25,
        target_rmse=0.02,
        key=jax.random.key(583006),
        coarsest_level=0,
        finest_level=4,
    )
    plain = mlmc(ou_stepper, initial, power, **kwargs)
    pilot, moments = _mlmc._pilot, _mlmc._moments

    def low_pilot(*args):
        result = pilot(*args)
        mean, variance = result.correction
        return result._replace(correction=(mean, variance / 16))

    def low_moments(*args):
        mean, variance = moments(*args)
        return mean, variance / 16

    monkeypatch.setattr(_mlmc, "_pilot", low_pilot)
    monkeypatch.setattr(_mlmc, "_moments", low_moments)
    result = mlmc(ou_stepper, initial, power, **kwargs)
    assert result.standard_error <= 1.1 * 0.02 / 2
    assert result.standard_error == pytest.approx(
        math.sqrt(sum(map(lambda v, n: v / n, result.level_variances, result.counts)))
    )
    assert sum(result.counts) == pytest.approx(sum(plain.counts), rel=0.25)


def rare_event(level):
    def payoff(u):
        return jnp.where(u[0, 0] > level, 1.0, 0.0)

    return payoff


def test_mlmc_refuses_a_bias_that_no_pilot_path_shows():
    """No pilot path changes between steps, but one change in 256 could be missed."""
    kwargs = dict(t_final=1, h0=0.25, key=jax.random.key(583008))
    kwargs |= dict(pilot_paths=256, finest_level=3)
    kernel = _mlmc._kernel(ou_stepper, initial, rare_event(0.0), 0.125, 8, True)
    pilot = _mlmc._pilot(kernel, jax.random.key(0), 256, 128)
    assert pilot.spread == 1

    def exact_stepper(h):
        return spde.StochasticDiffusion(1, 1.0, 8, h, sigma=1.0, mean_noise=True)

    with pytest.raises(ValueError, match="Raise pilot_paths"):
        mlmc(exact_stepper, initial, rare_event(0.0), target_rmse=0.01, **kwargs)
    result = mlmc(exact_stepper, initial, rare_event(0.0), target_rmse=0.05, **kwargs)
    assert 0 < result.bias_estimate <= 0.025


class Law:
    """A stepper whose payoff on level l is law(l, x), with x uniform in [0, 1]."""

    def __init__(self, law, dt):
        self.dt, self.slope = dt, law(round(-math.log2(dt)))

    def to_coefficients(self, u):
        return u

    def to_physical(self, u):
        return u

    def sample_increment(self, key):
        return jnp.zeros(())

    def coarsen_increments(self, increments):
        return increments[0]

    def step_with_increment(self, u, increment):
        return u.at[1].add(self.dt * self.slope(u[0]))


def mlmc_of_law(law, target_rmse, **kwargs):
    return mlmc(
        lambda dt: Law(law, dt),
        lambda key: jnp.array([jax.random.uniform(key), 0.0]),
        lambda u: u[1],
        t_final=1,
        h0=1,
        target_rmse=target_rmse,
        key=jax.random.key(583010),
        pilot_paths=32,
        **kwargs,
    )


def coin(x):
    return jnp.where(x < 0.5, 1.0, 0.0)


@pytest.mark.parametrize("finest_level", [None, 3])
def test_mlmc_allows_for_a_missed_path_only_if_every_correction_is_zero(finest_level):
    """Distinguish constant nonzero corrections from a missed path.

    With spread R=1 and M=32 pilots, one missed path gives sample variance R²/M.
    All three corrected sizes are 2R/M. The fitted weak rate is therefore clipped
    to 1/2, and the allowance is 1.1 * (2R/M) / (sqrt(2) - 1).
    """
    kwargs = dict(finest_level=finest_level)
    # P_l = B + 2**-l / 256 has the corrections -2**-l / 256 on every path.
    result = mlmc_of_law(lambda level: lambda x: coin(x) + 2.0**-level / 256, 0.02)
    assert result.finest_level == 3
    assert result.bias_estimate == pytest.approx(1.1 * 2**-3 / 256, rel=1e-12)
    # P_l = B + l / 512 has the correction 1 / 512 on every path and level.
    with pytest.raises(ValueError, match="do not decrease"):
        mlmc_of_law(lambda level: lambda x: coin(x) + level / 512, 0.5, **kwargs)
    # P_l = B has no correction. One changed path of 32 would have the size 1.
    allowance = 1.1 * 2 / 32 / (math.sqrt(2) - 1)
    result = mlmc_of_law(lambda level: coin, 2.01 * allowance, **kwargs)
    assert result.bias_estimate == pytest.approx(allowance, rel=1e-12)
    with pytest.raises(ValueError, match="Raise pilot_paths"):
        mlmc_of_law(lambda level: coin, 1.99 * allowance, finest_level=3)


@pytest.mark.parametrize("coarsest_level", [10, 12])
def test_mlmc_reports_a_coarsest_level_above_the_automatic_range(coarsest_level):
    with pytest.raises(ValueError, match="unresolved through level nine"):
        mlmc_of_law(lambda level: coin, 1.0, coarsest_level=coarsest_level)


@pytest.mark.parametrize(("scale", "expected"), [(1.0, 16), (0.75, 30)])
def test_mlmc_adds_paths_with_a_subnormal_variance_budget(monkeypatch, scale, expected):
    """Cost 1,024 underflows V/C, although two paths miss the variance budget."""
    tiny = float(np.nextafter(0.0, 1.0))
    variance = 16 * tiny
    pair = _mlmc._Pilot((0.0, 0.0), (0.0, 0.0), (0.0, 0.0), 0.0, 0.0, 0.0)
    monkeypatch.setattr(_mlmc, "_kernel", lambda *args: None)
    monkeypatch.setattr(_mlmc, "_pilot", lambda *args: pair)
    monkeypatch.setattr(_mlmc, "_moments", lambda *args: (0.0, 0.0))

    def accumulate(total, kernel, key, paths, batch):
        assert paths > total.count, "The over-budget iteration stopped adding paths."
        return _mlmc._Sums(paths, 0.0, variance * (paths - 1))

    monkeypatch.setattr(_mlmc, "_accumulate", accumulate)
    target = 2 * scale * math.sqrt(tiny)
    with pytest.warns(RuntimeWarning, match="payoff is the same"):
        result = mlmc(
            ou_stepper,
            initial,
            power,
            t_final=128,
            h0=1,
            target_rmse=target,
            key=jax.random.key(583010),
            coarsest_level=3,
            finest_level=3,
            pilot_paths=32,
            batch=2,
            max_paths=32,
        )
    assert result.level_costs == (1024.0,)
    assert result.counts == (expected,)
    assert result.standard_error / math.sqrt(tiny) == pytest.approx(
        math.sqrt(16 / expected)
    )
    assert result.standard_error <= target / 2


def test_mlmc_warns_when_no_pilot_sees_an_event():
    kwargs = dict(t_final=1, h0=0.25, target_rmse=0.01, key=jax.random.key(583009))
    with pytest.warns(RuntimeWarning, match="the same on all 2048 pilot paths"):
        result = mlmc(ou_stepper, initial, rare_event(1e6), **kwargs)
    assert result.estimate == result.standard_error == 0


def test_mlmc_continues_the_path_numbers():
    """Paths added later give the same sums as one run with all paths."""

    def values(key, ids):
        return jnp.sin(ids.astype(float))

    once = _mlmc._accumulate(_mlmc._Sums(), values, None, 100, 16)
    first = _mlmc._accumulate(_mlmc._Sums(), values, None, 32, 16)
    twice = _mlmc._accumulate(first, values, None, 100, 16)
    np.testing.assert_allclose(twice, once, rtol=1e-12)
    assert once.variance == pytest.approx(np.var(np.sin(np.arange(100.0)), ddof=1))


def test_mlmc_refuses_corrections_that_do_not_decrease():
    """The mean of u_xx**2 under white noise needs steps that resolve all modes."""
    points = 64
    wavenumbers = jnp.arange(points // 2 + 1.0)

    def factory(h):
        return spde.StochasticReactionDiffusion(
            1,
            2 * jnp.pi,
            points,
            h,
            diffusivity=1.0,
            first_order_coefficient=0.0,
            reaction=lambda u: -u,
            sigma=1.0,
            noise_alpha=0.0,
        )

    def curvature(u):
        second = jnp.fft.irfft(-(wavenumbers**2) * jnp.fft.rfft(u[0]), n=points)
        return jnp.mean(second**2)

    with pytest.raises(ValueError, match="corrections do not decrease"):
        mlmc(
            factory,
            lambda key: jnp.zeros((1, points)),
            curvature,
            t_final=1.0,
            h0=0.25,
            target_rmse=1e5,
            finest_level=3,
            key=jax.random.key(583007),
        )


def test_mlmc_pilot_diagnostics_are_scale_free():
    """Large payoffs do not overflow, and round-off follows the payoff's precision."""

    def pilot(difference, fine):
        outputs = difference, fine, fine - difference
        return _mlmc._pilot(lambda key, ids: outputs, None, 2, 2)

    large = pilot(np.asarray([-1e100, 1e100]), np.zeros(2))
    assert large.kurtosis == pytest.approx(1)
    large = pilot(np.asarray([-1e145, 1e145]), np.full(2, 1e155))
    assert large.kurtosis == pytest.approx(1)
    small = np.asarray([-1e-6, 1e-6])
    assert pilot(small, np.ones(2)).kurtosis == pytest.approx(1)
    assert pilot(small.astype(np.float32), np.ones(2, np.float32)).kurtosis == 0
    half = jnp.ones(2, jnp.bfloat16)
    assert pilot(0 * half, half).round_off == 64 * 2.0**-7
    # Two deterministic negative payoffs that differ.
    assert _mlmc._consistency((-1.0, 0.0), (-2.0, 0.0), 2, 1e-14) > 1


def test_mlmc_pilot_keeps_a_small_coarse_payoff():
    """A coarse payoff lost in the rounded correction is still compared exactly."""
    fine, coarse = np.full(2, 1e16), np.ones(2)
    outputs = fine - coarse, fine, coarse
    pilot = _mlmc._pilot(lambda key, ids: outputs, None, 2, 2)
    assert pilot.coarse == (1.0, 0.0)
    assert _mlmc._consistency((1.0, 0.0), pilot.coarse, 2, pilot.round_off) == 0


def test_mlmc_automatic_level_stays_above_a_fixed_base():
    steps = []

    def factory(h):
        steps.append(h)
        return ou_stepper(h)

    result = mlmc(
        factory,
        initial,
        power,
        t_final=1,
        h0=1,
        target_rmse=1.0,
        key=jax.random.key(583004),
        coarsest_level=1,
        pilot_paths=64,
        batch=64,
    )
    assert (result.coarsest_level, result.finest_level) == (1, 4)
    assert max(steps) == 1 / 2


def test_mlmc_needs_three_corrections():
    with pytest.raises(ValueError, match="finest_level must be an integer >= 3"):
        mlmc(
            ou_stepper,
            initial,
            power,
            t_final=1,
            h0=1,
            target_rmse=0.1,
            key=jax.random.key(0),
            finest_level=2,
        )
