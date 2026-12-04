"""Verification of the experimental estimator and its public increment pairing."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exponax_spde import _mlmc
from exponax_spde.experimental import MLMCResult, mlmc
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
    moments = _mlmc._moments

    def capture(kernel, used, paths, batch):
        seen.append(tuple(map(int, jax.random.key_data(used))))
        return moments(kernel, used, paths, batch)

    def unexpected_timing(*args):
        pytest.fail("the default cost must not measure time")

    monkeypatch.setattr(_mlmc, "_moments", capture)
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
            (pilot, range(2)),
            (choice, range(1, 3)),
            (estimate, range(a.coarsest_level, 3)),
        )
        for i in levels
    }
    assert recorded == expected
    seen.clear()
    b = mlmc(ou_stepper, initial, power, **kwargs)
    assert isinstance(a, MLMCResult) and a.finest_level == 2
    assert a == b and set(seen) == recorded
    first = a.coarsest_level
    assert a.level_costs == (2**first,) + tuple(
        3 * 2 ** (j - 1) for j in range(first + 1, 3)
    )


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
        finest_level=2,
        pilot_paths=1024,
        batch=128,
    )
    expected = exact_mean(2)
    assert abs(result.estimate - expected) <= 5 * result.standard_error
    assert result.standard_error / expected <= 0.04
    assert result.bias_estimate < 1e-14
    assert max(map(abs, result.level_means[1:])) < 1e-14
    assert max(result.level_variances[1:]) < 1e-28
