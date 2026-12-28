"""Verdicts of the gate runner of #298 when a gate fails."""

import copy
import json
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exponax_spde import MLMCResult
from validation import mlmc_scope

UNRESOLVED = "MLMC weak-tail budget unresolved through level nine"
RECORD = {
    "replay": True,
    "exact_step": True,
    "parity": [{"unequal": []}] * 3,
    "errors": {
        "finest_level": "finest_level must be an integer >= 3",
        "allocation": "MLMC allocation exceeds max_paths",
        "unresolved": UNRESOLVED,
    },
    "configurations": [{"finite": True, "consistency": 0.5}] * 35,
}


@pytest.mark.parametrize("name", RECORD["errors"])
def test_contract_needs_every_rejection(name):
    assert mlmc_scope.contract_verdict(RECORD)
    record = copy.deepcopy(RECORD)
    record["errors"][name] = ""
    assert not mlmc_scope.contract_verdict(record)


def test_contract_needs_every_configuration():
    record = RECORD | {"configurations": RECORD["configurations"][1:]}
    assert not mlmc_scope.contract_verdict(record)


class Refusing:
    """A driver that ends every call after the first ones with an error."""

    def __init__(self, finished, message):
        self.finished, self.message, self.calls = finished, message, 0

    def mlmc(self, *args, target_rmse, **kwargs):
        self.calls += 1
        if self.calls > self.finished:
            raise ValueError(self.message)
        zeros = (0.0,)
        return MLMCResult(
            *(1.0, target_rmse / 4, 0.0, 0, 3, (128,), zeros, zeros, (4.0,)),
            *(1.0, 1.0, 3.0, 0.5, 1.0),
        )


@pytest.mark.parametrize("finished", [0, 1])
@pytest.mark.parametrize("message", [UNRESOLVED, "payoff must return a finite value"])
def test_sampled_gate_records_a_failure(finished, message):
    module = Refusing(finished, message)
    row = mlmc_scope.sample(module, "event", 1.0, 5, 0, 3)
    assert row["finished"] == finished
    assert row["refused"] + len(row["failures"]) == 5 - finished
    assert not mlmc_scope.sample_verdict(row, 5)


def test_sampled_gate_records_other_exceptions():
    class Broken:
        def mlmc(self, *args, **kwargs):
            raise RuntimeError("out of memory")

    row = mlmc_scope.sample(Broken(), "event", 1.0, 3, 0, 3)
    assert row["failures"] == ["RuntimeError: out of memory"] * 3
    assert not mlmc_scope.sample_verdict(row, 3)


@pytest.mark.parametrize(
    "exception",
    [RuntimeError(UNRESOLVED), ValueError("invalid max_paths value")],
)
def test_rare_gate_cannot_count_unexpected_rejections(exception):
    class Broken:
        def mlmc(self, *args, **kwargs):
            raise exception

    rows = mlmc_scope.rare_events(Broken(), 2, 0, 6)
    assert not mlmc_scope.rare_verdict(rows, 2)
    failures = [f"{type(exception).__name__}: {exception}"] * 2
    assert all(row["failures"] == failures for row in rows)


def test_sampled_gate_cannot_count_an_unexpected_bias_error():
    class Broken(Refusing):
        def mlmc(self, *args, **kwargs):
            if self.calls == self.finished:
                raise RuntimeError(UNRESOLVED)
            return super().mlmc(*args, **kwargs)

    row = mlmc_scope.sample(Broken(19, ""), "event", 1.0, 20, 0, 3)
    assert not mlmc_scope.sample_verdict(row, 20)
    assert row["failures"] == [f"RuntimeError: {UNRESOLVED}"]


def test_sampled_gate_checks_every_standard_error():
    class Broken(Refusing):
        def mlmc(self, *args, **kwargs):
            value = super().mlmc(*args, **kwargs)
            return (
                value._replace(standard_error=float("nan"))
                if self.calls == 2
                else value
            )

    row = mlmc_scope.sample(Broken(100, ""), "event", 1.0, 100, 0, 3)
    assert not mlmc_scope.sample_verdict(row, 100)


def test_rare_gate_needs_every_call():
    empty = {"refused": 0, "over_limit": 0, "warned": 0, "silent": 0, "failures": []}
    good = [empty | {"refused": 3, "over_limit": 1, "warned": 1}] * 2
    assert mlmc_scope.rare_verdict(good, 5)
    assert not mlmc_scope.rare_verdict([empty] * 2, 0)
    assert not mlmc_scope.rare_verdict(good[:1], 5)
    for key, value in (("silent", 1), ("failures", ["RuntimeError"])):
        assert not mlmc_scope.rare_verdict(
            [good[0], good[1] | {"warned": 0, key: value}], 5
        )


def test_reference_gate_can_fail(monkeypatch):
    exact, second = mlmc_scope.references()
    monkeypatch.setattr(mlmc_scope, "references", lambda: (exact, second))
    assert mlmc_scope.s0()[1]
    second["kdv"] *= 1 + 1e-8
    assert not mlmc_scope.s0()[1]


def test_bias_gate_fails_without_the_rate_limit(monkeypatch):
    assert mlmc_scope.s1()[1]
    monkeypatch.setattr(mlmc_scope, "RATE_LIMIT", -10)
    record, passed = mlmc_scope.s1()
    assert record["worst_accepted"] > 12 and not passed


@pytest.mark.parametrize(
    ("change", "passed"),
    [
        ({}, True),
        ({"standard_error": 0.26}, True),
        ({"standard_error": 0.27}, False),
        ({"standard_error": 0.24}, False),
        ({"estimate": 1.1}, False),
        ({"pilot_cost": 2.0}, False),
    ],
)
def test_replay_gate_accepts_only_a_larger_standard_error(monkeypatch, change, passed):
    zeros = (0.0,)
    result = mlmc_scope.driver.MLMCResult(
        *(1.0, 0.25, 0.0, 0, 3, (128,), zeros, zeros, (4.0,)),
        *(1.0, 1.0, 3.0, 0.5, 1.0),
    )

    class Fixed:
        def __init__(self, value):
            self.mlmc = lambda *args, **kwargs: value

    monkeypatch.setattr(mlmc_scope, "previous_driver", lambda: Fixed(result))
    monkeypatch.setattr(mlmc_scope, "driver", Fixed(result._replace(**change)))
    assert mlmc_scope.s2(runs=1)[1] == passed


def test_replay_gate_checks_every_standard_error(monkeypatch):
    class Fixed(Refusing):
        def mlmc(self, *args, **kwargs):
            value = super().mlmc(*args, **kwargs)
            if self.calls == 2:
                return value._replace(standard_error=float("nan"))
            return value

    monkeypatch.setattr(mlmc_scope, "previous_driver", lambda: Refusing(6, ""))
    monkeypatch.setattr(mlmc_scope, "driver", Fixed(6, ""))
    assert not mlmc_scope.s2(runs=2)[1]


def test_runner_writes_a_record_when_a_gate_breaks(monkeypatch, tmp_path):
    def broken():
        raise ArithmeticError("no reference")

    monkeypatch.setitem(mlmc_scope.PLAIN, "s0", broken)
    output = tmp_path / "s0.json"
    assert mlmc_scope.main(["s0", "--output", str(output)]) == 1
    record = json.loads(output.read_text())
    assert record["verdict"] == "FAIL"
    assert record["error"] == "ArithmeticError: no reference"
    with pytest.raises(SystemExit):
        mlmc_scope.main(["s4", "--runs", "0"])


def test_runner_marks_runs_that_do_not_decide(monkeypatch, tmp_path):
    monkeypatch.setattr(mlmc_scope, "s4", lambda runs, root_key: ({}, True))
    monkeypatch.setitem(mlmc_scope.SAMPLED, "s3", lambda *args: ({}, True))
    monkeypatch.setitem(mlmc_scope.SAMPLED, "control", lambda *args: ({}, True))
    output = tmp_path / "record.json"
    cases = {("s4",): True, ("s4", "--runs", "3"): False, ("s3",): True}
    cases |= {("s4", "--root-key", "1"): False, ("s3", "--problem", "kdv"): False}
    cases |= {("control",): False, ("control", "--runs", "100"): False}
    for arguments, registered in cases.items():
        assert mlmc_scope.main([*arguments, "--output", str(output)]) == 0
        assert json.loads(output.read_text())["registered"] == registered


def test_sampled_gate_passes_exact_answers():
    row = mlmc_scope.sample(Refusing(5, ""), "event", 1.0, 5, 0, 3)
    assert mlmc_scope.sample_verdict(row, 5)


def step_derivatives(h, use_milstein):
    """Differentiate the package's step in the field and in its normal numbers."""
    stepper = mlmc_scope.multiplicative(h, use_milstein)
    zero = jnp.zeros(mlmc_scope.N)

    def step(u, normals):
        def given(key, shape=(), dtype=float):
            return normals.reshape(shape)

        with patch.object(jax.random, "normal", given):
            kick = stepper.sample_increment(jax.random.key(0))
        state = stepper.step_with_increment(jnp.fft.rfft(u)[None], kick)
        return jnp.fft.irfft(state[0], n=mlmc_scope.N)

    in_field = jax.jacfwd(step)
    linear = jax.jacfwd(in_field, argnums=1)
    quadratic = jax.jacfwd(linear, argnums=1)
    return [np.asarray(f(zero, zero)) for f in (in_field, linear, quadratic)]


@pytest.mark.parametrize("use_milstein", (False, True))
def test_multiplicative_step_has_the_reference_moment(use_milstein):
    """Propagate the field's exact second moment using the package's one-step map.

    With no cubic drift or taming, the step is a matrix A(z) acting on the
    field, with z a vector of independent standard normals. The Fourier
    multiplier sqrt(h q_k / dx) gives the physical noise covariance
    (h / L) sum_k q_k exp(2 pi i k (i - j) / N), since dx = L / N
    and the unit-variance grid normals have Fourier variance N.

    The Milstein step gives A(z) = A0 + sum_i L_i z_i
    + (1/2) sum_ij Q_ij z_i z_j. This is the Taylor factor for the
    Hessian Q. Averaging uses E[z_i z_j] = delta_ij to give the mean
    Abar = A0 + (1/2) sum_i Q_ii. For M = E[u u^T], the first-order
    terms contribute sum_i L_i M L_i^T. Odd Gaussian moments vanish.
    The two cross-pairings of the centred quadratic terms contribute
    (1/2) sum_ij Q_ij M Q_ij^T, since 2 * (1/2)^2 = 1/2.
    The spatial mean of the squared field is trace(M) / N.
    """
    level = 1
    h = mlmc_scope.H0 / 2**level
    drift, linear, quadratic = step_derivatives(h, use_milstein)
    drift = drift + np.einsum("abii->ab", quadratic) / 2
    moment = np.ones((mlmc_scope.N, mlmc_scope.N))
    for _ in range(round(mlmc_scope.T / h)):
        first = np.einsum("abi,bc,dci->ad", linear, moment, linear, optimize=True)
        second = np.einsum(
            "abij,bc,dcij->ad", quadratic, moment, quadratic, optimize=True
        )
        moment = drift @ moment @ drift.T + first + second / 2
    expected = mlmc_scope.multiplicative_means(use_milstein, [level])[0]
    tolerance = 1e-12 if jax.config.x64_enabled else 1e-5
    assert np.trace(moment) / mlmc_scope.N == pytest.approx(expected, rel=tolerance)
