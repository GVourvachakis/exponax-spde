"""Verdicts of the gate runner of #298 when a gate fails."""

import copy

import pytest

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
        return mlmc_scope.driver.MLMCResult(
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


def test_sampled_gate_passes_exact_answers():
    row = mlmc_scope.sample(Refusing(5, ""), "event", 1.0, 5, 0, 3)
    assert mlmc_scope.sample_verdict(row, 5)
