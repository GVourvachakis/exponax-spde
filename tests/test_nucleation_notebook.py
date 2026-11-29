"""Run the complete reduced nucleation notebook without displays or file outputs."""

import json
from pathlib import Path

import pytest


@pytest.mark.slow
def test_nucleation_notebook_headless(monkeypatch):
    monkeypatch.setenv("EXPONAX_SPDE_HEADLESS", "1")
    path = (
        Path(__file__).resolve().parents[1]
        / "examples/cahn_hilliard_cook_nucleation.ipynb"
    )
    notebook = json.loads(path.read_text())
    scope = {"__name__": "__main__"}
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        assert cell["execution_count"] is None and cell["outputs"] == []
        exec(
            compile(
                "".join(cell["source"]), f"{path}::{cell.get('id', index)}", "exec"
            ),
            scope,
        )
    assert scope["PAPER"] is False
    assert len(scope["mode_results"]) == 3
    assert all(row[-1] == "PASS" for row in scope["mode_results"])
    assert scope["largest_stable_h"] is not None
