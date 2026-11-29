"""Check notebook notation and run the reduced example without display or output."""

import json
import re
from pathlib import Path
from unicodedata import category

import pytest
from matplotlib.mathtext import MathTextParser

NOTEBOOK = (
    Path(__file__).resolve().parents[1] / "examples/cahn_hilliard_cook_nucleation.ipynb"
)
MATH = re.compile(r"(?<!\\)\$(.*?)(?<!\\)\$", flags=re.DOTALL)
BARE_MACRO = re.compile(
    r"(?<![\\A-Za-z])(mu|sigma|kappa|eta|pi|sqrt|exp|varepsilon|nu|gamma)(?![A-Za-z])"
)


def test_nucleation_notebook_math():
    parser = MathTextParser("path")
    for cell in json.loads(NOTEBOOK.read_text())["cells"]:
        if cell["cell_type"] != "markdown":
            continue
        text = "".join(cell["source"])
        assert all(category(c) != "Cc" or c in "\n\t" for c in text), cell["id"]
        assert BARE_MACRO.search(text) is None, cell["id"]
        expressions = MATH.findall(text)
        assert len(expressions) * 2 == text.count("$"), cell["id"]
        for expression in expressions:
            parser.parse("$" + expression + "$")


@pytest.mark.slow
def test_nucleation_notebook_headless(monkeypatch, tmp_path):
    monkeypatch.setenv("EXPONAX_SPDE_HEADLESS", "1")
    monkeypatch.setenv("EXPONAX_SPDE_NUCLEATION_PRESET", "smoke")
    monkeypatch.chdir(tmp_path)
    scope = {"__name__": "__main__"}
    for index, cell in enumerate(json.loads(NOTEBOOK.read_text())["cells"]):
        if cell["cell_type"] != "code":
            continue
        assert cell["execution_count"] is None and cell["outputs"] == []
        exec(
            compile(
                "".join(cell["source"]), f"{NOTEBOOK}::{cell.get('id', index)}", "exec"
            ),
            scope,
        )
    assert scope["PAPER"] is False and scope["SAVE_FIGURES"] is False
    assert scope["PRESET"] == "smoke"
    assert (scope["EXTENT"], scope["M"], scope["EPSILON"]) == (0.25, 128, 0.005)
    assert scope["NOISE_BASIS"] == "orthonormal"
    assert scope["WHITE_SIGMA"] == 0.025
    assert scope["largest_stable_h"] < scope["first_unstable_h"]
    assert not list(tmp_path.iterdir())
