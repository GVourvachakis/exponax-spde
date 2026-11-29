"""Check mathematical notation and exercise every notebook cell headlessly."""

import json
import re
from pathlib import Path
from unicodedata import category

import pytest
from matplotlib.mathtext import MathTextParser

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((*ROOT.glob("examples/*.ipynb"), *ROOT.glob("validation/*.ipynb")))
IDS = [str(path.relative_to(ROOT)) for path in NOTEBOOKS]
MATH = re.compile(r"(?<!\\)(\$\$?)(.*?)(?<!\\)\1", flags=re.DOTALL)
BARE_MACRO = re.compile(
    r"(?<![\\A-Za-z])(mu|sigma|kappa|eta|pi|sqrt|exp|varepsilon|nu|gamma)(?![A-Za-z])"
)


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=IDS)
def test_notebook_math(notebook):
    parser = MathTextParser("path")
    for cell in json.loads(notebook.read_text())["cells"]:
        if cell["cell_type"] != "markdown":
            continue
        text = "".join(cell["source"])
        where = f"{notebook.name} cell {cell['id']}"
        assert all(category(c) != "Cc" or c in "\n\t" for c in text), where
        assert BARE_MACRO.search(text) is None, where
        assert re.search(r"(?<!\\)\$", MATH.sub("", text)) is None, where
        for _, expression in MATH.findall(text):
            try:
                parser.parse("$" + " ".join(expression.split()) + "$")
            except ValueError as error:
                raise AssertionError(f"{where}: {expression}") from error


@pytest.mark.slow
@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=IDS)
def test_notebook_headless(notebook, monkeypatch, tmp_path):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setenv("EXPONAX_SPDE_HEADLESS", "1")
    monkeypatch.setenv("EXPONAX_SPDE_PRESET", "smoke")
    monkeypatch.setenv("EXPONAX_SPDE_NUCLEATION_PRESET", "smoke")
    monkeypatch.chdir(tmp_path)
    scope = {"__name__": "__main__"}
    for index, cell in enumerate(json.loads(notebook.read_text())["cells"]):
        if cell["cell_type"] != "code":
            continue
        assert cell["execution_count"] is None and cell["outputs"] == []
        exec(
            compile(
                "".join(cell["source"]), f"{notebook}::{cell.get('id', index)}", "exec"
            ),
            scope,
        )
    assert scope["PRESET"] == "smoke"
    if notebook.stem == "cahn_hilliard_cook_nucleation":
        assert scope["PAPER"] is False and scope["SAVE_FIGURES"] is False
        assert (scope["EXTENT"], scope["M"], scope["EPSILON"]) == (0.25, 128, 0.005)
        assert scope["NOISE_BASIS"] == "orthonormal"
        assert scope["WHITE_SIGMA"] == 0.025
        assert scope["largest_stable_h"] < scope["first_unstable_h"]
    assert not list(tmp_path.iterdir())
