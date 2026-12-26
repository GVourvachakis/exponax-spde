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
    r"(?:alpha|beta|gamma|delta|epsilon|zeta|eta|theta|iota|kappa|lambda|mu|nu|xi|"
    r"omicron|pi|rho|sigma|tau|upsilon|phi|chi|psi|omega|"
    r"varepsilon|vartheta|varkappa|varpi|varrho|varsigma|varphi|"
    r"tilde|hat|bar|frac|sqrt|partial|nabla|int|sum|prod|cdot|times|exp|log|"
    r"mathrm|operatorname|leq|geq|infty|langle|rangle)(?![A-Za-z])",
    re.IGNORECASE,
)
LATEX_COMMAND = re.compile(r"\\text\s*\{(?:\\.|[^\\}])*\}|\\[A-Za-z]+")


def check_notebook_markdown(text, where):
    assert all(category(c) != "Cc" or c == "\n" for c in text), where
    assert re.search(r"(?<!\\)\$", MATH.sub("", text)) is None, where
    parser = MathTextParser("path")
    for _, expression in MATH.findall(text):
        missing = BARE_MACRO.search(LATEX_COMMAND.sub(" ", expression))
        assert missing is None, f"{where}: bare LaTeX command in {expression}"
        try:
            parser.parse("$" + " ".join(expression.split()) + "$")
        except ValueError as error:
            raise AssertionError(f"{where}: {expression}") from error


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=IDS)
def test_notebook_math(notebook):
    for cell in json.loads(notebook.read_text())["cells"]:
        if cell["cell_type"] != "markdown":
            continue
        text = "".join(cell["source"])
        where = f"{notebook.name} cell {cell['id']}"
        check_notebook_markdown(text, where)


def test_notebook_math_rejects_lost_escapes():
    for invalid in ("$x\tilde$", "$L_kDelta$", "$phi$", "$xalpha_1$", "$a frac b$"):
        with pytest.raises(AssertionError):
            check_notebook_markdown(invalid, "example")
    check_notebook_markdown(r"Log notes: $L_k\Delta x+\text{log gamma}$", "example")


def test_math_uses_macros_that_github_renders():
    pages = [*ROOT.glob("*.md"), *(ROOT / "exponax_spde").rglob("*.py"), *NOTEBOOKS]
    for folder in ("docs", "validation"):
        pages += (ROOT / folder).rglob("*.md")
    for page in pages:
        text = page.read_text(encoding="utf-8").replace(r"`\operatorname`", "")
        assert r"\operatorname" not in text, f"{page.name}: use \\mathrm"
    for page in (ROOT / "validation" / "preregistrations").glob("*.md"):
        text = page.read_text(encoding="utf-8")
        # GitHub's protected inline maths also has closing dollar signs.
        text = re.sub(r"```.*?```|\$`[^`\n]+`\$|`[^`\n]+`", "", text, flags=re.DOTALL)
        assert "$$" not in text, f"{page.name}: use a math code block"
        for _, expression in MATH.findall(text):
            lost = re.search(r"\\[^A-Za-z]", expression)
            assert lost is None, f"{page.name}: GitHub alters {expression}"


@pytest.mark.parametrize(
    "page",
    sorted((ROOT / "docs").rglob("*.md")),
    ids=lambda p: str(p.relative_to(ROOT)),
)
def test_documentation_math(page):
    text = re.sub(r"```.*?```|`[^`\n]+`", "", page.read_text(), flags=re.DOTALL)
    for _, expression in MATH.findall(text):
        missing = BARE_MACRO.search(LATEX_COMMAND.sub(" ", expression))
        assert missing is None, f"{page.name}: bare LaTeX command in {expression}"
    lines = text.splitlines()
    opening = True
    for i, line in enumerate(lines):
        if line.strip() == "$$":
            neighbour = i - 1 if opening else i + 1
            assert not (0 <= neighbour < len(lines) and lines[neighbour].strip()), (
                f"{page.name}:{i + 1}: leave a blank line around display maths"
            )
            opening = not opening
    assert opening, f"{page.name}: unclosed display maths"


@pytest.mark.slow
@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=IDS)
def test_notebook_headless(notebook, monkeypatch, tmp_path):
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
