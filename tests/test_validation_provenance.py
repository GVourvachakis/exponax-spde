"""Exercise the validation notebook's provenance cell without running solvers."""

import json
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import pytest

NOTEBOOK = Path("validation/validate_stochastic_allen_cahn.ipynb")
ROOT = Path(__file__).resolve().parents[1]
CELLS = json.loads((ROOT / NOTEBOOK).read_text(encoding="utf-8"))["cells"]
(SOURCE,) = (
    cell["source"]
    for cell in CELLS
    if "validation-provenance" in cell["metadata"].get("tags", [])
)
PROVENANCE = compile(
    "".join(SOURCE),
    f"{NOTEBOOK}::validation-provenance",
    "exec",
)


def git(checkout, *args):
    return subprocess.check_output(
        [
            "git",
            "-c",
            "user.name=Validation",
            "-c",
            "user.email=validation@example.com",
            "-c",
            "core.hooksPath=/dev/null",
            *args,
        ],
        cwd=checkout,
        text=True,
    ).strip()


@pytest.fixture
def checkout(tmp_path):
    repo = tmp_path / "checkout"
    repo.mkdir()
    git(repo, "init", "-q")
    library = repo / "exponax_spde" / "__init__.py"
    library.parent.mkdir()
    library.write_text("# checkout library\n", encoding="utf-8")
    notebook = repo / NOTEBOOK
    notebook.parent.mkdir()
    notebook.write_text("{}", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "test: add validation fixture")
    git(
        repo,
        "commit",
        "--allow-empty",
        "-qm",
        "test: exercise separate source revision",
    )
    return repo, library


def run_provenance(monkeypatch, working_dir, origin, *, strict):
    monkeypatch.chdir(working_dir)
    monkeypatch.delenv("EXPONAX_SPDE_PRESET", raising=False)
    monkeypatch.setenv("EXPONAX_VALIDATION_STRICT", "1" if strict else "0")
    monkeypatch.setitem(
        sys.modules, "exponax_spde", SimpleNamespace(__file__=str(origin))
    )
    scope = {}
    exec(PROVENANCE, scope)
    return scope["provenance"]


def test_strict_provenance_records_clean_checkout(checkout, monkeypatch):
    repo, library = checkout
    commit = git(repo, "rev-parse", "HEAD")
    tree = git(repo, "rev-parse", "HEAD:exponax_spde")
    source = git(repo, "rev-parse", "HEAD^")
    assert run_provenance(monkeypatch, repo / "validation", library, strict=True) == (
        f"Executed commit `{commit}` · executed library tree `{tree}` · "
        f"library clean · notebook source commit `{source}`"
    )


def test_strict_provenance_rejects_modified_library(checkout, monkeypatch):
    repo, library = checkout
    library.write_text("# modified library\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="library is modified"):
        run_provenance(monkeypatch, repo, library, strict=True)


def test_strict_provenance_rejects_modified_notebook(checkout, monkeypatch):
    repo, library = checkout
    (repo / NOTEBOOK).write_text('{"edited": true}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="notebook is modified"):
        run_provenance(monkeypatch, repo, library, strict=True)


def test_strict_provenance_rejects_installed_library(checkout, tmp_path, monkeypatch):
    repo, _ = checkout
    installed = tmp_path / "site-packages" / "exponax_spde" / "__init__.py"
    with pytest.raises(RuntimeError, match="requires the checkout library"):
        run_provenance(monkeypatch, repo, installed, strict=True)


def test_nonstrict_provenance_accepts_installed_library(tmp_path, monkeypatch):
    installed = tmp_path / "venv" / "site-packages" / "exponax_spde" / "__init__.py"

    def unexpected_git(*args, **kwargs):
        pytest.fail("The installed-wheel path tried to execute Git.")

    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setattr(subprocess, "check_output", unexpected_git)
    assert run_provenance(monkeypatch, tmp_path, installed, strict=False) == (
        f"installed exponax-spde {version('exponax-spde')} at {installed}; "
        "no git provenance; not release evidence"
    )
