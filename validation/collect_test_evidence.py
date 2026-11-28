"""Regenerate the 0.3 stepper evidence with the locked CPU float64 environment."""

import argparse
import os
import platform
import subprocess
from html import escape
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SECTION = "## 0.3 steppers"
TEST_FILES = (
    "test_contracts.py",
    "test_equation_physics.py",
    "test_kuramoto_sivashinsky.py",
    "test_complex_advection_diffusion.py",
    "test_exact_splitting.py",
    "test_round25_followups.py",
)
DIAGNOSTICS = {"test_split_coupled_order_diagnostic", "test_chaotic_ks_coupled_order"}


class Evidence:
    def __init__(self):
        self.rows = {}
        self.failed = False

    def pytest_runtest_logreport(self, report):
        if report.when != "call" and report.passed:
            return
        node = report.nodeid
        name = node.split("::", 1)[-1]
        status = "PASS" if report.passed else "FAIL"
        self.failed |= not report.passed
        if report.passed and name.split("[", 1)[0] in DIAGNOSTICS:
            status = "DIAGNOSTIC"
        lines = [line for line in report.capstdout.splitlines() if line.strip()]
        if not lines or not report.passed:
            outcome = f"{node} {report.outcome.upper()}"
            print(outcome)
            lines.append(outcome)
        printed = "<br>".join(
            escape(line, quote=False).replace("|", "&#124;") for line in lines
        )
        self.rows[node] = f"| `{name}` | {status} | {printed} | `{node}` |"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary", type=Path, default=ROOT / "docs" / "validation_summary.md"
    )
    summary = parser.parse_args().summary.resolve()
    notebook_section = summary.read_text(encoding="utf-8").split(f"\n{SECTION}\n", 1)[0]

    os.chdir(ROOT)
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["JAX_ENABLE_X64"] = "1"
    import jax
    import pytest

    if jax.default_backend() != "cpu" or not jax.config.jax_enable_x64:
        raise RuntimeError("The evidence requires CPU float64.")

    commit, tree = subprocess.check_output(
        ["git", "rev-parse", "HEAD", "HEAD:exponax_spde"], text=True
    ).splitlines()
    packages = ("jax", "jaxlib", "numpy", "exponax", "exponax-spde", "equinox")
    versions = ", ".join(f"{name} {version(name)}" for name in packages)
    evidence = Evidence()
    paths = [f"tests/test_stochastic/{name}" for name in TEST_FILES]
    result = pytest.main(
        ["-q", "--capture=fd", "-k", "not test_float32_contract", *paths],
        plugins=[evidence],
    )
    if evidence.rows:
        lines = [
            SECTION,
            "",
            f"Test commit `{commit}` · library tree `{tree}` · "
            f"Python {platform.python_version()}, {versions} · CPU float64.",
            "",
            "The table records the frozen test outcomes and their captured output. "
            "Tests without printed measurements show their pytest outcome. "
            "A diagnostic row passed its test and retains its diagnostic label.",
            "",
            "| Check | Verdict | Printed evidence | Pytest node id |",
            "| --- | --- | --- | --- |",
            *evidence.rows.values(),
            "",
        ]
        summary.write_text(
            notebook_section.rstrip() + "\n\n" + "\n".join(lines), encoding="utf-8"
        )
    return result or (pytest.ExitCode.TESTS_FAILED if evidence.failed else 0)


if __name__ == "__main__":
    raise SystemExit(main())
