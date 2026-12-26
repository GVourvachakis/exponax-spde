"""Regenerate the frozen-test evidence with the locked CPU float64 environment."""

import argparse
import csv
import json
import os
import platform
import re
import subprocess
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[1]
TEST_FILES = (
    "test_contracts.py",
    "test_equation_physics.py",
    "test_kuramoto_sivashinsky.py",
    "test_complex_advection_diffusion.py",
    "test_complex_etdrk.py",
    "test_complex_etdrk_space_time.py",
    "test_exact_splitting.py",
    "test_ks_and_allen_cahn_splitting.py",
    "test_noise_spectra.py",
    "test_stochastic_vorticity.py",
    "test_fourth_order_equations.py",
    "test_reflection_symmetry.py",
    "test_reflection_followups.py",
    "test_energy_functionals.py",
    "test_bounded.py",
    "test_bounded_convergence.py",
    "test_vector_burgers.py",
    "test_independent_order.py",
    "test_reaction_diffusion.py",
    "test_wagner_platen_order.py",
    "test_galilean_reference.py",
    "test_directional_modes.py",
    "test_taylor_correction.py",
    "test_taylor_order.py",
    "test_additive_amplitudes.py",
    "test_taylor_extension.py",
    "test_exact_multiplicative_reference.py",
    "test_multiplicative_wagner_platen.py",
    "test_multiplicative_erkm.py",
    "test_gaussian_laws.py",
    "test_increment_trace.py",
    "test_gaussian_mixing.py",
    "test_burgers_stationary_bias.py",
    "test_allen_cahn_gibbs.py",
    "test_gibbs_families.py",
    "test_mlmc.py",
    "test_adaptive.py",
    "test_adaptive_gather.py",
    "test_adaptive_direct.py",
    "test_allen_cahn_norm_taming.py",
    "test_generic_linear.py",
    "test_generic_polynomial.py",
    "test_cole_hopf.py",
    "test_reaction_diffusion_system.py",
    "test_brusselator.py",
    "test_reaction_diffusion_lie.py",
    "test_reaction_diffusion_multiplicative.py",
    "test_reaction_diffusion_milstein.py",
    "test_cole_hopf_spatial_noise.py",
    "test_real_ginzburg_landau.py",
    "test_block_linear.py",
    "test_complex_ginzburg_landau.py",
    "test_newell_whitehead_segel.py",
    "test_wick.py",
    "test_oregonator.py",
    "test_stochastic_wave.py",
    "test_korteweg_de_vries.py",
    "test_quasi_geostrophic.py",
    "test_oregonator_light.py",
    "test_sh_gl_coupling.py",
)
DIAGNOSTICS = {
    "test_stock_cnoidal_time_diagnostic",
    "test_stock_cnoidal_space_diagnostic",
    "test_stock_kdv_order_diagnostic",
    "test_wave_refinement_diagnostic",
    "test_oregonator_hopf_reduction_diagnostic",
    "test_oregonator_pulse_speed_diagnostic",
    "test_lattice_growth_diagnostic",
    "test_nonlinear_wick_comparison_diagnostic",
    "test_cgl_finite_box_diagnostic",
    "test_swift_hohenberg_linear_consistency_diagnostic",
    "test_swift_hohenberg_envelope_diagnostic",
    "test_cole_hopf_three_way_diagnostic",
    "test_direct_geometric_control",
    "test_direct_historical_output_normalisation",
    "test_mlmc_geometric_variance_decay",
    "test_split_coupled_order_diagnostic",
    "test_chaotic_ks_coupled_order",
    "test_navier_stokes_enstrophy_and_energy_budget_diagnostic",
    "test_conditional_ito_energy_budget",
    "test_bounded_conditional_ito_budget",
    "test_additive_wagner_platen_order[B128]",
    "test_taylor_spatial_resolution_diagnostic",
    "test_taylor_smooth_noise_diagnostic",
    "test_multiplicative_ewp_spatial_cubic_diagnostic",
    "test_erkm15_cubic_diagnostic",
    "test_increment_trace_diagnostic",
    "test_burgers_coupled_bias_and_symmetry",
    "test_convex_gibbs_invariant_law[32]",
    "test_gibbs_historical_pair_diagnostic",
    "test_gibbs_coupled_bias_diagnostic",
    "test_polynomial_coupled_strong_diagnostic",
    "test_grayscott_coupled_refinement_diagnostic",
    "test_brusselator_continuum_ladder_diagnostic",
    "test_brusselator_nonlinear_spectrum_diagnostic",
    "test_additive_lie_coupled_refinement_diagnostic",
    "test_notebook_headless",
}


SECTION = "## Frozen test evidence"
VERDICTS = ("PASS", "DIAGNOSTIC", "INCONCLUSIVE", "FAIL")
FIELDS = ("Area", "Check", "Verdict", "Evidence", "Pytest node id")
NOTEBOOK = "Allen–Cahn notebook"
TESTS = "Frozen tests"
GALLERY = "Gallery smoke"
PRESERVED_AREAS = (
    GALLERY,
    "Amplitude ladder",
    "Oregonator light calibration",
    "Oregonator light studies",
    "Oregonator split",
    "Korteweg–de Vries study",
    "β-plane study",
    "Ostrovsky study",
    "Water-wave helpers",
    "Preconditioned sampler",
    "MLMC bias and coverage",
)
GROUP_NAMES = {
    "1": "Deterministic parity",
    "2": "Stationary spectrum in 1-D",
    "3": "Stationary spectrum in 2-D",
    "4": "Noise colour",
    "5": "Conditional kick laws",
    "8": "Radial power spectrum",
    "10": "Additive strong order",
    "11": "Multiplicative strong orders",
    "12": "Nonlinear weak Richardson comparison",
    "13": "Hybrid SSA–SPDE scaffold",
}


def notebook_evidence(summary):
    text = summary.read_text(encoding="utf-8")
    provenance = next(
        (
            line.strip()
            for line in text.splitlines()
            if line.lstrip().startswith("Executed commit ")
        ),
        None,
    )
    if provenance is None:
        raise ValueError("Rerun the notebook with EXPONAX_VALIDATION_STRICT=1.")
    # Accept the raw notebook summary and the collapsed site version.
    rows = []
    for line in text.partition(SECTION)[0].splitlines():
        cells = line.strip().removeprefix("| ").removesuffix(" |").split(" | ")
        if len(cells) == 3 and cells[1] in VERDICTS:
            rows.append((NOTEBOOK, *cells, ""))
    if not rows:
        raise ValueError(f"No Allen–Cahn verdicts in {summary}")
    return provenance, rows


def markdown_table(header, rows):
    def row(cells):
        return (
            "| " + " | ".join(str(cell).replace("|", "&#124;") for cell in cells) + " |"
        )

    return [row(header), row(["---"] * len(header)), *(row(cells) for cells in rows)]


def _evidence_key(row):
    area, check, _, _, node = row
    return area, node or check


def _ordered_evidence(csv_path, refreshed_rows):
    """Refresh existing check slots and retain separately collected rows."""
    remaining = {}
    for row in refreshed_rows:
        key = _evidence_key(row)
        if key in remaining:
            raise ValueError(f"Duplicate refreshed evidence key {key!r}.")
        remaining[key] = row
    if csv_path.is_file():
        with csv_path.open(encoding="utf-8", newline="") as stream:
            existing = csv.reader(stream)
            next(existing, None)
            for row in existing:
                if not row:
                    continue
                if row[0] in PRESERVED_AREAS:
                    yield row
                elif (
                    replacement := remaining.pop(_evidence_key(row), None)
                ) is not None:
                    yield replacement
    yield from remaining.values()


def write_summary(
    summary, notebook_provenance, test_provenance, notebook_rows, test_rows
):
    csv_path = summary.with_name("validation_evidence.csv")
    evidence = list(_ordered_evidence(csv_path, [*notebook_rows, *test_rows]))
    by_area = defaultdict(Counter)
    by_module = defaultdict(Counter)
    by_section = defaultdict(list)
    mlmc_m1 = {}
    for area, name, verdict, value, node in evidence:
        by_area[area][verdict] += 1
        if area == "MLMC bias and coverage":
            mlmc_m1[name] = verdict
        if area == TESTS:
            by_module[Path(node.split("::", 1)[0]).stem][verdict] += 1
        elif area == NOTEBOOK:
            match = re.match(r"§(\d+)", name)
            section = match[1] if match else "Schemes"
            if match:
                section = f"§{section} · {GROUP_NAMES.get(section, 'Notebook checks')}"
            by_section[section].append((name, verdict, value))

    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(evidence)

    def counts(groups):
        return [
            (name, *(values[v] for v in VERDICTS)) for name, values in groups.items()
        ]

    lines = [
        "# Validation summary",
        "",
        "[Download evidence (CSV)](validation_evidence.csv).",
        "",
        *markdown_table(("Area", *VERDICTS), counts(by_area)),
        "",
        "**PASS** meets the gate. **DIAGNOSTIC** is descriptive. "
        "**INCONCLUSIVE** means unresolved. "
        "**FAIL** misses the gate.",
        "",
        "## How order claims are judged",
        "",
        "Strong orders use path RMS. Mean absolute errors can lower slopes.",
        "",
        '??? info "Acceptance rule"',
        "",
        *(
            [
                "    Archived Korteweg–de Vries FAIL: stock real-part weights "
                "before stochastic sampling. The corrected drift passed.",
                "",
            ]
            if by_area.get("Korteweg–de Vries study", {}).get("FAIL")
            else []
        ),
        *(
            [
                "    Archived β-plane FAIL: sampled enstrophy before the exact "
                "covariance gate and single confirmatory pass.",
                "",
            ]
            if by_area.get("β-plane study", {}).get("FAIL")
            else []
        ),
        *(
            [
                "    Archived Ostrovsky O3 FAIL: superseded by the PASS with more "
                "accurate references.",
                "",
            ]
            if by_area.get("Ostrovsky study", {}).get("FAIL")
            else []
        ),
        *(
            [
                "    Archived MLMC M1 FAIL: superseded by M1 · Corrected "
                "deterministic reference and bias rule (PASS)."
                if mlmc_m1.get("M1 · Corrected deterministic reference and bias rule")
                == "PASS"
                else "    Archived MLMC M1 FAIL: fixture C reference before sampling.",
                "",
            ]
            if mlmc_m1.get("M1 · Deterministic reference and bias rule") == "FAIL"
            else []
        ),
        "    Bootstrap resampling preserves shared paths. "
        "[Higham (2001)](https://doi.org/10.1137/S0036144500378302) and "
        "[Giles (2008)](https://doi.org/10.1287/opre.1070.0496) "
        "cover discretisation. "
        "[physverify 0.10](https://github.com/rcgiri-physics/physverify/issues/120) "
        "cross-checks coupled references at independent levels.",
        "",
        "    An opt-in option may merge with only **DIAGNOSTIC** stochastic-order "
        "evidence if defaults and all 86 fingerprints are unchanged, the exact "
        "implementation and exact-limit gates pass, a deterministic order gate "
        "against a closed form passes, and the documentation states that no "
        "theorem gives the option's stochastic rate.",
        "",
        "    Upstream bit-parity contracts, including the zero-noise contract in "
        "AGENTS.md, deliberately call the same upstream code and add an exact "
        "zero or bypass the noise. Keep these checks bitwise.",
        "",
        "    New comparisons of independently assembled computations use a "
        "pre-registered round-off bound. Existing exact comparisons of distinct "
        "implementations are grandfathered while they pass. If one fails after "
        "a dependency or compiler change, use its pre-registered fallback from "
        "the [exact-gate audit](https://github.com/GVourvachakis/exponax-spde/"
        "blob/main/validation/exact_gate_audit.csv) and record the old miss as "
        "**DIAGNOSTIC** `FAIL, specification error`, not a regression. "
        "The fallback itself must pass.",
        "",
        "    At equal path count and confidence, coupling narrowed additive Allen–Cahn "
        "intervals roughly 3×. Other intervals changed little. "
        "[Three order rows](validation_evidence.csv)",
        "",
        "## Allen–Cahn notebook",
        "",
        "[Methods and reproducible code]"
        "(validation/validate_stochastic_allen_cahn.ipynb).",
        "",
        "§ numbers identify notebook sections with numerical checks.",
        "",
        '??? info "Notebook provenance"',
        "",
        f"    {notebook_provenance}",
        "",
    ]
    for section, rows in by_section.items():
        lines.extend(
            (
                f'??? example "{section}"',
                "",
                *(
                    f"    {line}"
                    for line in markdown_table(("Check", "Verdict", "Evidence"), rows)
                ),
                "",
            )
        )
    lines.extend(
        (
            SECTION,
            "",
            '??? info "Test provenance"',
            "",
            f"    {test_provenance}",
            "",
            '??? example "Frozen tests by module"',
            "",
            *(
                f"    {line}"
                for line in markdown_table(("Module", *VERDICTS), counts(by_module))
            ),
            "",
            "Dashes mark empty output.",
            "",
        )
    )
    summary.write_text("\n".join(lines), encoding="utf-8")


class Evidence:
    def __init__(self):
        self.rows = {}
        self.failed = False

    def pytest_runtest_logreport(self, report):
        if report.nodeid.endswith(
            "test_complex_etdrk.py::test_upstream_etdrk4_order_canary"
        ):
            return
        if report.when != "call" and report.passed:
            return
        node = report.nodeid
        name = node.split("::", 1)[-1]
        diagnostic = name in DIAGNOSTICS or name.split("[", 1)[0] in DIAGNOSTICS
        passed = report.passed or (diagnostic and getattr(report, "wasxfail", None))
        status = (
            "DIAGNOSTIC" if passed and diagnostic else ("PASS" if passed else "FAIL")
        )
        self.failed |= not passed
        lines = [line for line in report.capstdout.splitlines() if line.strip()]
        name = re.sub(
            r"\\u([0-9a-fA-F]{4})", lambda match: chr(int(match[1], 16)), name
        )
        self.rows[node] = (TESTS, name, status, "\n".join(lines) or "—", node)


def append_gallery_smoke(summary, rows, provenance):
    csv_path = summary.with_name("validation_evidence.csv")
    with csv_path.open(encoding="utf-8", newline="") as stream:
        existing = list(csv.reader(stream))
    ids = {row[-1] for row in existing}
    if not rows or any(row[-1] in ids or row[2] != "DIAGNOSTIC" for row in rows):
        raise ValueError("Gallery smoke append needs new, successful diagnostic rows.")
    text = summary.read_text(encoding="utf-8")
    count = sum(row[0] == GALLERY for row in existing) + len(rows)
    entry = f"| {GALLERY} | 0 | {count} | 0 | 0 |"
    pattern = rf"^\| {GALLERY} \|.*$"
    if re.search(pattern, text, flags=re.M):
        text = re.sub(pattern, entry, text, count=1, flags=re.M)
    else:
        text = re.sub(
            r"^(\| Frozen tests \|.*)$", rf"\1\n{entry}", text, count=1, flags=re.M
        )
    with csv_path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        for _, name, verdict, value, node in rows:
            writer.writerow((GALLERY, name, verdict, f"{value}\n{provenance}", node))
    summary.write_text(text, encoding="utf-8")


def verify_checkout_installation(root, package_file):
    """Reject an import or installed version from a different checkout."""
    origin = Path(package_file).resolve().parent
    if origin != root.resolve() / "exponax_spde":
        raise RuntimeError(f"Validation requires the checkout library: {origin}")

    with (root / "pyproject.toml").open("rb") as stream:
        expected = tomllib.load(stream)["project"]["version"]
    installed = version("exponax-spde")
    if installed != expected:
        raise RuntimeError(
            f"Installed exponax-spde version {installed} does not match "
            f"pyproject.toml version {expected}. "
            "Reinstall the checkout in development mode."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary", type=Path, default=ROOT / "docs" / "validation_summary.md"
    )
    parser.add_argument(
        "--append-notebooks",
        nargs="+",
        metavar="PATH",
        help="Append gallery smoke diagnostics without rerunning frozen tests.",
    )
    args = parser.parse_args()
    summary = args.summary.resolve()
    os.environ["EXPONAX_VALIDATION_STRICT"] = "1"
    os.chdir(ROOT)
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "exponax_spde"], text=True
    )
    if status:
        raise RuntimeError(f"The validation library is modified:\n{status}")
    commit, tree = subprocess.check_output(
        ["git", "rev-parse", "HEAD", "HEAD:exponax_spde"], text=True
    ).splitlines()

    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["JAX_ENABLE_X64"] = "1"
    import jax
    import pytest

    import exponax_spde

    verify_checkout_installation(ROOT, exponax_spde.__file__)
    if jax.default_backend() != "cpu" or not jax.config.jax_enable_x64:
        raise RuntimeError("The evidence requires CPU float64.")

    packages = (
        "jax",
        "jaxlib",
        "numpy",
        "exponax",
        "exponax-spde",
        "equinox",
        "physverify",
    )
    versions = ", ".join(f"{name} {version(name)}" for name in packages)
    provenance = (
        f"Executed commit `{commit}` · executed library tree `{tree}` · "
        f"library clean · Python {platform.python_version()}, {versions} · "
        "CPU, x64 enabled."
    )
    evidence = Evidence()
    if args.append_notebooks:
        paths = {
            p.relative_to(ROOT).as_posix() for p in (ROOT / "examples").glob("*.ipynb")
        }
        if not set(args.append_notebooks) <= paths:
            raise ValueError("Use source paths of notebooks under examples/.")
        for name in args.append_notebooks:
            blob = subprocess.check_output(["git", "show", f"HEAD:{name}"])
            if json.loads(blob) != json.loads((ROOT / name).read_bytes()):
                raise ValueError(
                    f"{name}: smoke provenance requires the committed source"
                )
        nodes = [
            f"tests/test_notebooks.py::test_notebook_headless[{name}]"
            for name in dict.fromkeys(args.append_notebooks)
        ]
        result = pytest.main(["-q", "--capture=fd", *nodes], plugins=[evidence])
        if not result and not evidence.failed and evidence.rows.keys() == set(nodes):
            append_gallery_smoke(summary, list(evidence.rows.values()), provenance)
        elif not result:
            return pytest.ExitCode.TESTS_FAILED
    else:
        notebook_provenance, notebook_rows = notebook_evidence(summary)
        paths = [f"tests/test_stochastic/{name}" for name in TEST_FILES]
        result = pytest.main(
            ["-q", "--capture=fd", "-k", "not test_float32_contract", *paths],
            plugins=[evidence],
        )
        if evidence.rows:
            write_summary(
                summary,
                notebook_provenance,
                provenance,
                notebook_rows,
                list(evidence.rows.values()),
            )
    return result or (pytest.ExitCode.TESTS_FAILED if evidence.failed else 0)


if __name__ == "__main__":
    raise SystemExit(main())
