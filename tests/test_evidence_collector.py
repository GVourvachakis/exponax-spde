"""Guard the provenance of frozen numerical evidence."""

import csv

import pytest

from validation import collect_test_evidence as collector


@pytest.mark.parametrize(
    ("installed", "local", "error"),
    [
        (
            "0.5.0",
            True,
            r"version 0\.5\.0 does not match pyproject\.toml version 0\.6\.0",
        ),
        ("0.6.0", False, "Validation requires the checkout library"),
    ],
)
def test_evidence_requires_the_checkout_installation(
    tmp_path, monkeypatch, installed, local, error
):
    work = tmp_path / "work"
    work.mkdir()
    (work / "pyproject.toml").write_text(
        '[project]\nversion = "0.6.0"\n', encoding="utf-8"
    )
    location = work if local else tmp_path / "site-packages"
    package_file = location / "exponax_spde" / "__init__.py"
    monkeypatch.setattr(collector, "version", lambda name: installed)

    with pytest.raises(RuntimeError, match=error):
        collector.verify_checkout_installation(work, package_file)


def test_evidence_collection_includes_coupled_amplitude_tests():
    assert "test_sh_gl_coupling.py" in collector.TEST_FILES


def test_rewrite_preserves_separately_collected_evidence(tmp_path):
    notebook = (collector.NOTEBOOK, "§1 fixture", "PASS", "Reference result", "")
    early_test = (
        collector.TESTS,
        "test_early",
        "PASS",
        "Original result",
        "test_a.py::test_early",
    )
    gallery = (
        collector.GALLERY,
        "Gallery fixture",
        "DIAGNOSTIC",
        "Output\nGallery provenance",
        "test_notebooks.py::test_example",
    )
    late_test = (
        collector.TESTS,
        "test_late",
        "PASS",
        "Appended result",
        "test_b.py::test_late",
    )
    ladder = (
        "Amplitude ladder",
        "Stage B round",
        "PASS",
        "Slope\nStage B provenance",
        "",
    )
    summary_path = tmp_path / "validation_summary.md"
    csv_path = tmp_path / "validation_evidence.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerows(
            (collector.FIELDS, notebook, early_test, gallery, late_test, ladder)
        )
    original = csv_path.read_bytes()

    collector.write_summary(
        summary_path,
        "Notebook provenance",
        "Test provenance",
        [notebook],
        [early_test, late_test],
    )

    assert csv_path.read_bytes() == original
    summary = summary_path.read_text(encoding="utf-8")
    assert "| Gallery smoke | 0 | 1 | 0 | 0 |" in summary
    assert "| Amplitude ladder | 1 | 0 | 0 | 0 |" in summary


@pytest.mark.parametrize("area", [collector.TESTS, collector.NOTEBOOK])
def test_rewrite_rejects_duplicate_refreshed_keys(tmp_path, area):
    summary = tmp_path / "validation_summary.md"
    summary.write_text("Existing summary\n", encoding="utf-8")
    evidence = tmp_path / "validation_evidence.csv"
    header = ",".join(collector.FIELDS).encode() + b"\n"
    evidence.write_bytes(header)
    if area == collector.TESTS:
        node = "test_a.py::test_duplicate"
        notebook_rows = []
        test_rows = [
            (area, "first name", "PASS", "First result", node),
            (area, "second name", "FAIL", "Second result", node),
        ]
    else:
        notebook_rows = [
            (area, "§1 duplicate", "PASS", "First result", ""),
            (area, "§1 duplicate", "FAIL", "Second result", ""),
        ]
        test_rows = []

    with pytest.raises(ValueError, match="Duplicate refreshed evidence key"):
        collector.write_summary(
            summary, "Notebook provenance", "Test provenance", notebook_rows, test_rows
        )

    assert evidence.read_bytes() == header
    assert summary.read_text(encoding="utf-8") == "Existing summary\n"
