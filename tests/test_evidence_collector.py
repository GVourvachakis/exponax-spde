"""Guard the provenance of frozen numerical evidence."""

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
