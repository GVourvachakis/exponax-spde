"""Check the link rewrite used for the published package description."""

import re
import runpy
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]
rewrite = runpy.run_path(str(ROOT / ".github/scripts/absolutize_readme.py"))["rewrite"]
REF = "abc0123456" * 4


def test_release_rewrites_relative_image_and_doc_links():
    input_markdown = (
        "![Preview](docs/imgs/step.gif)\n"
        '<img src="docs/imgs/logo.svg">\n'
        "[Guide](./docs/noise_model.md#additive-migration)\n"
        "[Notebook](validation/example.ipynb)\n"
    )
    raw = f"https://raw.githubusercontent.com/GVourvachakis/exponax-spde/{REF}"
    blob = f"https://github.com/GVourvachakis/exponax-spde/blob/{REF}"
    assert rewrite(input_markdown, REF) == (
        f"![Preview]({raw}/docs/imgs/step.gif)\n"
        f'<img src="{raw}/docs/imgs/logo.svg">\n'
        f"[Guide]({blob}/docs/noise_model.md#additive-migration)\n"
        f"[Notebook]({blob}/validation/example.ipynb)\n"
    )


def test_release_preserves_absolute_urls_anchors_and_code():
    input_markdown = (
        "[Project](https://example.org/docs/location.md)\n"
        "[Quick start](#quickstart)\n"
        '<a href="#quickstart">Quick start</a>\n'
        "```markdown\n[Example](docs/example.md)\n```\n"
    )
    assert rewrite(input_markdown, REF) == input_markdown


def test_release_preserves_absolute_badge_links():
    badge = (
        '<a href="https://github.com/GVourvachakis/exponax-spde/actions/workflows/ci.yml">'
        '<img src="https://img.shields.io/github/actions/workflow/status/'
        'GVourvachakis/exponax-spde/ci.yml?branch=main&amp;label=tests"></a>\n'
        "[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24628654-blue)]"
        "(https://doi.org/10.5281/zenodo.24628654)\n"
    )
    assert rewrite(badge, REF) == badge


def test_release_rewrite_is_idempotent():
    once = rewrite("[Guide](docs/noise_model.md)", REF)
    assert rewrite(once, REF) == once


def test_readme_avoids_main_file_links():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert not re.search(
        r"github\.com/GVourvachakis/exponax-spde/(blob|tree)/main\b",
        readme,
        re.IGNORECASE,
    )


def test_release_pins_readme_repository_file_links():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    links = re.compile(
        r"""(?:\]\(|^\[[^\]\n]+\]:[ \t]*|\b(?:href|src)=["'])<?([^\s)"'<>]+)""",
        re.MULTILINE,
    )
    targets = set()
    for source, pinned in zip(
        links.findall(readme), links.findall(rewrite(readme, REF)), strict=True
    ):
        url = urlsplit(source)
        path = (ROOT / unquote(url.path)).resolve()
        if (
            url.scheme
            or url.netloc
            or not path.is_relative_to(ROOT)
            or not path.is_file()
        ):
            assert pinned == source
            continue
        local = path.relative_to(ROOT).as_posix()
        targets.add(local)
        rewritten = urlsplit(pinned)
        assert rewritten.scheme == "https"
        assert (rewritten.netloc, unquote(rewritten.path)) in {
            ("github.com", f"/GVourvachakis/exponax-spde/blob/{REF}/{local}"),
            ("raw.githubusercontent.com", f"/GVourvachakis/exponax-spde/{REF}/{local}"),
        }
        assert (rewritten.query, rewritten.fragment) == (url.query, url.fragment)
    assert {"CHANGELOG.md", "CONTRIBUTING.md", "SECURITY.md", "LICENSE.txt"} <= targets


def test_readme_citation_versions_match_project():
    project = (ROOT / "pyproject.toml").read_text()
    current = re.search(r'^version = "([^"]+)"$', project, re.MULTILINE)[1]
    readme = (ROOT / "README.md").read_text()
    for citation in re.findall(r"```bibtex\n(.*?)```", readme, re.DOTALL):
        versions = re.findall(
            r'^\s*version\s*=\s*(\{[^}]+\}|"[^"]+"|[^,\s]+)', citation, re.M | re.I
        )
        assert all(version.strip('{}"') == current for version in versions)


def test_public_descriptions_agree():
    """PyPI, Zenodo and the site each take their text from one of these files."""
    project, readme, index, citation, site = (
        (ROOT / name).read_text(encoding="utf-8")
        for name in (
            "pyproject.toml",
            "README.md",
            "docs/index.md",
            "CITATION.cff",
            "mkdocs.yml",
        )
    )
    version, summary = (
        re.search(rf'^{field} = "(.+)"$', project, re.MULTILINE)[1]
        for field in ("version", "description")
    )
    base, candidate, _ = version.partition("rc")
    released = re.search(r'^version: "(.+)"$', citation, re.MULTILINE)[1]
    assert candidate or released == base
    for page in (readme, index):
        assert f"Install the {released} release from PyPI." in page
    latest = re.search(r"^## New in (.+)$", readme, re.MULTILINE)[1]
    assert latest == (f"{base} (unreleased)" if candidate else base)
    assert f"site_description: {summary}\n" in site
    if not candidate:
        # Pages that only the development site has must not outlive a candidate.
        assert "/exponax-spde/dev/" not in readme
        table = readme.split("## Equations")[1].split("\n## ")[0]
        rows = [
            line.split("|")[1].strip()
            for line in table.splitlines()
            if line.startswith("|")
        ]
        descriptions = [label.split(" (")[0] for label in rows[2:]]

        def model_names(descriptions):
            return {
                re.sub(
                    r"^(?:Scalar|Vector) | (?:amplitudes|convection|flow|vorticity)$",
                    "",
                    name,
                )
                for label in descriptions
                for name in re.split(r", |; | and ", label)
            }

        names = model_names(descriptions)
        assert names
        model_table = index.split("## Choose a model")[1].split("\n\nSee the ")[0]
        site_rows = [
            line.split("|")[2].strip()
            for line in model_table.splitlines()
            if line.startswith("|")
        ]
        site_names = {name.casefold() for name in model_names(site_rows[2:])}
        # The landing page groups fast and slow linear waves, and uses
        # “vorticity” to cover Navier–Stokes and the forced Kolmogorov case.
        for group, equations in {
            "waves": {"wave", "klein–gordon"},
            "vorticity": {"navier–stokes", "kolmogorov"},
        }.items():
            if group in site_names:
                site_names.remove(group)
                site_names.update(equations)
        # These experimental choices are on the detailed reference pages.
        expected = {name.casefold() for name in names} - {
            "fisher–kpp",
            "oregonator",
            "ginzburg–landau",
        }
        missing_from_site = expected - site_names
        assert not missing_from_site, (
            f"Missing from site model table: {sorted(missing_from_site)}"
        )

        abstract_lines = re.search(
            r"^abstract: >-\n((?: +[^\n]*\n)+)", citation, re.MULTILINE
        )[1]
        abstract = " ".join(abstract_lines.split())
        # Zenodo copies the abstract when a release is published.
        minor, patch = base.rsplit(".", 1)
        named_version = minor if patch == "0" else base
        required_versions = (
            ("0.7", named_version) if base == "0.8.0" else (named_version,)
        )
        for required_version in required_versions:
            assert f"version {required_version}:" in abstract, (
                f"Abstract lacks “version {required_version}:”"
            )
        missing = {
            name
            for name in names
            if re.search(
                rf"(?<![\w–-]){re.escape(name)}(?![\w-])", abstract, re.IGNORECASE
            )
            is None
        }
        assert not missing, f"Missing from citation abstract: {sorted(missing)}"


@pytest.mark.parametrize(
    ("tag", "heading", "expected"),
    [
        ("v0.5.0rc1", "[0.5.0] - Unreleased", True),
        ("v0.5.0rc1", "[0.5.0] - 2026-12-05", False),
        ("v0.5.0", "[0.5.0] - 2026-12-05", True),
    ],
)
def test_release_renderer_accepts_unreleased_candidate_notes(
    tmp_path, monkeypatch, tag, heading, expected
):
    note = "A change from the matching notes."
    (tmp_path / "CHANGELOG.md").write_text(f"## {heading}\n\n- {note}\n")
    (tmp_path / "SECURITY.md").write_text(
        (ROOT / "SECURITY.md").read_text(encoding="utf-8"), encoding="utf-8"
    )
    monkeypatch.setenv("GITHUB_REF_NAME", tag)
    monkeypatch.setenv("GITHUB_SHA", REF)
    rendered = subprocess.run(
        [sys.executable, str(ROOT / ".github/scripts/render_release_notes.py")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    if expected:
        assert rendered.returncode == 0
        assert note in rendered.stdout
        assert f"pip install exponax-spde=={tag[1:]}" in rendered.stdout
    else:
        assert rendered.returncode != 0
        assert "needs a populated CHANGELOG section" in rendered.stderr
