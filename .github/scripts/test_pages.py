"""Test published source selection, timed execution and the composed URL contract."""

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pages_release
import pytest
import yaml
from build_docs import FULL_SECONDS, execution_limit, render_citation, run_with_budget
from pages_site import (
    BASELINE_PATH,
    DEV,
    MARKER,
    ROOT,
    VALIDATION_PAGE,
    VALIDATION_REPORT_ID,
    Page,
    check_http,
    check_inventory,
    check_routes,
    compose,
    inventory,
)
from pages_site import main as compose_site
from pages_timing import main as report_timings
from pages_timing import timing_summary


def test_generated_citation_follows_cff(tmp_path):
    root = Path(__file__).resolve().parents[2]
    path = root / "CITATION.cff"
    metadata = yaml.safe_load(path.read_text(encoding="utf-8"))
    version = metadata["version"]
    current = render_citation(path)
    assert f"version {version}." in current
    assert f"version = {{{version}}}" in current
    assert "https://doi.org/10.5281/zenodo.24628654" in current
    fixture = tmp_path / "CITATION.cff"
    fixture.write_text(yaml.safe_dump({**metadata, "version": "9.8.7"}))
    changed = render_citation(fixture)
    assert "version 9.8.7." in changed
    assert "version = {9.8.7}" in changed
    assert f"version {version}." not in changed


def test_citation_abstract_describes_the_current_minor_release():
    """Zenodo copies the abstract into the record of each release."""
    path = Path(__file__).resolve().parents[2] / "CITATION.cff"
    metadata = yaml.safe_load(path.read_text(encoding="utf-8"))
    minor = metadata["version"].rpartition(".")[0]
    assert metadata["abstract"].count("New in version") == 1
    assert f"New in version {minor}: " in metadata["abstract"]


def missing_status_guards(jobs):
    def needs(job):
        value = job.get("needs", [])
        return [value] if isinstance(value, str) else value

    missing = []
    for name, job in jobs.items():
        # A skip propagates through the entire chain, even through a guarded job.
        pending = list(needs(job))
        visited = set()
        while pending:
            parent = pending.pop()
            if parent not in visited:
                visited.add(parent)
                pending.extend(needs(jobs[parent]))
        condition = re.sub(r"'[^']*'", "", str(job.get("if", "")))
        if any("if" in jobs[parent] for parent in visited) and not re.search(
            r"\b(?:always|cancelled|failure)\s*\(", condition
        ):
            missing.append(name)
    return missing


def test_documentation_jobs_handle_upstream_skips():
    path = Path(__file__).resolve().parents[1] / "workflows" / "docs.yml"
    jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]
    assert missing_status_guards(jobs) == []


@pytest.mark.parametrize("name", ["development", "build", "deploy"])
@pytest.mark.parametrize(
    "guard", [None, "github.event_name != 'pull_request'", "success()"]
)
def test_dependent_job_with_only_implicit_success_is_flagged(name, guard):
    jobs = {
        "notebooks": {"if": "github.event_name != 'pull_request'"},
        "probe": {"if": "github.event_name == 'pull_request'"},
        "development": {"needs": "notebooks", "if": "!cancelled()"},
        "build": {"needs": ["development", "probe"], "if": "!cancelled()"},
        "deploy": {"needs": "build", "if": "!cancelled()"},
        "unrelated": {},
    }
    if guard is None:
        jobs[name].pop("if")
    else:
        jobs[name]["if"] = guard
    assert missing_status_guards(jobs) == [name]


def test_release_must_be_published_on_both_services(monkeypatch):
    release = {
        "tag_name": "v0.5.0",
        "draft": False,
        "prerelease": False,
        "published_at": "2026-12-06T00:00:00Z",
    }
    package = {"info": {"version": "0.5.0"}, "urls": [{"yanked": False}]}
    fetch = Mock(
        side_effect=lambda url: (
            release if url.startswith(pages_release.GITHUB) else package
        )
    )
    monkeypatch.setattr(pages_release, "read_json", fetch)
    assert pages_release.resolve() == "v0.5.0"
    assert pages_release.resolve("v0.5.0") == "v0.5.0"
    assert fetch.call_args.args[0].endswith("/0.5.0/json")
    release["prerelease"] = True
    with pytest.raises(ValueError, match="Not a published stable release"):
        pages_release.resolve()
    release["prerelease"] = False
    package["info"]["version"] = "0.5.1"
    with pytest.raises(ValueError, match="does not match"):
        pages_release.resolve()


def test_plan_pins_sources_and_keys_cache_by_lock(monkeypatch):
    sha = "a" * 40
    rollback = "b" * 40
    monkeypatch.setattr(pages_release, "resolve", lambda tag=None: tag or "v0.5.0")
    git = Mock(side_effect=[b"", sha.encode(), b"tagged lock"])
    monkeypatch.setattr(pages_release, "git", git)
    plan = pages_release.plan(rollback, "v0.4.0")
    assert plan["latest"] == "v0.5.0"
    assert plan["stable_tag"] == "v0.4.0"
    assert plan["development_sha"] == rollback
    assert plan["rollback_baseline_ref"] == rollback
    assert plan["cache_key"].endswith(
        sha + "-" + hashlib.sha256(b"tagged lock").hexdigest()
    )
    git.assert_any_call("merge-base", "--is-ancestor", rollback, "origin/main")
    with pytest.raises(ValueError, match="both dev_ref and stable_tag"):
        pages_release.plan(rollback, "")
    with pytest.raises(ValueError, match="full commit SHA"):
        pages_release.plan("arbitrary", "v0.5.0")


@pytest.mark.parametrize("pr_head", [None, "b" * 40])
def test_normal_source_plan_uses_current_baseline(monkeypatch, pr_head):
    head = "c" * 40
    monkeypatch.setattr(pages_release, "resolve", lambda: "v0.6.0")
    values = (
        [b"", b"a" * 40, b"tagged lock"]
        if pr_head
        else [b"a" * 40, b"tagged lock", head.encode()]
    )
    monkeypatch.setattr(pages_release, "git", Mock(side_effect=values))
    plan = pages_release.plan("", "", pr_head=pr_head)
    assert plan["development_sha"] == (pr_head or head)
    assert plan["rollback_baseline_ref"] == ""


def write_tree(tree, files, *, development):
    header = '<meta name="robots" content="noindex">' if development else ""
    banner = MARKER if development else '<div data-md-component="announce"></div>'
    for file in files:
        path = tree / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            header + banner + '<article><h2 id="preserved">Title</h2>'
            '<a href="#preserved">Jump</a></article><footer></footer>',
            encoding="utf-8",
        )


@pytest.mark.parametrize("static_preview", [False, True])
def test_composition_preserves_static_report_anchor(tmp_path, static_preview):
    stable, dev, site = (tmp_path / name for name in ("stable", "dev", "site"))
    for tree, development in ((stable, False), (dev, True)):
        write_tree(tree, [VALIDATION_PAGE], development=development)
        path = tree / VALIDATION_PAGE
        path.write_text(
            path.read_text().replace('id="preserved"', 'id="14-verdicts"'),
            encoding="utf-8",
        )
    compose(stable, dev, site, "v0.6.0", "stable", "dev", static_preview=static_preview)
    for tree in (site, site / "dev"):
        page = Page(tree / VALIDATION_PAGE)
        assert (VALIDATION_REPORT_ID in page.content_anchors) is static_preview


def test_composition_keeps_routes_anchors_and_manifest(tmp_path):
    stable, dev, site = (tmp_path / name for name in ("stable", "development", "site"))
    write_tree(stable, ["404.html", "index.html", "same/index.html"], development=False)
    write_tree(
        dev,
        ["404.html", "index.html", "same/index.html", "new/index.html"],
        development=True,
    )
    (stable / "validation_evidence.csv").write_text("frozen", encoding="utf-8")
    (stable / "sitemap.xml").write_text(ROOT + "same/", encoding="utf-8")
    expected = inventory(stable)
    manifest = compose(stable, dev, site, "v0.5.0", "stable-sha", "head-sha")
    check_inventory(site, expected, root_only=True)
    check_inventory(site / "dev", expected)
    assert "Stable v0.5.0" not in (stable / "index.html").read_text()
    assert DEV + "same/" in Page(site / "same/index.html").links
    assert (site / "dev/new/index.html").read_text().count("not in this version") == 1
    assert {ROOT, DEV} <= set(Page(site / "404.html").links)
    for tree in (site, site / "dev"):
        assert json.loads((tree / "manifest.json").read_text()) == manifest
        listing = (tree / manifest["file_list"]).read_bytes()
        assert hashlib.sha256(listing).hexdigest() == manifest["file_list_sha256"]
        assert b"  validation_evidence.csv\n" in listing
    check_http(site, check_routes(site))
    rolled_back = compose(
        stable, dev, tmp_path / "rollback", "v0.5.0", "stable-sha", "previous-sha"
    )
    assert rolled_back == {**manifest, "development_sha": "previous-sha"}
    bad = site / "dev/index.html"
    bad.write_text(
        bad.read_text().replace('id="preserved"', 'id="changed"'), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="missing fragment"):
        check_routes(site)
    with pytest.raises(ValueError, match="lost anchors"):
        check_inventory(site / "dev", expected)


@pytest.fixture
def rollback_sources(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def git(*args):
        return subprocess.check_output(
            [
                "git",
                "-c",
                "user.name=Pages test",
                "-c",
                "user.email=pages@example.org",
                "-c",
                "commit.gpgsign=false",
                *args,
            ],
            text=True,
        ).strip()

    git("init", "-q")
    git("commit", "-qm", "Before the baseline", "--allow-empty")
    missing_baseline = git("rev-parse", "HEAD")
    baseline = tmp_path / BASELINE_PATH
    baseline.parent.mkdir(parents=True)
    changelog = "changelog/index.html"
    shared = {"index.html": ["preserved"], changelog: ["preserved"]}
    baseline.write_text(json.dumps({"shared": shared, "development_only": {}}))
    git("add", BASELINE_PATH)
    git("commit", "-qm", "Historical baseline")
    historical = git("rev-parse", "HEAD")
    shared[changelog].append("060-2026-12-12")
    baseline.write_text(json.dumps({"shared": shared, "development_only": {}}))
    for tree in ("stable", "development"):
        write_tree(tmp_path / tree, shared, development=(tree == "development"))

    def run(*, rollback_ref="", stable_tag="v0.5.0", output="site"):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "pages_site.py",
                "stable",
                "development",
                output,
                "--stable-tag",
                stable_tag,
                "--stable-sha",
                "a" * 40,
                "--development-sha",
                rollback_ref or "b" * 40,
                "--baseline",
                BASELINE_PATH,
                "--baseline-ref",
                rollback_ref,
            ],
        )
        compose_site()

    return run, historical, missing_baseline


def test_rollback_pair_passes_its_historical_baseline(rollback_sources):
    run, historical, _ = rollback_sources
    run(rollback_ref=historical)


def test_rollback_pair_fails_current_baseline(rollback_sources):
    run, _, _ = rollback_sources
    with pytest.raises(ValueError, match="060-2026-12-12"):
        run()


def test_current_pair_missing_new_development_anchor_fails(rollback_sources):
    run, _, _ = rollback_sources
    changelog = Path("stable/changelog/index.html")
    changelog.write_text(
        changelog.read_text().replace(
            "</article>", '<h2 id="060-2026-12-12"></h2></article>'
        )
    )
    with pytest.raises(ValueError, match="060-2026-12-12"):
        run(stable_tag="v0.6.0")


def test_rollback_without_baseline_warns_and_still_crawls(rollback_sources, capsys):
    run, _, missing_baseline = rollback_sources
    run(rollback_ref=missing_baseline)
    assert "has no anchor baseline" in capsys.readouterr().out
    path = Path("development/index.html")
    path.write_text(path.read_text().replace('href="#preserved"', 'href="#absent"'))
    with pytest.raises(ValueError, match="missing fragment"):
        run(rollback_ref=missing_baseline, output="broken-site")


@pytest.mark.parametrize(
    ("notebook", "full_cap", "smoke_cap"),
    [
        ("quickstart", 30, 30),
        ("swift_hohenberg_onset", 30, 30),
        ("two_dimensional_turbulence", 120, 120),
        ("ks_roughening", 600, 30),
        ("cahn_hilliard_cook_nucleation", 600, 60),
        ("validate_stochastic_allen_cahn", 600, 240),
    ],
)
def test_notebook_execution_limits(notebook, full_cap, smoke_cap):
    path = Path(notebook + ".ipynb")
    assert execution_limit(path, False, 0) == full_cap
    assert execution_limit(path, True, 0) == smoke_cap
    assert execution_limit(path, False, FULL_SECONDS - 5) == 5
    with pytest.raises(SystemExit, match="45 minutes"):
        execution_limit(path, False, FULL_SECONDS)


def test_worker_timeout_is_a_build_failure():
    with pytest.raises(SystemExit, match="exceeded"):
        run_with_budget(
            [sys.executable, "-c", "import time; time.sleep(20)"], "fixture", 0.1
        )


@pytest.mark.parametrize(("smoke", "cap"), [(True, 60), (False, 600)])
def test_timing_warning_appears_in_summary_and_log(
    tmp_path, monkeypatch, capsys, smoke, cap
):
    log = tmp_path / "timing.log"
    summary = tmp_path / "summary.md"
    threshold = 0.75 * cap
    log.write_text(
        f"cahn_hilliard_cook_nucleation.ipynb executed in {threshold:.2f}s\n"
        f"cahn_hilliard_cook_nucleation.ipynb executed in {threshold + 0.01:.2f}s\n",
        encoding="utf-8",
    )
    args = ["pages_timing.py", str(log), "Fixture", "--summary", str(summary)]
    monkeypatch.setattr(sys, "argv", args + (["--smoke"] if smoke else []))
    report_timings()
    assert summary.read_text().count("**(above 75%)**") == 1
    assert capsys.readouterr().out.splitlines() == [
        f"::warning::cahn_hilliard_cook_nucleation.ipynb took "
        f"{threshold + 0.01:.2f}s of its {cap}s cap"
    ]


def test_timed_out_full_notebook_is_flagged():
    lines, warnings = timing_summary(
        "ks_roughening.ipynb exceeded its 600.00s execution cap\n", "Full", False
    )
    assert "| ks_roughening | long | >600.00 | 600s (over) **(above 75%)** |" in lines
    assert warnings == ["ks_roughening.ipynb took >600.00s of its 600s cap"]
