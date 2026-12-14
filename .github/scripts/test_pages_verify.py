import hashlib
import io
import json
from http.client import IncompleteRead
from pathlib import Path
from urllib.parse import urlsplit

import pages_release
import pages_verify
import pytest
import yaml


@pytest.mark.parametrize(
    ("fault", "expected_time"),
    [
        (None, 0),
        ("stale_manifest", 15),
        ("stale_list", 15),
        ("truncated_manifest", 10),
        ("slow_last_list", 16),
    ],
)
def test_public_verification(monkeypatch, fault, expected_time):
    listing = b"example file list\n"
    expected = {
        "stable_tag": "v0.6.1",
        "stable_sha": "stable",
        "development_sha": "development",
        "file_list": "manifest-files.sha256",
        "file_list_sha256": hashlib.sha256(listing).hexdigest(),
    }
    now = 0

    def sleep(seconds):
        nonlocal now
        now += seconds

    def fetch(url, *, timeout):
        assert 0 < timeout <= 20
        path = urlsplit(url).path.removeprefix("/site/")
        if path == "manifest.json":
            if fault == "stale_manifest":
                return io.BytesIO(b"{}")
            if fault == "truncated_manifest" and now == 0:
                raise IncompleteRead(b"{", 10)
        if path.endswith("manifest.json"):
            return io.BytesIO(json.dumps(expected).encode())
        if path == "dev/manifest-files.sha256":
            if fault == "stale_list":
                return io.BytesIO(b"stale file list")
            if fault == "slow_last_list":
                sleep(16)
        return io.BytesIO(listing)

    monkeypatch.setattr(pages_verify, "monotonic", lambda: now)
    monkeypatch.setattr(pages_verify, "sleep", sleep)
    monkeypatch.setattr(pages_verify, "urlopen", fetch)
    if expected_time >= 15:
        with pytest.raises(TimeoutError, match="Public Pages did not match"):
            pages_verify.verify("https://example.org/site/", expected, timeout=15)
    else:
        pages_verify.verify("https://example.org/site/", expected, timeout=15)
    assert now == expected_time


def test_release_dispatch_rejects_stale_latest(monkeypatch):
    monkeypatch.setattr(pages_release, "resolve", lambda: "v0.6.1")
    with pytest.raises(ValueError, match=r"Expected published release v0\.7\.0"):
        pages_release.plan("", "", release_tag="v0.7.0")


def test_release_dispatch_and_deployment_verification():
    workflows = Path(__file__).resolve().parents[1] / "workflows"
    docs = yaml.safe_load((workflows / "docs.yml").read_text())
    release = yaml.safe_load((workflows / "docs-release.yml").read_text())
    assert "release" not in docs[True]  # PyYAML reads the `on` key as True.
    assert release[True]["release"]["types"] == ["published"]
    assert release["jobs"]["documentation"]["permissions"] == {"actions": "write"}
    dispatch = release["jobs"]["documentation"]["steps"][0]["run"]
    assert "-f ref=main" in dispatch
    assert "inputs[release_tag]" in dispatch
    assert '[[ "$conclusion" == success ]]' in dispatch
    deploy = docs["jobs"]["deploy"]["steps"]
    assert deploy[-2]["id"] == "deployment"
    assert "timeout 600s python .github/scripts/pages_verify.py" in deploy[-1]["run"]
    assert (
        deploy[-1]["env"]["EXPECTED_MANIFEST"] == "${{ needs.build.outputs.manifest }}"
    )
