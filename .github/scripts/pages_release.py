"""Resolve a published stable Pages source and guard against release races."""

import argparse
import hashlib
import json
import os
import re
import subprocess
from urllib.request import Request, urlopen

GITHUB = "https://api.github.com/repos/GVourvachakis/exponax-spde/releases"
PYPI = "https://pypi.org/pypi/exponax-spde"
BUILD_SCHEMA = "1"
VERSION = re.compile(r"v(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}")


def read_json(url):
    headers = {"Accept": "application/json", "User-Agent": "exponax-spde-pages"}
    if url.startswith(GITHUB) and (token := os.getenv("GH_TOKEN")):
        headers["Authorization"] = f"Bearer {token}"
    with urlopen(Request(url, headers=headers), timeout=30) as response:
        return json.load(response)


def resolve(tag=None):
    """Check that the GitHub release is published and its version is on PyPI."""
    if tag is not None and not VERSION.fullmatch(tag):
        raise ValueError(f"Invalid stable tag {tag!r}")
    release = read_json(f"{GITHUB}/{'latest' if tag is None else 'tags/' + tag}")
    found = release["tag_name"]
    if (
        release["draft"]
        or release["prerelease"]
        or not release["published_at"]
        or not VERSION.fullmatch(found)
        or (tag is not None and tag != found)
    ):
        raise ValueError(f"Not a published stable release: {found}")
    url = f"{PYPI}/json" if tag is None else f"{PYPI}/{found[1:]}/json"
    pypi = read_json(url)
    if pypi["info"]["version"] != found[1:] or not any(
        not file["yanked"] for file in pypi["urls"]
    ):
        raise ValueError(
            f"GitHub stable {found} does not match the PyPI release at {url}"
        )
    return found


def git(*args):
    return subprocess.check_output(["git", *args])


def require_ancestor(sha, ref):
    if not re.fullmatch(r"[a-f0-9]{40}", sha):
        raise ValueError(f"{sha!r} must be a full commit SHA")
    git("merge-base", "--is-ancestor", sha, ref)


def plan(dev_ref, stable_tag, pr_head=None, release_tag=None):
    if bool(dev_ref) != bool(stable_tag):
        raise ValueError("Rollback requires both dev_ref and stable_tag")
    if release_tag and stable_tag:
        raise ValueError("A release dispatch cannot also request a rollback")
    latest = resolve()
    if release_tag and release_tag != latest:
        raise ValueError(f"Expected published release {release_tag}; found {latest}")
    tag = resolve(stable_tag) if stable_tag else latest
    if dev_ref:
        require_ancestor(dev_ref, "origin/main")
    if pr_head:
        require_ancestor(pr_head, "HEAD")
    sha = git("rev-parse", f"refs/tags/{tag}^{{commit}}").decode().strip()
    lock = hashlib.sha256(git("show", f"{sha}:poetry.lock")).hexdigest()
    return {
        "stable_tag": tag,
        "stable_sha": sha,
        "development_sha": dev_ref
        or pr_head
        or git("rev-parse", "HEAD").decode().strip(),
        "rollback_baseline_ref": dev_ref or "",
        "latest": latest,
        "cache_key": f"pages-stable-{BUILD_SCHEMA}-{sha}-{lock}",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-ref")
    parser.add_argument("--stable-tag")
    parser.add_argument("--pr-head")
    parser.add_argument("--guard")
    parser.add_argument("--release-tag")
    args = parser.parse_args()
    if args.guard:
        latest = resolve()
        if latest != args.guard:
            raise SystemExit(
                f"Stable release changed from {args.guard} to {latest}; aborting"
            )
        print(f"Latest published release still matches PyPI: {latest}")
    else:
        result = plan(args.dev_ref, args.stable_tag, args.pr_head, args.release_tag)
        for name, value in result.items():
            print(f"{name}={value}")


if __name__ == "__main__":
    main()
