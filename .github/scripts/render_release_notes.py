"""Render the draft notes and reject a missing or empty tagged release entry."""

import os
import re
from pathlib import Path

from absolutize_readme import rewrite


def main():
    tag = os.environ["GITHUB_REF_NAME"]
    version = tag.removeprefix("v")
    changelog = Path("CHANGELOG.md").read_text(encoding="utf-8")
    section = re.search(
        rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## |\Z)", changelog, re.M | re.S
    )
    candidate = re.fullmatch(r"(\d+\.\d+\.\d+)(?:a|b|rc)\d+", version)
    if section is None and candidate:
        section = re.search(
            rf"^## \[{re.escape(candidate[1])}\] - Unreleased\n(.*?)(?=^## |\Z)",
            changelog,
            re.M | re.S,
        )
    if section is None or not section[1].strip():
        raise SystemExit("The tag needs a populated CHANGELOG section")

    changes = rewrite(section[1].strip(), os.environ["GITHUB_SHA"])
    upgrading = re.search(r"^### Upgrading\b.*?(?=^### |\Z)", changes, re.M | re.S)
    if upgrading:
        changes = (changes[: upgrading.start()] + changes[upgrading.end() :]).strip()

    security = Path("SECURITY.md").read_text(encoding="utf-8")
    signature = re.search(
        r"^```bash\n(sigstore verify github.*?)\n```", security, re.M | re.S
    )
    if signature is None:
        raise SystemExit("SECURITY.md needs a Sigstore verification command")
    site = "https://gvourvachakis.github.io/exponax-spde/"
    print(f"```bash\npip install exponax-spde=={version}\n```\n")
    print(
        f"[Documentation]({site}) · [Validation summary]({site}validation_summary/) · "
        f"[Capability matrix]({site}capabilities/)\n"
    )
    if upgrading:
        print(upgrading[0].strip() + "\n")
    print(
        "Cite exponax-spde using the [Zenodo concept DOI](https://doi.org/10.5281/zenodo.24628654).\n"
    )
    print(
        "Verify a downloaded distribution and its Sigstore bundle. "
        "Set `FILE` to the distribution filename.\n"
    )
    print(f"```bash\nTAG={tag}\n{signature[1]}\n```\n")
    print(changes)


if __name__ == "__main__":
    main()
