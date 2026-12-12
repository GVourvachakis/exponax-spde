"""Compose both versions, preserve public anchors, and verify the Pages artifact."""

import argparse
import gzip
import hashlib
import json
import re
import shutil
import subprocess
from functools import partial
from html import escape
from html.parser import HTMLParser
from http.client import HTTPConnection
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.parse import quote, unquote, urljoin, urlsplit

ORIGIN = "https://gvourvachakis.github.io"
ROOT = "/exponax-spde/"
DEV = ROOT + "dev/"
MARKER = "<!-- pages-version-selector -->"
ANNOUNCE = '<div data-md-component="announce">'
MANIFEST = "manifest.json"
FILE_HASHES = "manifest-files.sha256"
BASELINE_PATH = ".github/scripts/pages_inventory.json"
VALIDATION_PAGE = "validation/validate_stochastic_allen_cahn/index.html"
VALIDATION_REPORT_ID = "stochastic-allencahn-validation"


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.anchors = set()
        self.content_anchors = set()
        self.links = []
        self.in_article = False
        self.noindex = False
        self.feed(path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        if tag == "article":
            self.in_article = True
        anchors = {attrs.get("id"), attrs.get("name") if tag == "a" else None} - {
            None,
            "",
        }
        self.anchors.update(anchors)
        if self.in_article:
            self.content_anchors.update(anchors)
        for attribute in ("href", "src", "data-src", "poster", "action"):
            if value := attrs.get(attribute):
                self.links.append(value)
        if (value := attrs.get("srcset")) and "data:" not in value:
            self.links.extend(
                part.split()[0] for part in value.split(",") if part.strip()
            )
        if tag == "meta" and attrs.get("name", "").lower() == "robots":
            self.noindex |= "noindex" in attrs.get("content", "").lower()

    def handle_endtag(self, tag):
        if tag == "article":
            self.in_article = False


def route(file):
    return (
        file.removesuffix("index.html") if file.split("/")[-1] == "index.html" else file
    )


def html_files(tree, *, root_only=False):
    return {
        path.relative_to(tree).as_posix(): path
        for path in sorted(tree.rglob("*.html"))
        if not (root_only and path.relative_to(tree).parts[0] == "dev")
    }


def inventory(tree, *, root_only=False):
    """Include public content anchors, not generated menu and control IDs."""
    return {
        file: sorted(Page(path).content_anchors)
        for file, path in html_files(tree, root_only=root_only).items()
    }


def inject(file, path, other_paths, tag, *, development):
    label = f"Stable {escape(tag)}"
    stable = quote(ROOT + route(file), safe="/") if file in other_paths else ROOT
    dev = quote(DEV + route(file), safe="/") if file in other_paths else DEV
    missing = "" if file in other_paths else " (not in this version)"
    if development:
        entries = (
            f'<a href="{stable}">{label}</a>{missing} · '
            '<span aria-current="true">Development</span>'
        )
    else:
        entries = (
            f'<span aria-current="true">{label}</span> · '
            f'<a href="{dev}">Development</a>{missing}'
        )
    selector = f'<nav aria-label="Documentation versions">{entries}</nav>'
    footer = (
        '<nav class="md-footer-meta md-typeset" aria-label="Documentation homes">'
        f'<div class="md-grid"><a href="{ROOT}">Stable home</a> · '
        f'<a href="{DEV}">Development home</a></div></nav>'
    )
    text = path.read_text(encoding="utf-8")
    if development:
        before, after = MARKER, selector
    else:
        before = ANNOUNCE
        after = (
            before
            + '<aside class="md-banner">'
            + '<div class="md-banner__inner md-grid md-typeset">'
            + selector
            + "</div></aside>"
        )
    if text.count(before) != 1 or text.count("</footer>") != 1:
        raise ValueError(
            f"{path}: expected one selector and one footer insertion point"
        )
    path.write_text(
        text.replace(before, after).replace("</footer>", footer + "</footer>"),
        encoding="utf-8",
    )


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_manifest(site, stable_tag, stable_sha, development_sha):
    listing = "".join(
        f"{sha256(path.read_bytes())}  {path.relative_to(site).as_posix()}\n"
        for path in sorted(
            site.rglob("*"), key=lambda p: p.relative_to(site).as_posix()
        )
        if path.is_file()
    ).encode()
    manifest = {
        "stable_tag": stable_tag,
        "stable_sha": stable_sha,
        "development_sha": development_sha,
        "files": len(listing.splitlines()),
        "file_list": FILE_HASHES,
        "file_list_sha256": sha256(listing),
    }
    for tree in (site, site / "dev"):
        (tree / FILE_HASHES).write_bytes(listing)
        (tree / MANIFEST).write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    return manifest


def preserve_static_report_anchor(tree):
    """Keep the executed report's fragment usable in a static PR preview."""
    path = tree / VALIDATION_PAGE
    if path.is_file():
        text = path.read_text(encoding="utf-8")
        verdicts = '<h2 id="14-verdicts">'
        report_id = f'id="{VALIDATION_REPORT_ID}"'
        if report_id not in text and verdicts in text:
            path.write_text(
                text.replace(verdicts, f"<span {report_id}></span>{verdicts}", 1),
                encoding="utf-8",
            )


def compose(
    stable,
    development,
    site,
    stable_tag,
    stable_sha,
    development_sha,
    *,
    static_preview=False,
):
    shutil.copytree(stable, site)
    shutil.copytree(development, site / "dev")
    if static_preview:
        preserve_static_report_anchor(site)
        preserve_static_report_anchor(site / "dev")
    stable_paths = html_files(site, root_only=True)
    dev_paths = html_files(site / "dev")
    for file, path in stable_paths.items():
        inject(file, path, dev_paths, stable_tag, development=False)
    for file, path in dev_paths.items():
        inject(file, path, stable_paths, stable_tag, development=True)
    return write_manifest(site, stable_tag, stable_sha, development_sha)


def check_inventory(tree, baseline, *, root_only=False):
    actual = inventory(tree, root_only=root_only)
    errors = []
    for file, anchors in baseline.items():
        if file not in actual:
            errors.append(f"{tree}: missing URL {route(file)!r}")
        elif missing := set(anchors) - set(actual[file]):
            errors.append(f"{tree}: {route(file)!r} lost anchors {sorted(missing)}")
    if errors:
        raise ValueError("\n".join(errors))
    return len(baseline), sum(map(len, baseline.values()))


def check_routes(site):
    pages = {f"{ROOT}{file}": Page(path) for file, path in html_files(site).items()}
    files = {
        f"{ROOT}{p.relative_to(site).as_posix()}"
        for p in site.rglob("*")
        if p.is_file()
    }
    errors = []
    links = set()
    for url, page in pages.items():
        if page.noindex != url.startswith(DEV):
            errors.append(f"{url}: unexpected noindex={page.noindex}")
        for href in page.links:
            target = urlsplit(urljoin(ORIGIN + route(url), href))
            if f"{target.scheme}://{target.netloc}" != ORIGIN:
                continue
            path = unquote(target.path)
            if path not in files and f"{path.rstrip('/')}/index.html" in pages:
                path = f"{path.rstrip('/')}/index.html"
            fragment = unquote(target.fragment)
            links.add((path, fragment))
            if path not in files:
                errors.append(f"{url}: missing URL {href}")
            elif fragment and path in pages and fragment not in pages[path].anchors:
                errors.append(f"{url}: missing fragment {href}")
    for path in (site / "sitemap.xml", site / "sitemap.xml.gz"):
        if path.exists() and DEV.encode() in (
            gzip.decompress(path.read_bytes())
            if path.suffix == ".gz"
            else path.read_bytes()
        ):
            errors.append(f"{path}: stable sitemap contains development URLs")
    if errors:
        raise ValueError("\n".join(dict.fromkeys(errors)))
    print(
        f"PASS {len(pages)} HTML pages, {len(links)} internal targets, "
        "zero broken links"
    )
    return links


def check_http(site, links):
    """Exercise directory URLs and asset links under the real project prefix."""

    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass

    with TemporaryDirectory() as directory:
        (Path(directory) / ROOT.strip("/")).symlink_to(
            site.resolve(), target_is_directory=True
        )
        with ThreadingHTTPServer(
            ("127.0.0.1", 0), partial(QuietHandler, directory=directory)
        ) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
            urls = {route(path) for path, _ in links}
            urls.update(ROOT + route(file) for file in html_files(site))
            urls.update(base + MANIFEST for base in (ROOT, DEV))
            try:
                for url in sorted(urls):
                    connection.request("HEAD", quote(url, safe="/"))
                    response = connection.getresponse()
                    response.read()
                    if response.status != 200:
                        raise ValueError(f"{url}: HTTP {response.status}")
            finally:
                connection.close()
                server.shutdown()
                thread.join()
    print(f"PASS {len(urls)} HTTP routes under {ROOT}")


def load_baseline(path, rollback_ref):
    if not rollback_ref:
        return json.loads(path.read_text(encoding="utf-8")) if path else None
    if not re.fullmatch(r"[a-f0-9]{40}", rollback_ref):
        raise ValueError("Rollback baseline ref must be a full commit SHA")
    available = subprocess.check_output(
        [
            "git",
            "ls-tree",
            "--full-tree",
            "--name-only",
            rollback_ref,
            "--",
            BASELINE_PATH,
        ]
    )
    if not available:
        print(
            f"Warning: rollback commit {rollback_ref} has no anchor baseline. "
            "Skipping the anchor-baseline check and still crawling links."
        )
        return None
    return json.loads(
        subprocess.check_output(["git", "show", f"{rollback_ref}:{BASELINE_PATH}"])
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stable", type=Path)
    parser.add_argument("development", type=Path)
    parser.add_argument("site", type=Path)
    parser.add_argument("--stable-tag", required=True)
    parser.add_argument("--stable-sha", required=True)
    parser.add_argument("--development-sha", required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument(
        "--baseline-ref", help="Load the anchor baseline at this rollback SHA"
    )
    parser.add_argument("--http", action="store_true")
    parser.add_argument("--static-preview", action="store_true")
    args = parser.parse_args()
    manifest = compose(
        args.stable,
        args.development,
        args.site,
        args.stable_tag,
        args.stable_sha,
        args.development_sha,
        static_preview=args.static_preview,
    )
    baseline = load_baseline(args.baseline, args.baseline_ref)
    if baseline is not None:
        shared = baseline["shared"]
        development = {
            file: anchors + baseline["development_only"].get(file, [])
            for file, anchors in shared.items()
        }
        stable_counts = check_inventory(args.site, shared, root_only=True)
        dev_counts = check_inventory(args.site / "dev", development)
        print(f"Stable baseline URLs/anchors: {stable_counts}")
        print(f"Development baseline URLs/anchors: {dev_counts}")
    links = check_routes(args.site)
    if args.http:
        check_http(args.site, links)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
