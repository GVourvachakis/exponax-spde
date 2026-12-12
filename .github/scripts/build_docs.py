"""Stage notebook copies, optionally execute them, and build the strict site."""

import argparse
import base64
import html
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import nbformat
import yaml
from mkdocs.commands.build import build
from mkdocs.config import load_config
from nbclient import NotebookClient
from pages_notebooks import changed_notebooks, run_notebooks, run_shard, verify_shards
from pages_timing import (
    CLASS_SECONDS,
    FULL_SECONDS,
    NOTEBOOK_CLASSES,
    SHARDS,
    SMOKE_SECONDS,
)
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[2]
REPO = "https://github.com/GVourvachakis/exponax-spde"
CITATION_MARKER = "    <!-- citation-from-cff -->"


def render_citation(path):
    metadata = yaml.safe_load(path.read_text(encoding="utf-8"))
    names = [(a["given-names"], a["family-names"]) for a in metadata["authors"]]
    title, version = metadata["title"], metadata["version"]
    year = str(metadata["date-released"])[:4]
    doi = next(
        value["value"]
        for value in metadata["identifiers"]
        if value["type"] == "doi" and "concept" in value["description"].lower()
    )
    plain_authors = ", ".join(f"{given} {family}" for given, family in names)
    bib_authors = " and ".join(f"{family}, {given}" for given, family in names)
    fields = {
        "author": bib_authors,
        "title": title,
        "year": year,
        "version": version,
        "doi": doi,
        "url": metadata["repository-code"],
    }
    bibtex = [f"    @misc{{{title},"]
    bibtex.extend(f"      {key} = {{{value}}}," for key, value in fields.items())
    return "\n".join(
        [
            f"    {plain_authors} ({year}). {title}, version {version}.",
            f"    [Zenodo concept DOI](https://doi.org/{doi}).",
            "",
            "    ```bibtex",
            *bibtex,
            "    }",
            "    ```",
        ]
    )


def relocate(text, original, staged, sources, revision, root=ROOT):
    """Keep links valid when repository notebooks move into the site source tree."""

    def replace(match):
        target = (original.parent / match[1]).resolve()
        if target in sources:
            relative = os.path.relpath(sources[target], staged.parent)
        elif target.is_file() and target.is_relative_to(root):
            relative = f"{REPO}/blob/{revision}/{target.relative_to(root)}"
        else:
            return match[0]
        return f"]({relative}{match[2]})"

    return re.sub(r"\]\(((?:\.\./|docs/)[^)#]+)([^)]*)\)", replace, text)


def run_with_budget(command, label, seconds):
    """Include kernel startup in the execution budget."""
    began = monotonic()
    with subprocess.Popen(command, start_new_session=True) as worker:
        try:
            status = worker.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            os.killpg(worker.pid, signal.SIGKILL)
            worker.wait()
            raise SystemExit(
                f"{label} exceeded its {seconds:.2f}s execution cap"
            ) from None
    if status:
        raise SystemExit(f"{label} execution failed (exit {status})")
    elapsed = monotonic() - began
    if seconds is not None and elapsed > seconds:
        raise SystemExit(f"{label} exceeded its {seconds:.2f}s execution cap")
    return elapsed


def execution_limit(path, smoke, spent):
    cap = CLASS_SECONDS[NOTEBOOK_CLASSES[path.stem]]
    if smoke:
        return SMOKE_SECONDS[path.stem]
    if spent >= FULL_SECONDS:
        raise SystemExit(
            f"Full notebook execution exceeded {FULL_SECONDS // 60} minutes"
        )
    return min(cap, FULL_SECONDS - spent)


def execute_worker(staged, original, mode):
    notebook = nbformat.read(staged, as_version=4)
    if mode == "smoke":
        # Match the headless test instead of starting an unused display kernel.
        with TemporaryDirectory(prefix="exponax-spde-smoke-") as directory:
            os.chdir(directory)
            scope = {"__name__": "__main__"}
            for index, cell in enumerate(notebook.cells):
                if cell.cell_type == "code":
                    exec(compile(cell.source, f"{original}::{index}", "exec"), scope)
            if scope.get("PRESET") != "smoke":
                raise ValueError(f"{original}: expected the smoke preset")
        return
    NotebookClient(
        notebook,
        kernel_name="python3",
        timeout=None,
        resources={"metadata": {"path": str(original.parent)}},
    ).execute()
    nbformat.write(notebook, staged)


def full_environment(output):
    os.environ["EXPONAX_VALIDATION_STRICT"] = "1"
    os.environ.setdefault("EXPONAX_VALIDATION_OUTPUT", str(output))
    os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
    for name in (
        "EXPONAX_SPDE_HEADLESS",
        "EXPONAX_SPDE_PRESET",
        "EXPONAX_SPDE_NUCLEATION_PRESET",
    ):
        os.environ.pop(name, None)


def execute_full(staged, original, limit):
    return run_with_budget(
        [
            sys.executable,
            __file__,
            "--execute-worker",
            str(staged),
            str(original),
            "full",
        ],
        original.name,
        limit,
    )


def gallery_thumbnail(target, png):
    size = (384, 216)
    if png is None:
        image = Image.new("RGB", size, "#edf3f4")
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle(
            (24, 24, 360, 192), radius=12, outline="#60777e", width=2
        )
        draw.text(
            (192, 108), "Preview · figure not executed", fill="#28404a", anchor="mm"
        )
    else:
        with Image.open(BytesIO(base64.b64decode(png))) as figure:
            image = ImageOps.fit(figure.convert("RGB"), size, Image.Resampling.LANCZOS)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target)


def smoke_notebooks(notebooks):
    os.environ.update(
        EXPONAX_SPDE_HEADLESS="1",
        EXPONAX_SPDE_PRESET="smoke",
        EXPONAX_SPDE_NUCLEATION_PRESET="smoke",
        MPLBACKEND="Agg",
    )
    failed = []
    for path in notebooks:
        try:
            elapsed = run_with_budget(
                [
                    sys.executable,
                    __file__,
                    "--execute-worker",
                    str(path),
                    str(path),
                    "smoke",
                ],
                path.name,
                execution_limit(path, True, 0),
            )
        except SystemExit as error:
            failed.append(path.name)
            print(error, flush=True)
        else:
            print(f"{path.name} executed in {elapsed:.2f}s", flush=True)
    if failed:
        raise SystemExit(f"Smoke gate failed: {', '.join(failed)}")


def main():
    if sys.argv[1:2] == ["--execute-worker"]:
        staged, original, mode = sys.argv[2:]
        execute_worker(Path(staged), Path(original), mode)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument("--execute", action="store_true", help="Run default presets")
    execution.add_argument(
        "--smoke", action="store_true", help="Run and discard smoke outputs"
    )
    execution.add_argument("--shard", type=int, choices=range(1, len(SHARDS) + 1))
    execution.add_argument("--shard-artifacts", type=Path)
    execution.add_argument(
        "--probe-base", help="Run full presets changed since this base"
    )
    parser.add_argument("--shard-started", type=float)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--site-dir", type=Path, default=ROOT / "site")
    args = parser.parse_args()
    report_only = (
        args.execute
        and not args.development
        and os.environ.get("EXPONAX_DOCS_REPORT_ONLY") == "1"
    )
    root = args.source_root.resolve()
    if args.probe_base is not None:
        names = changed_notebooks(root, args.probe_base)
        if names:
            with TemporaryDirectory(prefix="exponax-spde-probe-") as directory:
                full_environment(Path(directory))
                failed = run_notebooks(root, args.site_dir, names, execute_full)
            if failed:
                raise SystemExit(f"Full-preset probe failed: {', '.join(failed)}")
        else:
            print("No added or changed notebooks to probe.")
        return
    if args.shard is not None:
        if args.shard_started is None:
            parser.error("--shard requires its job start time")
        with TemporaryDirectory(prefix="exponax-spde-shard-") as directory:
            full_environment(Path(directory))
            run_shard(root, args.site_dir, args.shard, args.shard_started, execute_full)
        return
    notebooks = sorted(
        (*root.glob("examples/*.ipynb"), *root.glob("validation/*.ipynb"))
    )
    if args.smoke:
        smoke_notebooks(notebooks)
        return
    start = monotonic()
    copies = (
        verify_shards(root, args.shard_artifacts, notebooks)
        if args.shard_artifacts
        else {}
    )
    has_outputs = args.execute or bool(copies)
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()

    with TemporaryDirectory(prefix="exponax-spde-docs-") as directory:
        stage = Path(directory)
        shutil.copytree(root / "docs", stage, dirs_exist_ok=True)
        sources = {
            path: stage / path.relative_to(root / "docs")
            for path in (root / "docs").rglob("*")
            if path.is_file()
        }
        sources[root / "CHANGELOG.md"] = stage / "changelog.md"
        sources.update({path: stage / path.relative_to(root) for path in notebooks})
        for doc, dest in sources.items():
            if doc.suffix == ".md":
                content = doc.read_text(encoding="utf-8")
                if doc == root / "docs/index.md" and CITATION_MARKER in content:
                    content = content.replace(
                        CITATION_MARKER, render_citation(root / "CITATION.cff")
                    )
                dest.write_text(
                    relocate(content, doc, dest, sources, revision, root),
                    encoding="utf-8",
                )

        if args.execute:
            full_environment(stage / "_validation_output")
        has_gallery = (stage / "gallery.md").is_file()
        validation_notebook = root / "validation/validate_stochastic_allen_cahn.ipynb"
        spent = 0.0
        for path in notebooks:
            dest = sources[path]
            dest.parent.mkdir(parents=True, exist_ok=True)
            notebook = nbformat.read(
                copies.get(path.relative_to(root).as_posix(), path), as_version=4
            )
            for cell in notebook.cells:
                if cell.cell_type == "markdown":
                    cell.source = relocate(
                        cell.source, path, dest, sources, revision, root
                    )
                    # Preserve the report heading's public anchor in static previews.
                    if (
                        not has_outputs
                        and path == validation_notebook
                        and cell.source.startswith("## 14 · Verdicts\n")
                    ):
                        cell.source = (
                            '<span id="stochastic-allencahn-validation"></span>\n\n'
                            + cell.source
                        )
            if args.execute:
                nbformat.write(notebook, dest)
                elapsed = execute_full(
                    dest,
                    path,
                    None if report_only else execution_limit(path, False, spent),
                )
                spent += elapsed
                print(f"{path.name} executed in {elapsed:.2f}s", flush=True)
                notebook = nbformat.read(dest, as_version=4)
            descriptions = notebook.metadata.get("figure_alt", ())
            figure_descriptions = iter(descriptions)
            thumbnail_name = None
            thumbnail_png = None
            if has_gallery and "gallery_thumbnail" in notebook.metadata:
                thumbnail_name = notebook.metadata["gallery_thumbnail"]
                if descriptions.count(thumbnail_name) != 1:
                    raise ValueError(f"{path.name}: expected a unique thumbnail figure")
            for cell in notebook.cells:
                for output in cell.get("outputs", ()):
                    data = output.get("data", {})
                    if "image/png" in data:
                        description = next(figure_descriptions)
                        png = data.pop("image/png")
                        if description == thumbnail_name:
                            thumbnail_png = png
                        description = html.escape(description, quote=True)
                        data["text/html"] = (
                            f'<img src="data:image/png;base64,{png}" '
                            f'alt="{description}">'
                        )
            if has_outputs and next(figure_descriptions, None) is not None:
                raise ValueError(f"Unused figure descriptions in {path.name}")
            if thumbnail_name is not None:
                if has_outputs and thumbnail_png is None:
                    raise ValueError(f"{path.name}: thumbnail figure was not executed")
                gallery_thumbnail(
                    stage / "images/gallery" / f"{path.stem}.png", thumbnail_png
                )
            source_link = f"{REPO}/blob/{revision}/{path.relative_to(root)}"
            notebook.cells[0].source = notebook.cells[0].source.replace(
                "\n", f"\n\n[View or download the notebook]({source_link})\n", 1
            )
            nbformat.write(notebook, dest)

        shutil.rmtree(stage / "_validation_output", ignore_errors=True)
        logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
        config = load_config(
            config_file=str(root / "mkdocs.yml"),
            docs_dir=str(stage),
            site_dir=str(args.site_dir.resolve()),
        )
        if args.development:
            config.site_url = config.site_url.rstrip("/") + "/dev/"
            config.theme.dirs.insert(0, str(ROOT / ".github/docs-theme"))
        build(config)
    print(f"Strict site build (execute={args.execute}): {monotonic() - start:.2f}s")


if __name__ == "__main__":
    main()
