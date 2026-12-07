"""Stage notebook copies, optionally execute them, and build the strict site."""

import argparse
import html
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import nbformat
from mkdocs.commands.build import build
from mkdocs.config import load_config
from nbclient import NotebookClient
from pages_timing import CLASS_SECONDS, FULL_SECONDS, NOTEBOOK_CLASSES, SMOKE_EXCEPTIONS

ROOT = Path(__file__).resolve().parents[2]
REPO = "https://github.com/GVourvachakis/exponax-spde"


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
        return SMOKE_EXCEPTIONS.get(path.stem, 30)
    if spent >= FULL_SECONDS:
        raise SystemExit("Full notebook execution exceeded 30 minutes")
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
    notebooks = sorted(
        (*root.glob("examples/*.ipynb"), *root.glob("validation/*.ipynb"))
    )
    if args.smoke:
        smoke_notebooks(notebooks)
        return
    start = monotonic()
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
                dest.write_text(
                    relocate(
                        doc.read_text(encoding="utf-8"),
                        doc,
                        dest,
                        sources,
                        revision,
                        root,
                    ),
                    encoding="utf-8",
                )

        if args.execute:
            os.environ["EXPONAX_VALIDATION_STRICT"] = "1"
            os.environ.setdefault(
                "EXPONAX_VALIDATION_OUTPUT", str(stage / "_validation_output")
            )
            os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
            for name in (
                "EXPONAX_SPDE_HEADLESS",
                "EXPONAX_SPDE_PRESET",
                "EXPONAX_SPDE_NUCLEATION_PRESET",
            ):
                os.environ.pop(name, None)
        spent = 0.0
        for path in notebooks:
            dest = sources[path]
            dest.parent.mkdir(parents=True, exist_ok=True)
            notebook = nbformat.read(path, as_version=4)
            for cell in notebook.cells:
                if cell.cell_type == "markdown":
                    cell.source = relocate(
                        cell.source, path, dest, sources, revision, root
                    )
            if args.execute:
                nbformat.write(notebook, dest)
                elapsed = run_with_budget(
                    [
                        sys.executable,
                        __file__,
                        "--execute-worker",
                        str(dest),
                        str(path),
                        "full",
                    ],
                    path.name,
                    None if report_only else execution_limit(path, False, spent),
                )
                spent += elapsed
                print(f"{path.name} executed in {elapsed:.2f}s", flush=True)
                notebook = nbformat.read(dest, as_version=4)
            figure_descriptions = iter(notebook.metadata.get("figure_alt", ()))
            for cell in notebook.cells:
                for output in cell.get("outputs", ()):
                    data = output.get("data", {})
                    if "image/png" in data:
                        description = html.escape(next(figure_descriptions), quote=True)
                        data["text/html"] = (
                            f'<img src="data:image/png;base64,{data.pop("image/png")}" '
                            f'alt="{description}">'
                        )
            if args.execute and next(figure_descriptions, None) is not None:
                raise ValueError(f"Unused figure descriptions in {path.name}")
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
