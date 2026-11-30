"""Stage notebook copies, optionally execute them, and build the strict site."""

import argparse
import html
import logging
import os
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import nbformat
from mkdocs.commands.build import build
from mkdocs.config import load_config
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[2]
REPO = "https://github.com/GVourvachakis/exponax-spde"


def relocate(text, original, staged, sources, revision):
    """Keep links valid when repository notebooks move into the site source tree."""

    def replace(match):
        target = (original.parent / match[1]).resolve()
        if target in sources:
            relative = os.path.relpath(sources[target], staged.parent)
        elif target.is_file() and target.is_relative_to(ROOT):
            relative = f"{REPO}/blob/{revision}/{target.relative_to(ROOT)}"
        else:
            return match[0]
        return f"]({relative}{match[2]})"

    return re.sub(r"\]\(((?:\.\./|docs/)[^)#]+)([^)]*)\)", replace, text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Run default presets")
    parser.add_argument("--site-dir", type=Path, default=ROOT / "site")
    args = parser.parse_args()
    start = monotonic()
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()

    with TemporaryDirectory(prefix="exponax-spde-docs-") as directory:
        stage = Path(directory)
        shutil.copytree(ROOT / "docs", stage, dirs_exist_ok=True)
        notebooks = sorted(
            (*ROOT.glob("examples/*.ipynb"), *ROOT.glob("validation/*.ipynb"))
        )
        sources = {
            path: stage / path.relative_to(ROOT / "docs")
            for path in (ROOT / "docs").rglob("*")
            if path.is_file()
        }
        sources[ROOT / "CHANGELOG.md"] = stage / "changelog.md"
        sources.update({path: stage / path.relative_to(ROOT) for path in notebooks})
        for doc, dest in sources.items():
            if doc.suffix == ".md":
                dest.write_text(
                    relocate(
                        doc.read_text(encoding="utf-8"), doc, dest, sources, revision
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
        for path in notebooks:
            dest = sources[path]
            dest.parent.mkdir(parents=True, exist_ok=True)
            notebook = nbformat.read(path, as_version=4)
            for cell in notebook.cells:
                if cell.cell_type == "markdown":
                    cell.source = relocate(cell.source, path, dest, sources, revision)
            if args.execute:
                began = monotonic()
                NotebookClient(
                    notebook,
                    kernel_name="python3",
                    timeout=1800,
                    resources={"metadata": {"path": str(path.parent)}},
                ).execute()
                print(f"{path.name} executed in {monotonic() - began:.2f}s", flush=True)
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
            source_link = f"{REPO}/blob/{revision}/{path.relative_to(ROOT)}"
            notebook.cells[0].source = notebook.cells[0].source.replace(
                "\n", f"\n\n[View or download the notebook]({source_link})\n", 1
            )
            nbformat.write(notebook, dest)

        shutil.rmtree(stage / "_validation_output", ignore_errors=True)
        logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
        config = load_config(
            config_file=str(ROOT / "mkdocs.yml"),
            docs_dir=str(stage),
            site_dir=str(args.site_dir.resolve()),
        )
        build(config)
    print(f"Strict site build (execute={args.execute}): {monotonic() - start:.2f}s")


if __name__ == "__main__":
    main()
