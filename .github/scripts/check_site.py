"""Check MkDocs' rendered content, independently of the browser and MathJax."""

import argparse
import re
from pathlib import Path
from urllib.parse import urlsplit

from bs4 import BeautifulSoup

ESCAPED_OPERATOR = re.compile(r"&(?:lt|gt|amp|#(?:38|60|62)|#x(?:26|3c|3e));", re.I)
UNRENDERED_TEX = re.compile(r"\$\$|\\\(|\\\[")
UNRENDERED_INLINE_TEX = re.compile(
    r"(?<![\\$])\$(?![\s$])(?=[^$]*[\\^_{}])[^$]+(?<![\s\\$])\$(?!\$)"
)
PAGE_WORD_BUDGETS = {
    "404.html": 20,
    "index.html": 330,
    "gallery/index.html": 650,
    "steppers/index.html": 290,
    "capabilities/index.html": 360,
    "validation_summary/index.html": 215,
    "noise_model/index.html": 450,
    "estimators/index.html": 1100,
    "contributing/index.html": 250,
    "extending/index.html": 550,
    "migration-0.3/index.html": 620,
    "performance/index.html": 800,
    "benchmarks/stocbench/index.html": 650,
    "references/index.html": 350,
    "higher_order_additive/index.html": 700,
    "deviations_from_exponax/index.html": 400,
    "exact_results/index.html": 450,
    "spde_map/index.html": 400,
    "reductions/index.html": 860,
    "regularity/index.html": 420,
    "dimensionless_numbers/index.html": 480,
    "choosing_an_equation/index.html": 360,
    "jit_steppers/index.html": 240,
    "multilevel/index.html": 2100,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("--executed", action="store_true")
    args = parser.parse_args()
    errors = []
    pages = notebooks = figures = tables = widths = 0
    for file in sorted(args.site.rglob("*.html")):
        name = file.relative_to(args.site).as_posix()
        html = BeautifulSoup(file.read_text(encoding="utf-8"), "html.parser")
        article = html.select_one("article")
        if article is None:
            continue
        pages += 1
        notebook = article.select_one(".jupyter-wrapper") is not None
        api = article.select_one(".doc-object") is not None
        if notebook:
            notebooks += 1
            if not article.find("a", string="View or download the notebook"):
                errors.append(f"{name}: notebook source link missing")
            for link in article.select("a[href]"):
                url = urlsplit(link["href"])
                if not (url.scheme or url.netloc) and url.path.endswith(".md"):
                    errors.append(f"{name}: unconverted Markdown link {url.path}")
            images = article.select('.jp-OutputArea img[src^="data:"]')
            figures += len(images)
            if any(not image.get("alt", "").strip() for image in images):
                errors.append(f"{name}: figure alt text missing")
            if args.executed and not images:
                errors.append(f"{name}: executed notebook figures missing")
        for block in article.select("pre"):
            hit = ESCAPED_OPERATOR.search(block.get_text())
            if hit:
                errors.append(f"{name}: escaped {hit[0]} in code")
        for table in article.select("table"):
            tables += 1
            width = max(
                (
                    sum(
                        int(cell.get("colspan", "1"))
                        for cell in row.find_all(("td", "th"), recursive=False)
                    )
                    for row in table.select("tr")
                ),
                default=0,
            )
            widths = max(widths, width)
            if width > 6:
                errors.append(f"{name}: table has {width} columns")
        for node in article.select("pre, code, script, style, .arithmatex"):
            node.decompose()
        visible_text = article.get_text(" ")
        if UNRENDERED_TEX.search(visible_text):
            errors.append(f"{name}: TeX delimiter outside arithmatex")
        if hit := UNRENDERED_INLINE_TEX.search(visible_text):
            errors.append(f"{name}: unrendered inline maths {hit[0]}")
        for node in article.select("details:not([open]) > :not(summary)"):
            node.decompose()
        if not (notebook or api):
            words = len(article.get_text(" ", strip=True).split())
            if name in {"changelog/index.html", "accelerator_results/index.html"}:
                print(f"{name}: {words} words (exempt)")
                continue
            if name not in PAGE_WORD_BUDGETS:
                errors.append(f"{name}: height budget missing")
                continue
            budget = PAGE_WORD_BUDGETS[name]
            print(f"{name}: {words}/{budget} words")
            if words > budget:
                errors.append(f"{name}: {words} words, budget {budget}")
    assert pages and notebooks, "The build must include pages and notebooks"
    if errors:
        raise SystemExit("\n".join(errors))
    print(
        f"PASS {pages} pages, {notebooks} notebooks, {figures} figures, "
        f"{tables} tables, maximum {widths} columns"
    )


if __name__ == "__main__":
    main()
