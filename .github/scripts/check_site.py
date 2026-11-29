"""Check MkDocs' rendered content, independently of the browser and MathJax."""

import argparse
import re
from pathlib import Path

from bs4 import BeautifulSoup

ESCAPED_OPERATOR = re.compile(r"&(?:lt|gt|amp|#(?:38|60|62)|#x(?:26|3c|3e));", re.I)
UNRENDERED_TEX = re.compile(r"\$\$|\\\(|\\\[")
LEGACY_TABLE_WIDTH = {"capabilities/index.html": 11}
PAGE_WORD_BUDGETS = {
    "index.html": 500,
    "steppers/index.html": 300,
    "capabilities/index.html": 1300,
    "validation_summary/index.html": 14_000,
    "noise_model/index.html": 8500,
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
        if notebook:
            notebooks += 1
            if not article.find("a", string="View or download the notebook"):
                errors.append(f"{name}: notebook source link missing")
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
            if width > LEGACY_TABLE_WIDTH.get(name, 6):
                errors.append(f"{name}: table has {width} columns")
        for node in article.select("pre, code, script, style, .arithmatex"):
            node.decompose()
        if UNRENDERED_TEX.search(article.get_text(" ")):
            errors.append(f"{name}: TeX delimiter outside arithmatex")
        for node in article.select("details:not([open]) > :not(summary)"):
            node.decompose()
        if name in PAGE_WORD_BUDGETS:
            words = len(article.get_text(" ", strip=True).split())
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
