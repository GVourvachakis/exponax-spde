"""Use the site's MathJax configuration for notebook Markdown."""

import posixpath
import re
from urllib.parse import urlsplit, urlunsplit

from bs4 import BeautifulSoup
from mkdocs.utils import get_relative_url
from pymdownx.superfences import fence_code_format

MATH = re.compile(r"(?<!\\)(\$\$?)(.+?)(?<!\\)\1", re.DOTALL)


def on_config(config):
    fences = config.mdx_configs.setdefault("pymdownx.superfences", {}).setdefault(
        "custom_fences", []
    )
    fences.append(
        {"name": "mermaid", "class": "reduction-diagram", "format": fence_code_format}
    )


def on_page_content(html, *, page, files, **_kwargs):
    if not page.file.src_uri.endswith(".ipynb"):
        return html
    soup = BeautifulSoup(html, "html.parser")
    for cell in soup.select('[id="cell-id=gallery-style-v1"]'):
        cell.decompose()
    for script in soup.select('script[src=""], script[type="text/x-mathjax-config"]'):
        script.decompose()
    # Notebook HTML bypasses MkDocs' usual Markdown link rewriting.
    source_dir = posixpath.dirname(page.file.src_uri)
    for link in soup.select(".jp-RenderedMarkdown a[href]"):
        url = urlsplit(link["href"])
        if url.scheme or url.netloc or not url.path or url.path.startswith("/"):
            continue
        source = posixpath.normpath(posixpath.join(source_dir, url.path))
        target = files.get_file_from_path(source)
        if target is not None:
            relative = get_relative_url(target.url, page.url)
            link["href"] = urlunsplit(("", "", relative, url.query, url.fragment))
    for block in soup.select(".jp-RenderedMarkdown"):
        for node in block.find_all(string=MATH):
            if node.find_parent(["code", "pre", "script", "style"]):
                continue
            end = 0
            for match in MATH.finditer(node):
                node.insert_before(node[end : match.start()])
                display = match[1] == "$$"
                math = soup.new_tag(
                    "div" if display else "span", attrs={"class": "arithmatex"}
                )
                start_delim, end_delim = (r"\[", r"\]") if display else (r"\(", r"\)")
                math.string = start_delim + match[2].strip() + end_delim
                node.insert_before(math)
                end = match.end()
            node.replace_with(node[end:])
    return str(soup)


def on_page_context(context, *, page, config, **_kwargs):
    # The notebook and changelog sources live outside docs/.
    path = page.file.src_uri
    if path.endswith(".ipynb") or path == "changelog.md":
        source = "CHANGELOG.md" if path == "changelog.md" else path
        page.edit_url = f"{config.repo_url}/blob/main/{source}"
    return context
