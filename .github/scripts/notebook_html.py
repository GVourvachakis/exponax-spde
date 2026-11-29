"""Use the site's MathJax configuration for notebook Markdown."""

import re

from bs4 import BeautifulSoup

MATH = re.compile(r"(?<!\\)(\$\$?)(.+?)(?<!\\)\1", re.DOTALL)


def on_page_content(html, *, page, **_kwargs):
    if not page.file.src_uri.endswith(".ipynb"):
        return html
    soup = BeautifulSoup(html, "html.parser")
    for script in soup.select('script[src=""], script[type="text/x-mathjax-config"]'):
        script.decompose()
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
