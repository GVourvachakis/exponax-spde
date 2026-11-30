"""Exercise the inline maths gate against built HTML fixtures."""

import sys

import pytest
from check_site import main


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["check_site.py", str(tmp_path)])
    page = tmp_path / "notebook.html"

    def write(content):
        page.write_text(
            '<article><div class="jupyter-wrapper">'
            '<a href="https://example.org/notebook">View or download the notebook</a>'
            f"{content}</div></article>",
            encoding="utf-8",
        )

    return write


@pytest.mark.parametrize("inline_math", [r"$\alpha$", "$x^2$", "$x_0$", "$x{y}$"])
def test_plain_inline_maths_fail(site, inline_math):
    site(f"<p>{inline_math}</p>")
    with pytest.raises(SystemExit, match="unrendered inline maths"):
        main()


def test_rendered_maths_code_and_plain_dollars_pass(site):
    site(
        "<p>From $10 for x_0 to $20.</p>"
        r'<span class="arithmatex">\($\alpha$\)</span>'
        r"<code>$x^2$</code><pre>$x_0$</pre>"
        r"<script>$\beta$</script><style>$x{y}$</style>"
    )
    main()
