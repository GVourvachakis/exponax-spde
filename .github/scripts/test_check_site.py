"""Exercise the maths and page budgets against built HTML fixtures."""

import sys

import pytest
from check_site import PAGE_WORD_BUDGETS, main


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


def test_page_word_budgets_match_baseline():
    assert PAGE_WORD_BUDGETS == {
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


@pytest.mark.parametrize(
    ("route", "error"),
    [
        ("changelog/index.html", None),
        ("accelerator_results/index.html", None),
        ("index.html", "index.html: 1700 words, budget 330"),
        (
            "other/changelog/index.html",
            "other/changelog/index.html: height budget missing",
        ),
        (
            "other/accelerator_results/index.html",
            "other/accelerator_results/index.html: height budget missing",
        ),
    ],
)
def test_word_budget_exemptions_match_exact_routes(
    site, tmp_path, capsys, route, error
):
    site("<p>Notebook content.</p>")
    page = tmp_path / route
    page.parent.mkdir(parents=True, exist_ok=True)
    words = "word " * 1700
    page.write_text(f"<article><p>{words}</p></article>", encoding="utf-8")
    if error is None:
        main()
        assert f"{route}: 1700 words (exempt)" in capsys.readouterr().out
    else:
        with pytest.raises(SystemExit) as exc:
            main()
        assert str(exc.value) == error
