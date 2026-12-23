"""Execute the documented stepper examples in both JAX precision modes."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[2] / "docs/jit_steppers.md"


@pytest.mark.parametrize("x64", ["0", "1"], ids=["float32", "float64"])
def test_jit_stepper_examples(x64):
    blocks = re.findall(
        r"^```python[ \t]*\n(.*?)^```[ \t]*$",
        PAGE.read_text(encoding="utf-8"),
        flags=re.M | re.S,
    )
    assert len(blocks) == 3
    scope_checks = f"""
assert states.shape == (5, 1, 16)
assert u1.shape == u1_filtered.shape == (1, 16)
assert states.dtype == u1.dtype == jnp.float{64 if x64 == "1" else 32}
assert u1_filtered.dtype == u1.dtype
assert bool(jnp.all(jnp.isfinite(states))) and bool(jnp.all(jnp.isfinite(u1)))
assert bool(jnp.any(u1 != u0))
assert bool(jnp.allclose(u1_filtered, u1))
"""
    subprocess.run(
        [sys.executable, "-c", "\n\n".join([*blocks, scope_checks])],
        env={**os.environ, "JAX_ENABLE_X64": x64, "JAX_PLATFORMS": "cpu"},
        check=True,
        timeout=10,
    )


def test_reduction_map_tables_cover_every_block_and_arrow():
    source = PAGE.with_name("spde_map.md").read_text(encoding="utf-8")
    diagrams = re.findall(r"```mermaid\n(.*?)\n```", source, re.DOTALL)
    assert len(diagrams) == 4

    # Colour, destination and status of a block must agree.
    blocks = re.findall(r'(\w+)\["[^"]+"\]:::(\w+)', "\n".join(diagrams))
    rows = {
        name: (target, status)
        for target, name, status in re.findall(
            r'^\| \[[^\]]+\]\(([^)]+)\)\{data-model="(\w+)"\} \|.*\| ([^|]+) \|$',
            source,
            re.MULTILINE,
        )
    }
    assert sorted(rows) == sorted(name for name, _ in blocks)
    issue = "https://github.com/GVourvachakis/exponax-spde/issues/"
    for name, kind in blocks:
        target, status = rows[name]
        destination, wording = {
            "implemented": (("steppers/", "exact_results.md#"), "ince v"),
            "planned": ((issue,), "Planned for v"),
            "reference": (("reductions.md#",), "Reference only"),
        }[kind]
        assert target.startswith(destination) and wording in status, name

    # A solid arrow is a theorem or an exact identity.
    arrows = re.findall(r"(\w+)@(<?-->|-\.->)\|(\d+)\|", "\n".join(diagrams))
    links = {
        edge: (number, kind, target)
        for number, kind, target, edge in re.findall(
            r"^\| (\d+) \| [^|]+ \| ([^|]+) \| "
            r'\[[^\]]+\]\(reductions\.md#([^)]+)\)\{data-reduction-edge="(\w+)"\} \|$',
            source,
            re.MULTILINE,
        )
    }
    assert sorted(links) == sorted(edge for edge, _, _ in arrows)
    reductions = PAGE.with_name("reductions.md").read_text(encoding="utf-8")
    for edge, line, number in arrows:
        listed, kind, target = links[edge]
        row = next(r for r in reductions.splitlines() if f'id="{target}"' in r)
        assert listed == number
        assert (line != "-.->") == (kind in {"Theorem", "Exact"}) == ("| [T]" in row)
