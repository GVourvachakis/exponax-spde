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


def test_reduction_map_links_cover_every_edge():
    source = PAGE.with_name("spde_map.md").read_text(encoding="utf-8")
    diagrams = re.findall(r"```mermaid\n(.*?)\n```", source, re.DOTALL)
    assert len(diagrams) == 4
    edges_by_diagram = [
        re.findall(r"(\w+)@(?:-->|-\.->)", diagram) for diagram in diagrams
    ]
    assert [len(edges) for edges in edges_by_diagram] == [4, 3, 3, 5]
    edges = [edge for diagram in edges_by_diagram for edge in diagram]
    links = re.findall(
        r'\]\(reductions\.md#([^)]*)\)\{data-reduction-edge="([^"]*)"\}', source
    )
    reductions = PAGE.with_name("reductions.md").read_text(encoding="utf-8")
    assert edges and sorted(edges) == sorted(edge for _, edge in links)
    assert len(edges) == len(set(edges))
    assert all(f'id="{target}"' in reductions for target, _ in links)
