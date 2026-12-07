"""Check the notebook artifact contract and the gallery figure inputs."""

from base64 import b64encode
from io import BytesIO
from pathlib import Path
from time import time
from types import SimpleNamespace

import nbformat
import pages_notebooks
import pytest
from build_docs import gallery_thumbnail
from notebook_html import on_page_content
from pages_notebooks import read_manifest, record, run_shard, verify_shards
from pages_timing import SHARD_BASELINE, SHARDS
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def test_shards_are_longest_first():
    bins = [[], [], []]
    loads = [0.0, 0.0, 0.0]
    for name in sorted(SHARD_BASELINE, key=SHARD_BASELINE.get, reverse=True):
        index = min(range(3), key=loads.__getitem__)
        bins[index].append(name)
        loads[index] += SHARD_BASELINE[name]
    assert tuple(map(tuple, bins)) == SHARDS


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    root, output = tmp_path / "source", tmp_path / "artifacts"
    output.mkdir()
    monkeypatch.setattr(
        pages_notebooks,
        "identity",
        lambda _: {"source_sha": "source", "lock_sha256": "lock", "preset": "full"},
    )
    paths = []
    for name in SHARD_BASELINE:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
        paths.append(path)
    for i in range(1, 4):
        run_shard(root, output / f"docs-shard-{i}", i, time() - 3, lambda *_: 0.25)
    return root, output, paths


def test_verified_copies_are_selected_by_path(artifacts):
    root, output, paths = artifacts
    copies = verify_shards(root, output, paths)
    assert sorted(copies) == sorted(SHARD_BASELINE)
    for path in paths:
        name = path.relative_to(root).as_posix()
        assert copies[name].read_text() == name


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("extra shard", "notebook shard artifacts"),
        ("extra manifest", "unexpected files"),
        ("missing manifest", "No such file"),
        ("wrong path", "mismatched notebook manifest"),
        ("wrong source", "mismatched notebook manifest"),
        ("wrong lock", "mismatched notebook manifest"),
        ("wrong preset", "mismatched notebook manifest"),
        ("changed copy", "modified notebook"),
        ("failed notebook", "Failed, over-budget"),
        ("notebook cap", "over-budget"),
        ("invalid time", "Invalid notebook"),
        ("shard cap", "exceeded 1200s"),
        ("impossible total", "exceed shard"),
        ("full cap", "Summed full notebook"),
    ],
)
def test_reject_incomplete_or_unverified_artifacts(
    artifacts, monkeypatch, mutation, message
):
    root, folder, paths = artifacts
    shard = folder / "docs-shard-1"
    copy = shard / "cahn_hilliard_cook_nucleation.ipynb"
    manifest_path = copy.with_suffix(".json")
    manifest = read_manifest(manifest_path)
    match mutation:
        case "extra shard":
            (folder / "docs-shard-4").mkdir()
        case "extra manifest":
            record(shard / "extra.json", manifest)
        case "missing manifest":
            manifest_path.unlink()
        case "changed copy":
            copy.write_text("changed")
        case "wrong path":
            record(manifest_path, {**manifest, "path": SHARDS[1][0]})
        case "wrong source":
            record(manifest_path, {**manifest, "source_sha": "other"})
        case "wrong lock":
            record(manifest_path, {**manifest, "lock_sha256": "other"})
        case "wrong preset":
            record(manifest_path, {**manifest, "preset": "smoke"})
        case "failed notebook":
            record(manifest_path, {**manifest, "status": "failed"})
        case "notebook cap":
            record(manifest_path, {**manifest, "duration_seconds": 601})
        case "invalid time":
            record(manifest_path, {**manifest, "duration_seconds": float("nan")})
        case "shard cap":
            record(shard / "shard.json", {"shard": 1, "elapsed_seconds": 1201})
        case "impossible total":
            record(shard / "shard.json", {"shard": 1, "elapsed_seconds": 0.125})
        case "full cap":
            monkeypatch.setattr(pages_notebooks, "FULL_SECONDS", 1)
    with pytest.raises((ValueError, FileNotFoundError), match=message):
        verify_shards(root, folder, paths)


def test_shard_continues_after_notebook_failure(artifacts):
    root, output, _ = artifacts

    def execute(_target, path, _limit):
        if path.name.startswith("ks_"):
            raise SystemExit("test failure")
        return 0.1

    extra = output / "test-shard"
    run_shard(root, extra, 3, time() - 1, execute)
    assert read_manifest(extra / "ks_roughening.json")["status"] == "failed"
    assert not (extra / "ks_roughening.ipynb").exists()
    assert read_manifest(extra / "quickstart.json")["status"] == "success"


def test_gallery_style_and_thumbnail_text():
    styles = set()
    gallery = (ROOT / "docs/gallery.md").read_text(encoding="utf-8")
    for name in SHARD_BASELINE:
        notebook = nbformat.read(ROOT / name, as_version=4)
        style = [c for c in notebook.cells if c.id == "gallery-style-v1"]
        assert len(style) == 1 and style[0].cell_type == "code"
        styles.add(style[0].source)
        alt = notebook.metadata.gallery_thumbnail
        assert notebook.metadata.figure_alt.count(alt) == 1
        assert f"![{alt}](images/gallery/{Path(name).stem}.png)" in gallery
    assert len(styles) == 1


def test_thumbnail_crops_and_static_placeholder_agrees_in_size(tmp_path):
    source = BytesIO()
    Image.new("RGB", (192, 480), "#0072B2").save(source, format="PNG")
    target = tmp_path / "thumb.png"
    gallery_thumbnail(target, b64encode(source.getvalue()))
    with Image.open(target) as thumbnail:
        assert thumbnail.size == (384, 216)
        assert thumbnail.getpixel((192, 108)) == (0, 114, 178)
    gallery_thumbnail(target, None)
    with Image.open(target) as preview:
        assert preview.size == (384, 216)
        assert preview.getpixel((0, 0)) != (0, 114, 178)


def test_style_cell_does_not_create_a_public_anchor():
    page = SimpleNamespace(file=SimpleNamespace(src_uri="examples/quickstart.ipynb"))
    html = (
        '<div id="cell-id=1"></div>'
        '<div id="cell-id=gallery-style-v1"></div>'
        '<div id="cell-id=2"></div>'
    )
    rendered = on_page_content(html, page=page, files=None)
    assert 'id="cell-id=1"' in rendered
    assert 'id="cell-id=2"' in rendered
    assert "gallery-style-v1" not in rendered
