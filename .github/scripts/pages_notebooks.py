"""Record and verify the full-preset copies exchanged by the Pages jobs."""

import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path
from time import monotonic, time

from pages_timing import (
    CLASS_SECONDS,
    FULL_SECONDS,
    NOTEBOOK_CLASSES,
    SHARD_SECONDS,
    SHARDS,
)


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def identity(root):
    return {
        "source_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        "lock_sha256": digest(root / "poetry.lock"),
        "preset": "full",
    }


def record(file, data):
    file.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def changed_notebooks(root, base):
    base = subprocess.check_output(
        ["git", "merge-base", base, "HEAD"], cwd=root, text=True
    ).strip()
    changes = subprocess.check_output(
        [
            "git",
            "diff",
            "--name-only",
            "--diff-filter=AMR",
            "-z",
            base,
            "HEAD",
            "--",
            ":(glob)examples/*.ipynb",
            ":(glob)validation/*.ipynb",
        ],
        cwd=root,
    )
    return [name.decode() for name in changes.split(b"\0") if name]


def run_notebooks(root, output, names, execute):
    output.mkdir()
    source = identity(root)
    failed = []
    for name in names:
        path = root / name
        target = output / path.name
        began = monotonic()
        try:
            shutil.copyfile(path, target)
            elapsed = execute(target, path, CLASS_SECONDS[NOTEBOOK_CLASSES[path.stem]])
        except (OSError, SystemExit) as error:
            elapsed = monotonic() - began
            target.unlink(missing_ok=True)
            print(error, flush=True)
            status = "failed"
            failed.append(name)
        else:
            print(f"{path.name} executed in {elapsed:.2f}s", flush=True)
            status = "success"
        record(
            target.with_suffix(".json"),
            {
                **source,
                "path": name,
                "duration_seconds": elapsed,
                "status": status,
                "executed_sha256": digest(target) if status == "success" else None,
            },
        )
    return failed


def run_shard(root, output, number, started, execute):
    # A rollback can select a source commit before newer notebooks existed.
    names = [name for name in SHARDS[number - 1] if (root / name).is_file()]
    run_notebooks(root, output, names, execute)
    record(
        output / "shard.json", {"shard": number, "elapsed_seconds": time() - started}
    )


def duration(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid notebook or shard duration: {value!r}")
    return value


def read_manifest(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_shards(root, artifacts, notebooks):
    source = identity(root)
    expected = {p.relative_to(root).as_posix() for p in notebooks}
    groups = tuple(
        tuple(name for name in shard if name in expected) for shard in SHARDS
    )
    assigned = [name for shard in groups for name in shard]
    if sorted(assigned) != sorted(expected):
        raise ValueError(
            "Committed shard assignment does not cover the source notebooks"
        )
    if {p.name for p in artifacts.iterdir()} != {
        f"docs-shard-{i}" for i in range(1, len(SHARDS) + 1)
    }:
        raise ValueError("Missing or unexpected notebook shard artifacts")
    copies = {}
    total = slowest = 0.0
    for i, shard in enumerate(groups, 1):
        folder = artifacts / f"docs-shard-{i}"
        shard_manifest = read_manifest(folder / "shard.json")
        elapsed = duration(shard_manifest["elapsed_seconds"])
        if shard_manifest["shard"] != i or elapsed > SHARD_SECONDS:
            raise ValueError(
                f"Shard {i} has invalid identity or exceeded {SHARD_SECONDS}s"
            )
        slowest = max(slowest, elapsed)
        files = {"shard.json"}
        execution = 0.0
        for name in shard:
            copy = folder / Path(name).name
            manifest_path = copy.with_suffix(".json")
            files.update((copy.name, manifest_path.name))
            manifest = read_manifest(manifest_path)
            if (
                name in copies
                or manifest.get("path") != name
                or any(manifest.get(field) != value for field, value in source.items())
            ):
                raise ValueError(f"Duplicate or mismatched notebook manifest: {name}")
            seconds = duration(manifest["duration_seconds"])
            if (
                manifest.get("status") != "success"
                or seconds > CLASS_SECONDS[NOTEBOOK_CLASSES[copy.stem]]
                or not copy.is_file()
                or digest(copy) != manifest.get("executed_sha256")
            ):
                raise ValueError(f"Failed, over-budget or modified notebook: {name}")
            execution += seconds
            copies[name] = copy
        if {p.name for p in folder.iterdir()} != files:
            raise ValueError(f"Missing or unexpected files in shard {i}")
        if execution > elapsed:
            raise ValueError(f"Notebook durations exceed shard {i}'s elapsed time")
        total += execution
    if total > FULL_SECONDS:
        raise ValueError(f"Summed full notebook execution exceeded {FULL_SECONDS}s")
    print(f"Verified {len(copies)} full notebook copies")
    print(f"Notebook execution: {total:.2f}s of {FULL_SECONDS}s summed.")
    print(f"Slowest shard: {slowest:.2f}s of {SHARD_SECONDS}s elapsed.")
    return copies
