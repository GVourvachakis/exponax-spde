"""Wait for the public Pages site to serve the composed artifact."""

import argparse
import hashlib
import json
from http.client import IncompleteRead
from time import monotonic, sleep, time_ns
from urllib.request import urlopen


def verify(base, expected, *, timeout=600):
    deadline = monotonic() + timeout
    base = base.rstrip("/") + "/"
    file_list = expected["file_list"]
    if file_list != "manifest-files.sha256":
        raise ValueError(f"Unexpected artifact file list {file_list!r}")

    def read(path):
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("Public verification deadline expired")
        with urlopen(
            f"{base}{path}?pages_verify={time_ns()}", timeout=min(20, remaining)
        ) as response:
            return response.read()

    while True:
        try:
            for prefix in ("", "dev/"):
                manifest = json.loads(read(prefix + "manifest.json"))
                if manifest != expected:
                    raise ValueError(
                        f"{prefix or '/'}manifest.json differs: {manifest!r}"
                    )
                digest = hashlib.sha256(read(prefix + file_list)).hexdigest()
                if digest != expected["file_list_sha256"]:
                    raise ValueError(f"{prefix or '/'}{file_list} has SHA-256 {digest}")
            if monotonic() >= deadline:
                raise TimeoutError("Public verification deadline expired")
            return
        except (IncompleteRead, OSError, ValueError) as error:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Public Pages did not match the artifact: {error}"
                ) from error
            print(f"Waiting for Pages: {error}", flush=True)
            sleep(min(10, remaining))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("manifest", type=json.loads)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    verify(args.url, args.manifest, timeout=args.timeout)
    print("Public stable and development manifests and file lists match the artifact.")


if __name__ == "__main__":
    main()
