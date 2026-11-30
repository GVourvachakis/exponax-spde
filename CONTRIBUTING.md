# Contributing

Use Python 3.12–3.14 and Poetry 2.5.2 to work on the development branch.
See the [contributor guide](https://gvourvachakis.github.io/exponax-spde/contributing/)
for the locked installation and the documentation build.

## Release checklist

1. Confirm the version and dated entry in `CHANGELOG.md` match the release.
2. Push the annotated tag after the release PR checks pass. The Release workflow
   builds the distributions, smoke-tests the wheel, and requests approval for
   TestPyPI. Final versions also require approval for PyPI.
3. After PyPI publication, verify the distributions against PyPI and the Sigstore
   bundles in the GitHub Release draft. Check the notes against `CHANGELOG.md`.
   See [artifact verification](SECURITY.md#verifying-release-artifacts).
4. Publish the draft once these checks pass. This triggers Zenodo for final releases.
