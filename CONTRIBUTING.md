# Contributing

Use Python 3.12–3.14 and Poetry 2.5.2 to work on the development branch.
See the [contributor guide](https://gvourvachakis.github.io/exponax-spde/contributing/)
for the locked installation and the documentation build.

## Report a problem or suggest a feature

Use the [GitHub issue forms](https://github.com/GVourvachakis/exponax-spde/issues/new/choose)
for bugs and feature requests. Follow the [security policy](SECURITY.md) to
report vulnerabilities privately.

## Submit a change

1. Work on a branch in your fork or in this repository.
2. Open a pull request against `main` and describe the change and its evidence.
3. Keep the branch up to date and pass these nine required checks.

   | Workflow | Required checks |
   | --- | --- |
   | CI | `lint`, `test (3.12)`, `test (3.13)`, `test (3.14)`, `test-float32`, `test-python-floor` |
   | Documentation | `build` |
   | CodeQL | `Analyze (python)`, `Analyze (actions)` |

4. The maintainer reviews and merges the pull request.

### Tests and numerical evidence

Add tests in `tests/` for new or changed behaviour. Support numerical claims
with frozen verification tests or reproducible notebook evidence. Keep all
v8.7 fingerprints unless the change is intended and recorded with its
numerical evidence.

The project meets the [OpenSSF Best Practices passing criteria](https://www.bestpractices.dev/projects/17335).

### Coding standards

Run Ruff through `poetry run pre-commit run --all-files`. Use Conventional
Commits and Google-style docstrings. Use exponax's public API. The documented
subclass hooks and nonlinear dispatch used by `exponax_spde.bounded` are the
only exceptions described in [AGENTS.md](AGENTS.md).

If you strip notebooks with nbstripout, pass --keep-id;
the docs checks rely on notebook cell IDs.

### Unreleased documentation

Label pages and sections describing features not yet on PyPI
**New in X.Y.Z (unreleased)**. Keep installation instructions on the
latest PyPI release until X.Y.Z ships.

### Documentation versions

The Documentation workflow builds the latest published, non-prerelease GitHub
tag at the site root with the tag's lock and scripts. Its version must match
PyPI. It builds development from `main` under `/dev/`. Pull requests render
static copies and run the development notebook smoke presets separately.
A probe runs full presets only for added or changed notebooks. Copy its
measured times into the committed shard baseline and recompute the
longest-first assignment before merging.
See the [notebook cap table](.github/scripts/pages_timing.py) for smoke
and full execution limits. Job summaries flag times above 75% of a cap.
On deploying events, three parallel development jobs each install the lock
once and execute the full presets in their committed longest-first assignment.
Every notebook gets a provenance and timing manifest. Rendering consumes only
the verified copies. Total full execution may take at most 45 minutes and
each shard at most 20 minutes elapsed. New gallery notebooks must fit the
quick or standard class, with a smoke preset of at most 30 seconds.

Ordinary pushes reuse the verified stable build when the tag commit, lock and
build schema are unchanged.
Dispatch rebuilds the stable copy. Release publication dispatches from `main`,
so later pushes can reuse that build. Keep existing page paths
and anchors when changing navigation. If a later PR moves a page, leave a
redirect stub at the old path. Stable URLs must not redirect to development.

## Release checklist

1. Confirm the version and dated entry in `CHANGELOG.md` match the release.
2. Push the annotated tag after the release PR checks pass. The Release workflow
   builds the distributions, smoke-tests the wheel, and requests approval for
   TestPyPI. Final versions also require approval for PyPI.
3. After PyPI publication, verify the distributions against PyPI and the Sigstore
   bundles in the GitHub Release draft. Check the notes against `CHANGELOG.md`.
   See [artifact verification](SECURITY.md#verifying-release-artifacts).
4. Publish the draft once these checks pass. This triggers Zenodo for final releases.
5. Follow the Documentation run started by **Publish release documentation**
   from `main`. It succeeds when the live root and `/dev/` manifests and file
   lists match the uploaded artifact. Check that the stable manifest names the
   new tag. Wait for the release's Documentation run to finish before pushing
   to `main`, because a new push cancels an in-progress Pages run.
   If the run fails or the live tag is stale, dispatch **Documentation**
   on `main` with both inputs blank and verify again.
   [actions/deploy-pages#383](https://github.com/actions/deploy-pages/issues/383)
6. Read the published description on PyPI, Zenodo, GitHub and the documentation
   site. Each must describe the new version and the same equations. PyPI shows
   the `README.md` of the uploaded files, so an error there is corrected in the
   next release. Zenodo copies the abstract in `CITATION.cff` when the release is
   published, so the abstract says what is new in this version before the tag.
   For v0.8.0, retain the v0.7 summary and add the v0.8 summary. The record owner
   can edit a published description without a new version and update `CITATION.cff`.
   The description on the GitHub repository page is edited by hand. Publish each
   edit and read that page again. Record the release tag and the final result
   for each of the four pages in a comment on the release pull request.

To roll back the site, dispatch **Documentation** from `main` and supply the
previous manifest's `development_sha` as `dev_ref` and its `stable_tag` as
`stable_tag`. The rollback checks the anchor baseline recorded at `dev_ref`
and still crawls links if that commit has no baseline. Confirm that both
manifests name that pair. The workflow rechecks the current latest release
before deployment, even for a rollback. A new deployment event supersedes an
in-progress deployment. A completed rollback lasts until the next deploying event.
