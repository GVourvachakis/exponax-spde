# Security policy

Report suspected vulnerabilities through
[GitHub private vulnerability reporting](https://github.com/GVourvachakis/exponax-spde/security/advisories/new).
Include the affected version and enough detail to reproduce the issue privately.

## Supported versions

Security fixes are made for the latest minor release. Include the complete
installed version in a report.

## Security posture

See the [OpenSSF Scorecard results](https://scorecard.dev/viewer/?uri=github.com/GVourvachakis/exponax-spde)
for the repository's security checks. The OpenSSF Best Practices page will be
linked here once the project ID is available.

## Response and disclosure

The maintainer aims to acknowledge reports within seven days. Share further
findings privately while the impact and a fix are assessed. The maintainer will
coordinate disclosure and publication timing with the reporter.

## Verifying release artifacts

To verify a PyPI distribution, install `pypi-attestations` and run this command
with the downloaded filename as `FILE`.

```bash
pypi-attestations verify pypi \
  --repository https://github.com/GVourvachakis/exponax-spde "$FILE"
```

GitHub Releases provide a Sigstore bundle alongside each distribution. Download
both files, install `sigstore`, and set `TAG` to the corresponding release tag.

```bash
sigstore verify github --repository GVourvachakis/exponax-spde \
  --ref "refs/tags/$TAG" \
  --cert-identity "https://github.com/GVourvachakis/exponax-spde/.github/workflows/release.yml@refs/tags/$TAG" \
  --bundle "$FILE.sigstore.json" "$FILE"
```
