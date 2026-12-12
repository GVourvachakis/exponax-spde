# Issue #188 W5 baseline

The 24 fingerprints in [the manifest](issue-188-w5-defaults.json) were
measured at `787c0395bcaedbdccb1133c09cb15cdc17c2bc34`, which has the same
source tree, `4b57fdceee843484150a2f612a8220a97dd322f5`, as the merge base
`93a7bc55298764d926941f976f196ca67158ba68`. The probe used locked dependencies
on CPU with float64 enabled. The manifest SHA-256 is
`b000893699d025dd45973b75f7d80e7401bfe751fab194f77dbbeb07962a8752`.

To reproduce it, set `BASE` to an installed checkout of that tree, `WICK`
to a checkout containing the registered W5 test helper, and `OUTPUT` to an
absolute path outside the checkouts. Run the following probe. The import
path takes the library from the baseline and the W5 fixture from the Wick
branch.

```bash
cd "$BASE"
PYTHONPATH="$BASE:$WICK/tests/test_stochastic:$BASE/tests/test_stochastic" \
  JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 .venv/bin/python - "$OUTPUT" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

import exponax_spde
from test_wick import _default_step

assert Path(exponax_spde.__file__).resolve().parent == Path.cwd() / "exponax_spde"
results = {}
for d in (1, 2):
    for order in (1, 2, 3, 4):
        for case in range(3):
            values = _default_step(d, order, case)
            results[f"{d}-{order}-{case}"] = hashlib.sha256(values.tobytes()).hexdigest()
Path(sys.argv[1]).write_text(json.dumps(results, indent=2) + "\n")
PY
```

[The companion states](issue-188-w5-default-states.json) store the same
float64 values as round-trippable JSON numbers. To regenerate them from
the probe, keep each `values.tolist()` under the same key and save them in
a `states` mapping with `python` and `platform` from
`platform.python_version()` and `platform.platform()`. The test verifies
the decoded bytes against the original manifest. It requires an exact
digest match in the recorded environment and a normwise relative bound
of `1e-12` on a different CPU platform or Python version with the same
dependencies.
