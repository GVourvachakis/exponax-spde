# AGENTS.md — exponax-spde

## Purpose

exponax-spde adds stochastic PDE (SPDE) steppers on top of `exponax` (Felix Koehler, MIT
licence). The main stepper, `StochasticAllenCahn`, uses exponential Euler–Maruyama with
additive or multiplicative Q-Wiener noise and optional taming and Milstein correction.
The utilities cover rollouts, ensembles, the structure factor, Richardson extrapolation
and a Strang-split hybrid scaffold. Deterministic behaviour must agree with `exponax`.

## Layout

- `exponax_spde/stepper/` contains the SPDE steppers and their private shared base.
- `exponax_spde/_rollout.py`, `_diagnostics.py` and `_splitting.py` contain the
  stochastic utilities. `exponax_spde/_warnings.py` defines the warning classes.
- `exponax_spde/nonlin_fun/_tamed_polynomial.py` contains the tamed polynomial nonlinearity.
- `tests/test_stochastic/` contains the SPDE tests.
- `validation/validate_stochastic_allen_cahn.ipynb` is the validation notebook. Strip
  outputs and execution counts before committing.
- `docs/` contains documentation and images.
- `scratch/` is the local, git-ignored working area. Never commit it.

## Commands

- Use Poetry 2.5.2 with the committed lock. Build the in-project `.venv` with
  `POETRY_VIRTUALENVS_IN_PROJECT=true poetry install --all-extras`.
  Use `.venv/bin/python` in VS Code and select the Jupyter kernel
  "Python (exponax-spde)". CI uses the lock for standard test runs and hash-pinned
  lowest-direct requirements for the floor run.
- Install hooks with `poetry run pre-commit install --hook-type pre-commit --hook-type commit-msg`.
- Lint and format with `poetry run pre-commit run --all-files`.
- Run fast tests with `JAX_ENABLE_X64=1 poetry run pytest -m "not slow" -q`.
- Run one pytest or JAX-heavy job at a time. Finish environment builds before running tests.
- Run heavy jobs in a memory-limited process scope with swap disabled, using
  a cap of about 60% of physical RAM. Run the full suite in that scope with
  `JAX_ENABLE_X64=1 poetry run pytest -q`. Slow tests are marked `@pytest.mark.slow`.
- Keep each new or changed fast test within 10 s and 1.5 GiB peak RSS. Keep each slow
  test within 120 s and 4 GiB peak RSS. Measure with `pytest --durations` and
  `/usr/bin/time -v` on targeted selections under the cap.
- Chunk Monte Carlo sampling and accumulate statistics without materialising
  an array of shape `(M, T, ...)`. Verify JAX features on the 0.6.2 CI floor.

## Git and GitHub

- Use one branch per task, cut from an up-to-date main. Use `fix/issue-<n>-<slug>`,
  `chore/<slug>`, `docs/<slug>` or `feat/<slug>`.
- Use Conventional Commits. The commit-msg hook rejects other formats.
- Do not push, open pull requests, comment on issues, merge, tag or release unless the
  current task explicitly allows it. Never force-push main or rewrite published history.
- When closing a PR or issue that completes a checklist item, update the item in
  the issue body and tracking comments in the same step.
- Never commit `scratch/`, notebook outputs, credentials or large binaries.

## Code conventions

- Convert both JAX array operands with `np.asarray` for `pytest.approx` assertions.
  Leave Python scalar operands as scalars.
- Keep traced JAX code free of Python side effects and global RNG state. Thread
  `jax.random` keys explicitly.
- Author notebook Markdown from raw strings or files. Python string escape
  processing can corrupt LaTeX commands such as `\tilde` and `\frac`.
- Write operator names as `\mathrm{Re}`, because GitHub rejects `\operatorname`. Put a
  thin space before a variable without parentheses, as in `\mathrm{Re}\,A`.
- GitHub drops a backslash before punctuation inside `$...$` and `$$...$$`, so `\,`
  becomes a comma. In issues, pull requests and preregistrations use `\thinspace`,
  `\lbrace`, `\rbrace` and `\Vert`, and put display equations in a `math` code block.
- Steppers are `equinox.Module`s. Declare configuration that drives Python branching
  static and precompute spectral arrays in `__init__`.
- Use quoted jaxtyping shape annotations such as `Float[Array, "1 *N"]`. Ruff UP037 is
  ignored globally and F821 is ignored per file for this reason. Keep the quotes and
  these ignores. Add new modules that use shape strings to the per-file ignores.
- Library code must avoid private exponax attributes such as `_integrator._exp_term`
  and `_coef_1`. Import only from exponax's public API. Never copy or re-export
  exponax code. Propose deterministic changes upstream.
- Exception for `exponax_spde.bounded` only: it may call exponax's documented
  `_build_linear_operator` and `_build_nonlinear_fun` subclass hooks and a parent
  nonlinear function's `__call__` through a duck-typed context. The half-sample
  mirror tests in `tests/test_stochastic/test_bounded.py::test_bounded_mirrored_deterministic_equivalence`
  guard those calls against upstream changes. No other private access is covered.
- Store the linear operator and use `expm1`-based phi functions with gradient-safe
  `jnp.where`. Never recover the operator with `log(exp(L*dt))`.

## Numerical-correctness rules (mandatory)

- Keep physverify in the test extra (`>=0.10.0,<0.11`). Run solvers under JIT in
  float64 and pass only host NumPy arrays of final errors or statistics to physverify.
  Keep physverify out of runtime and traced JAX code. Use `check_order_mc` only
  with independent paths across step sizes. Couple the scheme and reference
  within each path. The shared-path paired bootstrap remains the primary gate.
- Derive verification references from the physics and keep standard-error-based checks
  primary. Verification tests use only the public `exponax_spde` API and installed
  `exponax`.

- Match the fingerprint hashes exactly within the same environment. After changing the
  locked environment, compare the arrays case by case and require a normwise relative
  difference of at most `1e-12`: divide the maximum absolute difference by the maximum
  absolute reference value in that case. An all-zero reference must match exactly.
  Report the maximum absolute difference. Never gate on elementwise relative difference.

- Back every variance, scaling or convergence-order claim with a statistical test
  against an analytical reference. Include the derivation in the test docstring.
  Where a covariance can be computed without sampling, that check is the gate
  for covariance and sampled moments only confirm the random-number path.
- Use two-sided acceptance bands for convergence orders. For Monte Carlo slopes,
  require the paired-bootstrap confidence interval to lie inside the prescribed band.
- Test changes to stochastic update formulas against an independent NumPy oracle
  using the same supplied increment and an independent deterministic reference.
- Derive every Δt and N factor in reference values. Never calibrate a reference to
  observed output.
- Use fixed PRNG keys. Keep the five-SE agreement and strong-order bands
  as hard gates. Assert and report an observed relative SE of at most 4%.
  Plan new checks for a relative SE of 2.5%.
- Use the exact CV when the sampled law is known. A real Gaussian square
  (including spatial means, DC and even-grid Nyquist in 1-D) has CV √2.
  A squared circular complex Gaussian modulus has CV 1. A real Gaussian
  square needs 3,200 paths for 2.5% relative SE.
- For statistics of unknown law, including squared strong errors, use an
  independent pilot of at least 1,024 paths. Compute a one-sided 95% bootstrap
  upper bound for the pilot CV from 2,000 fixed-seed resamples of whole paths.
  Size from that bound and use the delta method for RMS. Record the pilot
  and calculation in the design note.
- For five-SE must-pass detection gates, size the sample for 99.9% power
  using ceil(((5 + 3.09) × CV)²), rounding up to a batch. Use the 90% rule
  with 1.28 only for rows allowed to be INCONCLUSIVE. The pilot CV is the
  contrast SD divided by the magnitude of the independently predicted effect.
- For the notebook spectrum t-verdict, use at least 64 independent groups.
  Size each family so its Bonferroni t critical value times the pilot
  SE is at most 80% of the predeclared resolution for every checked mode.
- Freeze sizes and keys in the design. Use fresh production keys after a
  pilot. If a row used the wrong power rule, resize it and the rows sharing
  that rule once under the correct rule with fresh keys. Preserve and disclose
  the prior results. Report any remaining inconclusive result.
- Record maintainer approval only by quoting a decision line from the prompt.
  Treat review comments as change requests.
- Couple Brownian paths for strong-convergence tests by combining fine increments into
  coarse increments with the scheme's propagation weights.
- With `scheme="etdrk"`, `sigma=0` and taming off, Allen–Cahn must match
  `exponax.stepper.reaction.AllenCahn` at the same `order`. Pass `order` explicitly.
  The exponax default is 2.
- Document each feature's noise regularity requirements. Milstein needs trace-class
  noise (`alpha > d/2`). The continuum Allen–Cahn model with additive white noise in
  `d >= 2` requires renormalisation.
- Cite literature with verified DOIs. Never invent or guess a reference.

## Code Review Rules

- Flag any Δt in a noise amplitude that is later multiplied by a time-integrated variance.
- Flag tests with Δt or N factors absent from the derivation in the test docstring.
- Flag uncoupled convergence tests and new uses of private exponax attributes.
- Flag citations without a verified DOI.
