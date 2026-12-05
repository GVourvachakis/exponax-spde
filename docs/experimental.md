# Experimental

!!! warning "Hybrid SSA–SPDE scaffold"
    The SSA half-steps call Python. Each hybrid step returns to the host and
    the full time loop cannot be JIT-compiled. The spectral substep can be
    compiled separately.

This scaffold composes compartment updates with a spectral PDE step. For
exact reaction and diffusion substeps within Allen–Cahn, select the
[Allen–Cahn splitting scheme](noise_model.md#exact-flow-allencahn-splitting).

::: exponax_spde.strang_split_step

## Additive reaction–diffusion

`StochasticReactionDiffusion` accepts a pure pointwise reaction and provides
two experimental Wagner–Platen schemes alongside ETDRK. See the
[formulae, assumptions and verification results](higher_order_additive.md)
and the [reaction stepper API](steppers/reaction.md#additive-reactiondiffusion).

## Multilevel Monte Carlo

`exponax_spde.experimental.mlmc` estimates a scalar terminal payoff from a
stepper factory, an initial-field sampler and a payoff function. It runs the
allocation on the host and compiles batches of coupled paths. The sampler
and payoff operate in physical coordinates. Steppers share a spatial grid
and supply increments and their coarsening rule.

Up to 64 compiled path kernels are cached across calls by the identity of
ordinary `make_stepper`, `sample_initial` and `payoff` functions, together
with the time-grid and coupling parameters. Use pure callables. When a
value read from global state changes, create new function objects that
capture the new configuration. Hashable callable objects use their
equality and hash rules. Unhashable callables bypass the cross-call cache.

The default cost is the number of fine and coarse steps, not elapsed time.
Independent key namespaces separate payoff pilots, level-choice corrections
and the final estimate. `measured_costs=True` selects warmed timings instead.
The reported standard error is for sampling, not for the weak-tail bias.

The bias and variance budgets are respectively half the target and one
quarter of its square. If the population errors meet both budgets, their
combined RMSE is at most the target divided by the square root of two.
The weak-tail test assumes first-order weak convergence. It scales
correction means from level $j$ to level $\ell$ by $2^{j-\ell}$.
This is conservative when corrections decay faster asymptotically.
In the nonlinear Allen–Cahn accuracy study, corrected ETDRK2 achieved
RMSE divided by target of about 0.29–0.56. Pilot estimates do not guarantee
population bounds.
[Accuracy evidence](https://github.com/GVourvachakis/exponax-spde/issues/137#issuecomment-7423616520)

::: exponax_spde.experimental.mlmc

::: exponax_spde.experimental.MLMCResult

## Adaptive stepping

The proposed experimental `adaptive_rollout` advances one periodic
Allen–Cahn path. It selects a dyadic width from the current state before
drawing the noise, gathers the precomputed ETDRK1 coefficients, and uses
a tamed backstop at the minimum width. The output schedule is fixed
before compilation. Use `jax.vmap` over initial fields and keys for
ensembles. The parameter `delta` selects widths. It is not an error
tolerance, and no rejected-step resampling is provided.

The earlier matched-error timing was diagnostic. Direct adaptive
stepping was 2.05–2.45× and 3.19–3.68× as fast as tamed fixed stepping in
the stiff 1-D and 2-D cases, respectively. In the ordinary cases it was
0.69–0.92× as fast as untamed fixed. The ordinary coupled means of the
endpoint mean square were 3.3–4.2% below the fine fixed reference.
[Timing and bias evidence](https://github.com/GVourvachakis/exponax-spde/issues/33#issuecomment-7428730385)

!!! warning "Draft verification"
    The shared exact heat and geometric law gates pass. Public path tests
    match the width sequences and counters exactly and states within the
    float64 round-off bound. The supplied-step multiplicative comparison
    passes that bound. The corresponding 2-D additive bitwise gate still
    misses by a last-bit Fourier difference. The API remains a draft.
    Earlier specification errors are archived in the adaptive parity
    tables under `validation/`.

::: exponax_spde.experimental.adaptive_rollout

::: exponax_spde.experimental.AdaptiveRolloutResult
