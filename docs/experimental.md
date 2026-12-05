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
correction means from level $j$ to level $\\ell$ by $2^{j-\\ell}$.
This is conservative when corrections decay faster asymptotically.
In the nonlinear Allen–Cahn accuracy study, corrected ETDRK2 achieved
RMSE divided by target of about 0.29–0.56. Pilot estimates do not guarantee
population bounds.
[Accuracy evidence](https://github.com/GVourvachakis/exponax-spde/issues/137#issuecomment-7423616520)

::: exponax_spde.experimental.mlmc

::: exponax_spde.experimental.MLMCResult
