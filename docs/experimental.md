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

The default cost is the number of fine and coarse steps, not elapsed time.
Independent key namespaces separate payoff pilots, level-choice corrections
and the final estimate. `measured_costs=True` selects warmed timings instead.
The reported standard error is for sampling, not for the weak-tail bias.

The bias and variance budgets are respectively half the target and one
quarter of its square. If the population errors meet both budgets, their
combined RMSE is at most the target divided by the square root of two.
The pilot estimates, especially the first-order weak-tail heuristic, do not
guarantee those population bounds.

::: exponax_spde.experimental.mlmc

::: exponax_spde.experimental.MLMCResult
