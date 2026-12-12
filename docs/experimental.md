# Experimental

`mlmc`, `adaptive_rollout`, `wrap_additive` and their result types are
experimental. Their signatures and behaviour may change without deprecation.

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

The experimental `adaptive_rollout` advances one periodic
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

Fixed-width and batched comparisons preserve the accepted step decisions
and counters exactly. States agree within a pre-registered float64
round-off bound across the gathered and public ETDRK1 implementations.
Earlier bitwise misses across these distinct code paths are historical
specification errors, not current gates. The shared exact heat and
geometric law checks still pass.

In the stiff 1-D diagnostic, all 1,024 paths completed for each noise law.
The terminal second and fourth moments were within one combined standard
error of the independent fine reference. This is diagnostic evidence for
the tested model, not an error-control guarantee.

::: exponax_spde.experimental.adaptive_rollout

::: exponax_spde.experimental.AdaptiveRolloutResult

## Generic additive wrapper

`wrap_additive(stepper, sigma=..., mean_noise=...)` accepts exponax's scalar,
periodic `GeneralLinearStepper` or `GeneralPolynomialStepper`. Specify whether
to force the mean explicitly.
Use `noise_spectrum` to choose spectral weights. The default is Matérn with
exponent 1. This is a finite-grid update. Its exact law does not guarantee
a well-defined continuum field for rough spectra.

The wrapper advances the deterministic field and adds an exact Gaussian
Ornstein–Uhlenbeck convolution. With symbol $A_k$, its raw rFFT increment
has power $N^d\sigma^2 q_k h\varphi_1(2h\mathrm{Re}\,A_k)/\Delta x^d$.
Self-conjugate bins are real. In $d$ dimensions exponax counts the constant
coefficient **$d$ times**, so the DC eigenvalue is $d a_0$. An explicit
`linear_symbol` must match the stock stepper. Its DC and, on even grids,
Nyquist planes must have conjugate symmetry. Use odd grids for odd derivatives
when the even-grid symbol is incompatible.

On a 1-D grid `Modes(reflect=False)` stores the pair $k,-k$ once, at
$|k|$, with the same power used by `StochasticDiffusion`. Interior bins
have two real coordinates and DC and even Nyquist have one.

The result has keyed physical and Fourier steps. Replay with a supplied
raw rFFT increment, or coarsen consecutive kicks with the modal propagator
for their remaining time. At zero intensity the keyed upper-level calls
use the original deterministic step directly.

The transition is exact **for the linear system**. The polynomial wrapper
uses the stock deterministic ETDRK step plus exact stochastic convolution,
following the convolution idea of exponential Euler. It does not add
stochastic order to the nonlinear update. The logistic order verification
is deterministic, and the smooth-noise coupled refinement is diagnostic.
No stochastic rate is established for this wrapper.
[Da Prato and Zabczyk, ch. 5](https://doi.org/10.1017/CBO9781107295513) ·
[Lord, Powell and Shardlow, ch. 10](https://doi.org/10.1017/CBO9781139017329) ·
[Jentzen and Kloeden (2009)](https://doi.org/10.1098/rspa.2008.0325)

::: exponax_spde.experimental.wrap_additive

::: exponax_spde.experimental.StochasticGenericStepper

## Lattice counterterm

**New in 0.6.1 (unreleased).** Compute the exact stationary point variance
for a stable periodic reference. The two-dimensional subtraction uses
the noise profile's limiting power. In three dimensions the record gives
the variance alone. See the [normalisation and Wick drift example](steppers/reaction.md#finite-lattice-wick-drifts).

::: exponax_spde.experimental.lattice_counterterm
