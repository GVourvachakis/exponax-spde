# Experimental

`mlmc`, `adaptive_rollout` and the polynomial form of `wrap_additive`
remain experimental. Their signatures and behaviour may change.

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

## Preconditioned invariant-measure sampler

The experimental PreconditionedSampler approximates the invariant law of a
one-dimensional periodic gradient SPDE with additive space–time white noise.
The pointwise drift must be globally Lipschitz, with Lipschitz constant below
the smallest retained eigenvalue of the positive diffusion and damping
operator. Cubic drifts such as Allen–Cahn are outside this scope.

The sampler applies the inverse of that operator as a preconditioner.
Positive damping permits a random mean. With a fixed mean the sampler
removes the zero mode of the drift and noise and holds the mean constant.
It uses the same Gaussian draw for the next latent state and the
postprocessed sample, following Eq. (30) of
[Bréhier, Busnot Laurent, Debussche and Vilmart (2025)](https://arxiv.org/abs/2512.17714).
[Bréhier and Vilmart (2016)](https://doi.org/10.1137/15M1021088) analyse
an earlier postprocessed method.

Continue a chain with the returned latent state and a fresh key. The step
size controls the sampler. Samples carry no physical time and do not give
transition estimates or physical time correlations.
[Registered checks](https://github.com/GVourvachakis/exponax-spde/blob/d95d53ff0b5393121f0001e401cf28ce71d79f45/validation/preregistrations/issue-57.md)

::: exponax_spde.experimental.PreconditionedSampler

## Stiff Oregonator kinetics

The Oregonator's experimental [split scheme](steppers/reaction.md#stiff-reaction-splitting)
uses pointwise reaction substeps, exact diffusion and one supplied increment.
It supports constant illumination.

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
Independent key namespaces separate the pilots on the coarsest level, the
coupled pilots and the final estimate. `measured_costs=True` selects warmed
timings instead. The counts and costs in the result do not include the
pilots, which can dominate the work at moderate targets. Lower `pilot_paths`
to reduce them.

The bias and variance budgets are respectively half the target and one
quarter of its square. If the population errors meet both budgets, their
combined RMSE is at most the target divided by the square root of two.

The bias left by the finest level $L$ is estimated from the last three
corrections. With their pilot means $m_\ell$, variances $v_\ell$ and $M$ pilots,

$$
B=\frac{1.1}{2^\alpha-1}\max_{L-2\le\ell\le L}
\left(|m_\ell|+2\sqrt{v_\ell/M}\right)2^{-\alpha(L-\ell)}.
$$

The weak rate $\alpha$ is fitted to the same three values and kept between 1/2
and 1. A rate near 1/2 occurs for averages of gradients under space–time white
noise until the step resolves the highest mode. The finest level is therefore
at least three. The estimate is a heuristic, not a guarantee, because no finite
set of levels excludes a later change of the error.
[Giles (2015)](https://doi.org/10.1017/S096249291500001X), Section 3

The reported standard error is for sampling only. `interval` widens the
sampling interval by the bias estimate. Two more values describe the pilots:

- `consistency` compares each approximation as fine and as coarse member of a
  pair. A value above one is unlikely if both have the law of the stepper, and
  gives a warning. Very few pilots can also cause it.
- `kurtosis` is the largest kurtosis of a correction. Above 100 the variances
  from the default 2,048 pilots have a relative standard error above 22%, and
  `mlmc` warns. Multiplicative noise can give such heavy tails.

The method needs a finite variance of the payoff on every level, and samples
that represent it. With a superlinear drift such as $-u^3$, an untamed explicit
step has rare paths that leave the stable range. They are far too rare to be
sampled, but they can dominate the exact moments. Hutzenthaler, Jentzen and
Kloeden (2013) prove for the Euler method that these moments diverge as the step
decreases (Theorem 2.1), and with them the expected error of multilevel Monte
Carlo (Corollary 5.2). For $dX=-X^5\,dt$ with a normal initial value the estimate
itself diverges with probability one (Theorem 4.1). It can look converged on the
first levels. They prove convergence for a tamed Euler method (Proposition 6.2).
The proof covers stochastic differential equations, not the exponential schemes
of this package. Use a tamed or split scheme for such drifts.
[Hutzenthaler, Jentzen and Kloeden (2013)](https://doi.org/10.1214/12-AAP890)

The registered gates cover additive noise in double precision, on two linear
equations and a tamed cubic one with exactly known laws. The expected squared
error was 0.28 to 0.31 times the squared target. The 95% interval contained the
exact value in 1,848, 1,867 and 1,850 of 1,884 runs. Multiplicative noise is
outside the gates. In 120 runs for each scheme, the kurtosis warning appeared in
42 with Euler–Maruyama and in 118 with Milstein steps. The M1 · Corrected
deterministic reference and bias rule PASS supersedes the archived fixture C
reference failure. [Validation evidence](validation_evidence.csv) ·
[Registration](https://github.com/GVourvachakis/exponax-spde/blob/main/validation/preregistrations/issue-169.md)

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

Use `experimental.wrap_additive` for exponax's scalar, periodic
`GeneralPolynomialStepper`. Specify the noise amplitude and mean switch
explicitly. Spectral weights, raw rFFT increments, replay and coarsening
follow the [linear wrapper's conventions](steppers/linear.md#wrap-additive).

For a stock `GeneralLinearStepper`, use the core
[wrap_additive](steppers/linear.md#wrap-additive). Through v0.8.x the
experimental function still accepts linear steppers with a deprecation
warning for linear steppers only. From v0.9.0 the experimental
function accepts polynomial steppers only.

The polynomial wrapper uses the stock deterministic ETDRK step plus the
exact linear stochastic convolution, following the convolution idea of
exponential Euler. The logistic order verification
is deterministic, and the smooth-noise coupled refinement is diagnostic.
No stochastic rate is established for this wrapper.
[Da Prato and Zabczyk, ch. 5](https://doi.org/10.1017/CBO9781107295513) ·
[Lord, Powell and Shardlow, ch. 10](https://doi.org/10.1017/CBO9781139017329) ·
[Jentzen and Kloeden (2009)](https://doi.org/10.1098/rspa.2008.0325)

::: exponax_spde.experimental.wrap_additive

<a id="exponax_spde.experimental.StochasticGenericStepper"></a>

Import the shared result type as `exponax_spde.StochasticGenericStepper`.
The experimental alias warns through v0.8.x and is removed in v0.9.0.

## Lattice counterterm

The core [lattice_counterterm](steppers/reaction.md#exponax_spde.lattice_counterterm)
returns a `LatticeCounterterm` record with the exact stationary point variance
of a finite Gaussian lattice field. Its full-grid variance can exceed the
variance of the masked field in a dealiased cubic, shifting the Wick drift
by a finite mass. The Wick drift remains experimental.
[Normalisation and worked example](steppers/reaction.md#finite-lattice-wick-drifts).

The experimental alias warns through v0.8.x and is removed in v0.9.0.

::: exponax_spde.experimental.lattice_counterterm
