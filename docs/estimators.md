# Estimators and uncertainty

Choose a target on the finite grid before choosing an estimator. Give the
time horizon, step width, spatial resolution, boundary conditions and
noise convention. Sampling uncertainty describes the estimate at those
settings. Time discretisation, finite volume and the spectral cutoff
can also shift its expectation.

## Trajectories, spectra and functionals

A stochastic rollout gives one sampled trajectory in the units of the
state. An ensemble rollout returns independent paths from the supplied
initial field, with a leading sample axis. Both save the initial state
by default. Use a scalar or array-valued observable on each path to
estimate a mean and its standard error across independent paths. Saved
times on one path are dependent. Report the stride and whether you
included time zero. [Rollout API](diagnostics.md) ·
[Lord, Powell and Shardlow (2014)](https://doi.org/10.1017/CBO9781139017329)

A structure factor averages squared periodic Fourier coefficients over
paths and the retained time window. The units are squared field units
in the package's [coefficient convention](noise_model.md).
`structure_factor` takes saved fields. `stochastic_structure_factor`
accumulates from a stepper and omits the initial snapshot. Both return
modal powers without standard errors. Burn-in has a purpose for a
stationary target, and its effects should be checked when equilibration
is slow. For a transient target, record the time window explicitly.
[Cook (1970)](https://doi.org/10.1016/0001-6160(70)90144-6) ·
[Diagnostics API](diagnostics.md)

The energy functionals map one field to one value. `quadratic_energy`
returns a weighted half-norm per unit volume. `ginzburg_landau`,
`van_der_waals` and `swift_hohenberg` return domain integrals for their
respective models, using the stepper's coefficients and, where
applicable, the Galerkin projection in the potential term. To obtain an
uncertainty estimate, evaluate the same functional on an independent
ensemble at a fixed time or on independent path summaries.
[Functional definitions](diagnostics.md)

## Richardson extrapolation

Weak Richardson extrapolation combines the coarse and fine terminal
means as $(2^p\bar Y_{h/2}-\bar Y_h)/(2^p-1)$. Choose the weak bias
order $p$ for the observable and stochastic scheme. The same leading
coefficient must apply over both levels for its cancellation. The
result supplies means, per-level population variances and standard
errors for the two means, their difference and the extrapolate.
Coupling uses matched driving noise and computes the last two standard
errors from paired observations. Independent sampling combines the
level variances without a covariance term. Finite-step bias can remain
after extrapolation. [Talay and Tubaro (1990)](https://doi.org/10.1080/07362999008809220)

Deterministic order falls towards one above $\epsilon/10$ for the
[Oregonator split](steppers/reaction.md#stiff-reaction-splitting).
Establish the weak bias order separately before extrapolating or bounding
a multilevel tail for this scheme.

## Multilevel Monte Carlo

`exponax_spde.mlmc` estimates a scalar terminal payoff from a stepper factory,
an initial-field sampler and a payoff function. It adds a mean on the coarsest
level to a sum of coupled fine-minus-coarse means. Independent pilot paths
inform the selected levels and sample counts. The allocation runs on the host,
and batches of coupled paths are compiled. The sampler and payoff operate in
physical coordinates. Steppers share a spatial grid and supply increments and
their coarsening rule.

```python
import jax
import jax.numpy as jnp

import exponax_spde as spde


def make_stepper(dt):
    return spde.StochasticAllenCahn(
        1, 2 * jnp.pi, 64, dt, sigma=0.3, order=1, use_taming=True
    )


def initial(key):
    return jnp.zeros((1, 64))


def payoff(u):
    return jnp.mean(u**2)


result = spde.mlmc(
    make_stepper,
    initial,
    payoff,
    t_final=1.0,
    h0=0.25,
    target_rmse=0.005,
    key=jax.random.key(0),
)
lower, upper = result.interval()
```

Up to 64 compiled path kernels are cached across calls by the identity of
ordinary `make_stepper`, `sample_initial` and `payoff` functions, together
with the time-grid and coupling parameters. Use pure callables. When a
value read from global state changes, create new function objects that
capture the new configuration. Hashable callable objects use their
equality and hash rules. Unhashable callables bypass the cross-call cache.

The default cost is the number of fine and coarse steps, not elapsed time.
Independent key namespaces separate the pilots on the coarsest level, the
coupled pilots and the final estimate. `measured_costs=True` selects warmed
timings instead. The estimate costs the sum of `counts` times `level_costs`.
The pilots can cost more than that at moderate targets. Their work is
`pilot_cost`, in the same units. Lower `pilot_paths` to reduce it.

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

[Giles (2008)](https://doi.org/10.1287/opre.1070.0496) ·
[Giles (2015)](https://doi.org/10.1017/S096249291500001X) ·
[Barth, Lang and Schwab (2013)](https://doi.org/10.1007/s10543-012-0401-5) ·
[Cliffe et al. (2011)](https://doi.org/10.1007/s00791-011-0160-x)

::: exponax_spde.mlmc

::: exponax_spde.MLMCResult

## Estimator compatibility

| Estimator | Periodic stepper presets | Bounded stepper presets | Free-slip Rayleigh–Bénard |
| --- | --- | --- | --- |
| Rollout and ensemble | Channel-first physical fields | Physical fields in the geometry of the stepper | Rectangular vorticity–temperature fields |
| Structure factor from saved fields | Periodic Fourier coefficients | Use a separate geometry-specific estimator | Use a separate Fourier–sine estimator |
| Stochastic structure factor | Supported | Raises a scope error | Raises the same scope error |
| Independent Richardson | Matching model and coarse/fine grids | Matching model and grids | Matching model and grids |
| Coupled Richardson | Matched increment protocol | Uses the supplied sine or cosine transform | Uses the supplied mixed transform |
| Multilevel Monte Carlo | Factory with dyadic steps and an increment protocol | Same contract with bounded transforms | Same contract with the Fourier–sine transform |

The implicit periodic transform of `structure_factor` acts on the
given array without geometry metadata. `stochastic_structure_factor`
can check the stepper and rejects a bounded basis. Coupled Richardson
checks the step ratio and matching geometry and covariance when those
settings are exposed. A documented rejection carries the scope-register
link. [Scope register](capabilities.md#supported-combinations-and-why)

## Intervals for estimates

For a mean from sufficiently many independent paths, an approximate
95% normal interval is $\hat\mu\pm1.96\,\mathrm{SE}$, using the standard
error of the exact estimator reported. Use `se_rich` for the
Richardson estimate and `se_difference` for a level difference. For `mlmc`
use `interval`, which adds the bias estimate.
Report spatial and time-discretisation uncertainty separately.

For spectra, average each retained modal power over one independent
trajectory, then use the standard error across those path averages.
For a long stationary path, divide its post-burn-in segment into
equal contiguous batches and use the standard deviation of their
means divided by the square root of the number of batches. Vary the
batch length and check how the estimate changes. Substantial
dependence between batch means can understate uncertainty.
[Flegal and Jones (2010)](https://doi.org/10.1214/09-AOS735)

### Sampled frequencies

Count one event per independent trial, using the same fixed threshold
and law for every trial. A fixed-grid exceedance frequency estimates
the corresponding probability under that model and sampling scheme.
Use SciPy's exact binomial interval on the integer count and the
number of eligible trials.

~~~python
from scipy.stats import binomtest

successes, trials = 7, 50
result = binomtest(successes, trials)
interval = result.proportion_ci(confidence_level=0.95, method="exact")
frequency = result.statistic
bounds = interval.low, interval.high
~~~

Clopper–Pearson inverts binomial tails and can be conservative because
the count is discrete. It handles zero and all successes. For correlated
events along a trajectory, use independent paths as trials and define
the event on each path before counting.
[Clopper and Pearson (1934)](https://doi.org/10.1093/biomet/26.4.404) ·
[Brown, Cai and DasGupta (2001)](https://doi.org/10.1214/ss/1009213286) ·
[SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html)

## Statistics used in validation

| Statistic | Assumption and use |
| --- | --- |
| z with Bonferroni | A reference discrepancy scaled by a standard error, with known-law SE when available. Divide the family error level among the registered comparisons. |
| χ² | Sums of squared independent centred unit Gaussian coordinates. Dividing by the appropriate degrees of freedom calibrates modal variances, including the distinction between real and circular complex modes. |
| Student t | Mean of independent groups with a variance estimated across groups. The spectrum checks use separate groups and the registered multiplicity correction. |
| Paired bootstrap | Resample whole coupled paths together. Use the resulting slope or ratio distribution for uncertainty, preserving dependence across step sizes or model variants. |
| Clopper–Pearson | Invert exact binomial tails for the number of successes on independent paths in a fixed fixture. |

The registration specifies which comparisons gate a claim. Deterministic
finite-grid covariance checks use the implemented linear map and its
analytical target. Sampled moments can then check the random-number
path. [Efron (1979)](https://doi.org/10.1214/aos/1176344552) ·
[Validation summary](validation_summary.md)
