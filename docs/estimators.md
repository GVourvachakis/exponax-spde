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

## Richardson and multilevel estimation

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

Experimental `mlmc` estimates a scalar terminal payoff on a fixed
spatial grid. It adds a mean on the coarsest level to a sum of coupled
fine-minus-coarse means. Independent pilot paths inform the selected
levels and sample counts. The result gives `estimate`,
`standard_error`, a separate `bias_estimate` for the remaining time-step
error, and the per-level counts, variances, means and costs. The bias
estimate is a [heuristic](experimental.md#multilevel-monte-carlo), not a
bound. `interval` adds it to the sampling interval. It is experimental.
[#169](https://github.com/GVourvachakis/exponax-spde/issues/169) lists the checks it must pass before it joins the core.
[Giles (2008)](https://doi.org/10.1287/opre.1070.0496) ·
[Giles (2015)](https://doi.org/10.1017/S096249291500001X) ·
[Barth, Lang and Schwab (2013)](https://doi.org/10.1007/s10543-012-0401-5) ·
[Cliffe et al. (2011)](https://doi.org/10.1007/s00791-011-0160-x)

## Estimator compatibility

| Estimator | Periodic stepper presets | Bounded stepper presets | Free-slip Rayleigh–Bénard |
| --- | --- | --- | --- |
| Rollout and ensemble | Channel-first physical fields | Physical fields in the geometry of the stepper | Rectangular vorticity–temperature fields |
| Structure factor from saved fields | Periodic Fourier coefficients | Use a separate geometry-specific estimator | Use a separate Fourier–sine estimator |
| Stochastic structure factor | Supported | Raises a scope error | Raises the same scope error |
| Independent Richardson | Matching model and coarse/fine grids | Matching model and grids | Matching model and grids |
| Coupled Richardson | Matched increment protocol | Uses the supplied sine or cosine transform | Uses the supplied mixed transform |
| Experimental MLMC | Factory with dyadic steps and an increment protocol | Same contract with bounded transforms | Same contract with the Fourier–sine transform |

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
Richardson estimate and `se_difference` for a level difference.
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
