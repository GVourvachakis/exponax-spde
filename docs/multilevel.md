# Multilevel Monte Carlo

`exponax_spde.mlmc` estimates the expected value of one number computed from the
field at the final time, such as a mean energy or the probability of exceeding a
level. It combines many cheap paths with large steps and few expensive paths with
small steps, and returns the estimate with an error interval. This page shows how to
call it, how to read each part of the result, what it checks, and what has been tested.
[API](estimators.md#multilevel-monte-carlo)

Use it if the time step limits the accuracy and small steps are expensive. Prefer an
ordinary ensemble for

- a stepper that is exact in time, such as additive `StochasticDiffusion`, where one
  large step is enough
- a quantity along the path, a whole field or a spectrum, because the payoff must be
  one number at the final time
- a long run of a chaotic equation, where neighbouring step sizes no longer give
  similar paths.

## A first estimate

The function needs three callables: a factory that returns a stepper for a given
step, a sampler of the initial field, and the payoff.

```python
import jax
import jax.numpy as jnp

import exponax_spde as spde

jax.config.update("jax_enable_x64", True)


def make_stepper(dt):
    return spde.StochasticAllenCahn(
        1, 2 * jnp.pi, 64, dt, sigma=0.3, order=1, use_taming=True
    )


def initial(key):
    return jnp.zeros((1, 64))


def energy(u):
    return jnp.mean(u**2)


result = spde.mlmc(
    make_stepper,
    initial,
    energy,
    t_final=1.0,
    h0=0.25,
    target_rmse=0.005,
    key=jax.random.key(0),
)
low, high = result.interval()
```

The estimate is 0.108 with the 95% interval from 0.102 to 0.113. The example turns on
double precision, because the tests below use it. JAX starts in single precision, which
also draws other random numbers and here gives 0.104.

`target_rmse` is an absolute error in the units of the payoff. For a relative error of
5%, multiply 0.05 by a rough value from a short run.

## Choose the inputs

| Argument | Meaning | Advice |
| --- | --- | --- |
| `make_stepper` | Returns the stepper for a step `dt` | Keep the grid and all parameters fixed. Use a tamed or split scheme for a superlinear drift such as $-u^3$ |
| `sample_initial` | Returns the initial field for a key | Ignore the key for a fixed initial field |
| `payoff` | Maps the final physical field to one real number | Smooth payoffs need far fewer paths than payoffs that jump |
| `t_final` | Final time, a multiple of `h0` | |
| `h0` | Largest step | The scheme must be stable at this step. Take the largest such step |
| `target_rmse` | Target for the root-mean-square error | Halving it costs two to four times the work, and more for payoffs that jump |
| `key` | Random key | The same key gives the same result. Use a new key for an independent repeat |
| `pilot_paths` | Paths per pilot level, 2,048 by default | For an event of probability $p$, use at least $20/p$. Raise it after a warning about kurtosis. For a smooth payoff, 512 can be enough and costs a quarter |
| `coarsest_level`, `finest_level` | Fix the range of steps $h_0/2^\ell$ | Leave them out to let the pilots choose. `finest_level` is at least three |
| `batch` | Paths per compiled call | Lower it if memory is short. The counts are multiples of it |
| `max_paths` | Largest number of paths on one level | A larger allocation raises an error |
| `measured_costs` | Use measured times instead of step counts | The choice of levels can then differ between runs |

A random initial field and a probability use the same call. The payoff of a probability
is one or zero.

```python
def random_initial(key):
    return 0.1 * jax.random.normal(key, (1, 1)) * jnp.ones((1, 64))


def exceeds(u):
    return jnp.where(u[0, 0] > 0.3, 1.0, 0.0)


probability = spde.mlmc(
    make_stepper,
    random_initial,
    exceeds,
    t_final=1.0,
    h0=0.25,
    target_rmse=0.05,
    key=jax.random.key(1),
    pilot_paths=4096,
)
```

This call warns about the kurtosis, as most payoffs that jump do. The limits on
the variances described [below](#what-protects-the-result) cover this case.

The other arguments fix the levels and the use of memory:

```python
fixed = spde.mlmc(
    make_stepper,
    initial,
    energy,
    t_final=1.0,
    h0=0.25,
    target_rmse=0.01,
    key=jax.random.key(2),
    coarsest_level=1,
    finest_level=4,
    pilot_paths=512,
    batch=64,
    max_paths=2**16,
    measured_costs=True,
)
```

A stepper of your own works if it has `sample_increment`, `step_with_increment` and
`coarsen_increments`. [Extending](extending.md)

## Read the result

`MLMCResult` is a named tuple. Tuples inside it have one entry per level, from the
coarsest to the finest level in use.

| Field | Meaning | Use |
| --- | --- | --- |
| `estimate` | Sum of `level_means` | The answer |
| `standard_error` | Sampling error of the estimate | At most 1.1 times half the target |
| `bias_estimate` | Estimate of the error left by the finest step | At most half the target |
| `coarsest_level`, `finest_level` | First and last level in use | The steps are $h_0/2^\ell$ |
| `counts` | Paths per level | Largest on the coarsest level for a smooth payoff |
| `level_means` | Mean payoff on the coarsest level, then mean corrections | The corrections should decrease |
| `level_variances` | Variances of the same quantities | They should decrease too |
| `level_costs` | Cost of one path or pair, in steps or measured seconds | Multiply by `counts` for the work |
| `pilot_cost` | Work of the pilots in the same units | Often larger than the estimate |
| `weak_rate` | Fitted rate at which the mean corrections decrease, between 1/2 and 1 | Near one for a smooth payoff and a first-order scheme |
| `variance_rate` | Fitted rate at which their variances decrease, at least 1/2 | Above one, most work is on coarse levels |
| `kurtosis` | Largest kurtosis of a correction | Above 100, `mlmc` warns |
| `consistency` | Compares both members of each pair | Above one, `mlmc` warns |

```python
wider = result.interval(confidence=0.99)
relative_error = (high - low) / 2 / abs(result.estimate)

# One row per level: step, paths, mean and variance.
levels = range(result.coarsest_level, result.finest_level + 1)
rows = zip(levels, result.counts, result.level_means, result.level_variances)
for level, paths, mean, variance in rows:
    print(0.25 / 2**level, paths, mean, variance)

# Total work, and the two parts of the error.
estimate_cost = sum(n * c for n, c in zip(result.counts, result.level_costs))
total_cost = result.pilot_cost + estimate_cost
sampling_error, time_step_error = result.standard_error, result.bias_estimate

# Two diagnostics of the pilots. Both warn above these limits.
tails_and_coupling = result.kurtosis <= 100 and result.consistency <= 1
rates = result.weak_rate, result.variance_rate

# All fields by name, to store with the settings and the key.
record = result._asdict()
```

`interval` returns the estimate plus and minus the normal quantile times the standard
error, widened by the bias estimate. Keep the warnings of a call with its result, because
the fields do not show all of them. In a paper, report the target, the interval, the
levels, the counts, both costs, the grid and the scheme.

## What protects the result

| Situation | What `mlmc` does | What to do |
| --- | --- | --- |
| The bias estimate exceeds half the target | Tries a finer step, up to level nine, then raises an error | Follow the message: more pilots, a larger target or a smaller `h0` |
| The mean corrections do not decrease | Refuses the level | Lower `h0` until the finest step resolves the fastest mode, or take a smoother payoff |
| A wrong coupling in a stepper of your own | Raises an error if the corrections do not decrease, else warns | Check `coarsen_increments` |
| The pilots miss rare corrections | Takes at least half the variance extrapolated from the coarser levels. If no pilot path changes between two steps, allows for one missed path | Raise `pilot_paths` if the error names the pilots |
| The payoff is the same on all pilot paths | Warns. The result can then be this value with a zero standard error | Raise `pilot_paths`, unless the problem has no randomness |
| The variances turn out larger than in the pilots | Adds paths until the standard error is at most 1.1 times its budget | Nothing. This shifts the mean slightly, by 0.06 of the target for an event of probability 0.01 |
| Heavy tails | Warns if the kurtosis exceeds 100 | Repeat with more pilots and another key |
| A payoff that is not finite | Raises an error | Lower `h0` or use a tamed or split scheme |
| More paths than `max_paths` | Raises an error | Raise the limit or the target |

An error means that these settings give no reliable answer.

The checks cannot detect everything. Before you rely on a result:

1. Repeat the call with a second key, and once with half of `h0`. The intervals should
   overlap.
2. Repeat with more grid points. The interval does not contain the error of the
   spatial grid, the domain size or the model.
3. For a payoff with derivatives, choose `h0` or `finest_level` such that
   $h_L\lambda_{\max}\le2$ on the finest level, where $\lambda_{\max}$ is the largest
   linear decay rate, $\nu k_{\max}^2$ for diffusion. In the registered S1 check of #298,
   on such levels the exact bias of linear equations was at most 0.91 times its
   estimate for derivatives up to order four. With larger steps the corrections of the
   fastest modes can be too small to be seen by the pilots while their bias is not.

## How the levels and counts are chosen

Level $\ell$ uses the step $h_0/2^\ell$ and gives the payoff $P_\ell$. The estimator adds
a mean on the coarsest level $b$ and the mean corrections,

$$
E[P_L]=E[P_b]+\sum_{\ell=b+1}^{L}E[P_\ell-P_{\ell-1}].
$$

Both members of a pair use the same noise, so a correction has a small variance and
needs few paths. Independent pilots choose the levels and counts. The bias budget is
half the target $\varepsilon$, and the variance budget is $\varepsilon^2/4$. If both hold,
the root-mean-square error is at most $\varepsilon/\sqrt2$.

The bias left by the finest level $L$ is estimated from the last three corrections.
With their pilot means $m_\ell$, variances $v_\ell$ and $M$ pilots,

$$
B=\frac{1.1}{2^\alpha-1}\max_{L-2\le\ell\le L}
\left(|m_\ell|+2\sqrt{v_\ell/M}\right)2^{-\alpha(L-\ell)}.
$$

The weak rate $\alpha$ is fitted to the same three values and kept between 1/2 and 1. A
rate near 1/2 occurs for averages of gradients under space–time white noise until the
step resolves the highest mode. If the fitted rate is below 1/4 and the last mean
exceeds two standard errors and round-off, the level is refused, because the formula
assumes a rate of at least 1/2. The estimate remains a heuristic, because no finite set of
levels excludes a later change of the error.
[Giles (2015)](https://doi.org/10.1017/S096249291500001X), Section 3

The lower limit on the variances and the added paths follow the reference code of Giles
(2015). They matter for payoffs that jump: on a fine level almost every correction is
zero, and a pilot can miss all others. If the pilots see no change at all, each variance
is taken as $R^2/M$, where $R$ is the range of the payoff in the pilots. This is what one
changed path would give.

The method needs a finite variance of the payoff on every level, and samples that
represent it. With a superlinear drift such as $-u^3$, an untamed explicit step has rare
paths that leave the stable range. They are far too rare to be sampled, but they can
dominate the exact moments. Hutzenthaler, Jentzen and Kloeden (2013) prove for the Euler
method that these moments diverge as the step decreases (Theorem 2.1), and with them the
expected error of multilevel Monte Carlo (Corollary 5.2). For $dX=-X^5\,dt$ with a normal
initial value the estimate itself diverges with probability one (Theorem 4.1). It can
look converged on the first levels. They prove convergence for a tamed Euler method
(Proposition 6.2). The proof covers stochastic differential equations, not the
exponential schemes of this package.
[Hutzenthaler, Jentzen and Kloeden (2013)](https://doi.org/10.1214/12-AAP890)

Up to 64 compiled path kernels are cached across calls by the identity of ordinary
`make_stepper`, `sample_initial` and `payoff` functions, together with the time-grid and
coupling parameters. Use pure callables. When a value read from global state changes,
create new function objects that capture the new configuration. Hashable callable objects
use their equality and hash rules. Unhashable callables bypass the cache.

## What has been tested

Every problem below has an answer that does not come from `mlmc`. An error of 0.3
means that the mean squared error was 0.3 times the squared target. The first three rows
come from #169, before the checks of #298 were added. The first 64 calls of each were
repeated with these checks and gave the same estimates.

| Problem and payoff | Runs | Error | 95% intervals that contain the answer |
| --- | --- | --- | --- |
| Linear reaction–diffusion, space–time white noise, mean $u^2$ | 1,884 | 0.29 | 1,848 |
| The same equation, mean $u_x^2$ | 1,884 | 0.30 | 1,867 |
| Tamed cubic equation of the spatial mean, $u^2$ | 1,884 | 0.31 | 1,850 |
| Burgers equation, noise uniform in space, ETDRK1, $u(0)^2$ | 400 | 0.35 | 391 |
| Korteweg–de Vries equation, noise uniform in space, ETDRK2, $u(0)^2$ | 400 | 0.31 | 389 |
| Diffusion with multiplicative noise, Euler–Maruyama, mean $u^2$ | 400 | 0.24 | 395 |
| The same equation, Milstein, mean $u^2$ | 400 | 0.23 | 391 |
| Linear reaction–diffusion, probability 0.01 that $u(0)$ exceeds a level | 399 | 0.24 | 392 |
| Linear reaction–diffusion, space–time white noise, mean $u_{xx}^2$ | 400 | 0.20 | 396 |

Further registered checks of #298:

- In S1, for means of $(\partial_x^m u)^2$ with $m\le2$ on 756 levels, the exact bias exceeded
  its estimate on 43 levels by a factor of up to 12. The test for corrections that do
  not decrease refuses 42 of them. On the last one the factor is 1.02.
- In S4, on two problems with events too rare for the pilots, all 800 calls ended with an
  error or a warning.
- All 35 stepper configurations of the [capability table](capabilities.md), with bounded
  domains and two-dimensional flows, completed a call with a consistency of at most one.
  This checks the coupling, not the accuracy of the estimate.

Not tested:

- single precision
- accuracy for two-dimensional flows and bounded domains
- multiplicative noise that is much stronger than in the table
- chaotic equations over long times. For the Kuramoto–Sivashinsky equation on a length of
  $16\pi$, the first correction had less than 1% of the variance of the payoff at time 20
  and almost all of it at time 60. The method then has no advantage over one level.

[Validation evidence](validation_evidence.csv) · Registrations
[#169](https://github.com/GVourvachakis/exponax-spde/blob/main/validation/preregistrations/issue-169.md)
and
[#298](https://github.com/GVourvachakis/exponax-spde/blob/main/validation/preregistrations/issue-298.md)

## Limits

- The bias estimate assumes a weak rate of at least 1/2. A rate below 1/4 is usually
  refused. Between the two, the bias can exceed its estimate without a warning.
- One number per call. Call `mlmc` once for each payoff, with separate keys.
- The final time only, not an average along the path.
- An absolute target only.
- At most ten levels, from zero to nine, when the levels are chosen automatically.
- All levels use the same spatial grid.
- The pilots are not reused in the estimate, because that would make the choice of the
  levels depend on the same paths.
- The function runs on the host and compiles the paths. It cannot itself be compiled,
  mapped over or differentiated, and it uses one device.

## References

[Giles (2008)](https://doi.org/10.1287/opre.1070.0496) ·
[Giles (2015)](https://doi.org/10.1017/S096249291500001X) ·
[Barth, Lang and Schwab (2013)](https://doi.org/10.1007/s10543-012-0401-5) ·
[Cliffe et al. (2011)](https://doi.org/10.1007/s00791-011-0160-x) ·
[Hutzenthaler, Jentzen and Kloeden (2013)](https://doi.org/10.1214/12-AAP890)
