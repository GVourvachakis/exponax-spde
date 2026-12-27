# #298 preregistration · safer level selection of `mlmc`

Design under D101 and D103. The gates of
[#169](https://github.com/GVourvachakis/exponax-spde/issues/169) used smooth payoffs,
additive noise and fields that are linear or uniform in space.
This registration covers problems outside that range, and five changes of the driver
that they require. Run S0 to S2 before drawing any key for S3 or S4.
The PASS labels identify required acceptance gates. The registered verdicts are pending.

## Why the driver changes

In five situations the driver of
[#297](https://github.com/GVourvachakis/exponax-spde/pull/297) can miss its target or its
error budget without naming the cause. The numbers come from dry runs of the runner.

- **Rough payoffs.** The bias rule assumes that the mean corrections decrease at least
  like $2^{-\ell/2}$. For the mean of $u_{xx}^2$ under space–time white noise they grow
  until the step resolves the fastest mode, and the lower limit of 1/2 on the fitted
  rate hides this. In S1 the exact bias is up to 12.4 times its estimate.
- **Payoffs that jump.** On a fine level almost every correction is zero. A pilot can
  miss all others, its variance is then zero, and the level gets 128 paths.
- **Wrong pilot variances.** If the estimate shows larger variances than the pilots, the
  standard error exceeds its budget. For `event` it reached 5.4 times the budget.
- **Events that no pilot sees.** If the payoff is the same on all pilot paths, every
  variance is zero and the result is this value with a zero standard error. For an event
  of probability 0.0001, 72 of 100 calls returned a result without a warning.
- **Changes that no pilot sees.** If no path changes between two steps, the estimate of
  the bias is zero. One changed path would have led to a refusal. For an event of
  probability 0.001, 11 of 100 calls returned a result without a warning.

## Changes

With $a_\ell$ and the fitted rate $\hat\alpha$ of the registration of #169:

1. A finest level $L$ is refused if $\hat\alpha<1/4$ and $|m_L|>2\sqrt{v_L/M}$, unless $m_L$
   is only round-off of the payoff. The automatic choice then tries the next level, and a
   fixed level raises an error. If the consistency value also exceeds one, the error names
   the coupling at once.
2. The variance of each correction is at least half the value extrapolated from every
   coarser correction with the fitted variance rate, which is at least 1/2. The fit uses
   the variances that are not zero. This holds for the pilots and for the estimate.
3. While the standard error exceeds 1.1 times its budget, the counts are computed again
   from the variances of the estimate, and the missing paths are added. Their numbers
   continue, so no path is used twice.
4. If no correction of the pilots differs from zero, each of their variances is taken as
   $R^2/M$, where $R$ is the largest range of the payoff on one pilot level. This is the
   sample variance that one changed path would give.
5. If the payoff is the same on all pilot paths of each level, a warning says that a rare
   event would not be seen.

The bias estimate and rule 1 use the pilot variances after rules 2 and 4. Rules 2 and 3
follow the reference code of [Giles (2015)](https://doi.org/10.1017/S096249291500001X),
Section 3. The budgets, the bias formula, the keys and the interface do not change.

## Problems

All use $T=1$ and $h_0=1/4$ on a circle of length $2\pi$ with 32 points. The runner is
`validation/mlmc_scope.py`.

| Name | Equation and payoff | Exact value | Target |
| --- | --- | --- | --- |
| burgers | $du=(0.1\thinspace u_{xx}-uu_x)\thinspace dt+0.5\thinspace dW$, ETDRK1, $u(0)^2$ | 0.182222673785 | 0.004 |
| kdv | $du=(0.02\thinspace u_{xx}-0.1\thinspace u_{xxx}-uu_x)\thinspace dt+0.5\thinspace dW$, ETDRK2, $u(0)^2$ | 0.188476979914 | 0.004 |
| euler | $du=0.1\thinspace u_{xx}\thinspace dt+1.2\thinspace u\thinspace dW_Q$, Euler–Maruyama, mean $u^2$ | 1.41716381349 | 0.02 |
| milstein | The same equation with Milstein steps | 1.41716381349 | 0.02 |
| event | $du=(u_{xx}-u)\thinspace dt+dW_Q$, ETDRK1, $P(u(0)>q)$ | 0.01 | 0.003 |
| curvature | $du=(u_{xx}-u)\thinspace dt+dW$ with white noise, ETDRK1, mean $u_{xx}^2$ | 215.416997209 | 1.72 |

- In the first two, $W$ is one Brownian motion, uniform in space, and
  $u_0=\sin(x)/2+\cos(2x)/8$. If $v$ solves the equation without noise, then
  $u(0,1)=v(1,-I/2)+W_1/2$ with $I=\int_0^1W_s\thinspace ds$. The pair $(W_1,I)$ is normal
  with variances 1 and 1/3 and covariance 1/2.
- In the next two, $u_0=1$ and $Q$ has the Matérn exponent 2. The second
  moment $R(t,r)=E[u(t,x)u(t,x+r)]$ of the grid values starts at $R(0,r)=1$ and solves
  $\partial_tR=0.2\thinspace\partial_{rr}R+1.44\thinspace q(r)R$, where $q$ is the
  covariance of $W_Q(1)$.
- In the last two, the initial field is zero and every mode is Gaussian. The noise of
  `event` has the Matérn exponent 1, and the level $q$ in its payoff is the 99% quantile
  of $u(0,1)$.

## S0 · PASS · References

Two independent calculations of each exact value agree to relative $10^{-9}$. The first
uses closed forms, a Runge–Kutta solution of the Galerkin equation without the package,
and a matrix exponential. The second uses quadrature over $(W_1,I)$ with the package's
fourth-order step, and extrapolation of exact level means.

## S1 · PASS · Bias without sampling

Means of $(\partial_x^mu)^2$ for $du=(\nu u_{xx}-u)\thinspace dt+dW_Q$, from exact laws.

- **Accepted levels.** For $m\le2$, Matérn exponents 0, 1/2 and 1, 32, 64 and 128 points,
  $h_0$ of 1/4 and 1/8, $\nu$ of 0.1 and 1 and levels 3 to 9, the exact bias is at most
  1.1 times its estimate on every level that rule 1 accepts.
- **Resolved steps.** For $m\le4$, up to 256 points and levels 3 to 12, the exact bias is
  at most its estimate on every level with $h_L\nu k_{\max}^2\le2$.

The calculation before registration gave 756 levels in the first panel. The bias exceeded
its estimate on 43 of them, by up to 12.4 times. Rule 1 refused 79 levels, and the
largest ratio on the others was 1.02. On the resolved levels it was 0.91.

## S2 · PASS · Smooth problems do not change

Repeat the first 64 runs of each fixture of M3 of #169 with the same keys, with the
driver of #297 and with the new one. The estimate and all other fields agree exactly.
Only `level_variances` and `standard_error` may differ, because rule 2 also holds for the
variances of the estimate. The standard error is then larger by at most 5%.

Repeat M4 of #169 as well, with all 35 stepper configurations and its three calls that
have to be rejected. Its check of the keys observes a function that the new driver no
longer uses for the estimate. A unit test checks the keys instead.

## S3 · PASS · Error and coverage

Run `mlmc` 400 times on each problem with its default settings. For each problem:

- the mean squared error plus three of its standard errors is at most the squared target
- the 95% interval contains the exact value in at least 365 of 400 runs. A coverage of
  95% passes with probability 0.999. The count follows the number of finished runs
- the standard error is at most 1.1 times its budget in every run
- at most 5% of the runs end with an unresolved bias budget, and none with another error.

A problem with fewer than two finished runs fails.

Dry runs of 100 calls with root key 146146 gave the following values. The errors are the
mean squared error over the squared target. The driver of #297 ran on two problems.

| Problem | Error | Covered | Largest standard error / budget | Finest level | Pilot work / estimate work |
| --- | --- | --- | --- | --- | --- |
| burgers | 0.33 ± 0.05 | 98 | 1.10 | 3.5 | 2.4 |
| kdv | 0.32 ± 0.05 | 97 | 1.09 | 4.0 | 2.8 |
| euler | 0.22 ± 0.03 | 99 | 1.10 | 5.0 | 1.6 |
| milstein | 0.24 ± 0.04 | 95 | 1.10 | 3.0 | 1.1 |
| event | 0.20 ± 0.03 | 99 | 1.10 | 5.2 | 1.9 |
| curvature | 0.24 ± 0.03 | 100 | 0.95 | 7.0 | 13.5 |
| event, driver of #297 | 0.60 ± 0.18 | 97 | 5.39 | 4.9 | 3.3 |
| curvature, driver of #297 | 0.55 ± 0.07 | 93 | 1.01 | 4.9 | 11.9 |

## S4 · PASS · Events that are too rare for the pilots

Take the equation of `event` with probabilities 0.001 and 0.0001, targets 0.0003 and
0.00005 and the finest level 3. The 2,048 pilots of a level then see two events on
average, or none in most calls. In 400 calls for each, every call ends with an unresolved
bias budget, with an allocation above `max_paths` or with a warning. The dry run of 200
calls for each gave

| Probability | Unresolved | Above `max_paths` | Warning | Neither |
| --- | --- | --- | --- | --- |
| 0.001 | 200 | 0 | 0 | 0 |
| 0.0001 | 147 | 5 | 48 | 0 |

## Diagnostics

- **Control.** 100 runs of `event`, of `curvature` and of each case of S4 with the driver
  of #297, reported and not gated.
- **Chaos.** Variance of the corrections over that of the payoff on levels 1 to 5 for the
  Kuramoto–Sivashinsky equation on a length of $16\pi$ at times 5, 20 and 60, with 512
  pairs.

Use root key 298146227, folded by gate, problem and run. The gates are not repeated with
other keys except under D67. Allocate four CPU worker-hours.
