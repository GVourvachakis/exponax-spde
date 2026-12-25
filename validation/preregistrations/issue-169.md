# #169 preregistration · multilevel Monte Carlo

26 December 2026. Design under D66, D88 and D90. It replaces the bias test of
`exponax_spde.experimental.mlmc` and registers the three gates of D66: total
error, rates with consistency and kurtosis checks, and interval coverage. Run
M1 before drawing any key for M2 and M3.

## Why the bias test changes

Let $P_\ell$ be the payoff at step $h_0/2^\ell$ and
$\Delta_\ell=E[P_\ell-P_{\ell-1}]$. The present test adds two standard errors to the
pilot estimate of $|\Delta_\ell|$, scales it by $2^{\ell-L}$ for the finest level $L$ and
takes the largest value over the last three levels as the bias. This assumes weak
order one. Fixture B below has rate about 0.43 on the levels in use, and its exact
bias is 2.40, 2.25 and 2.06 times that estimate at $L=2,3,4$. In review, twelve runs
at target 0.02 had an RMSE of 1.10 times the target, and three of the twelve
intervals missed the exact value.

[Giles (2015)](https://doi.org/10.1017/S096249291500001X) fits the rate over all
corrections and gives it a lower limit of 1/2 but no upper limit (Sections 3.1
and 3.4). Where two error terms partly cancel, such a fit exceeds one and the
remaining bias is underestimated. On 1,500 random linear fixtures with exactly
known $\Delta_\ell$, at $L=3$ to $9$ (diagnostic D1), the ratio of the exact bias
to the estimate was

| Rule | Above 1 | Above 1.5 | Largest |
| --- | --- | --- | --- |
| present test, order one assumed | 10.6% | 1.1% | 2.77 |
| Giles (2015), Section 3.4 | 64% | 3.1% | 17 |
| rule below | 0.10% | none | 1.17 |

Giles calls the test heuristic, and the rule below is heuristic too. No finite set
of levels can exclude a later change of the error.

## Bias rule

The finest level is at least three. With pilot means $m_\ell$ and variances $v_\ell$ of
the corrections from $M$ paths, set for $\ell=L-2,L-1,L$

```math
a_\ell=|m_\ell|+2\sqrt{v_\ell/M},\qquad
\alpha=\min\left(1,\max\left(\tfrac12,\hat\alpha\right)\right),\qquad
B=\frac{1.1}{2^\alpha-1}\max_\ell a_\ell\thinspace2^{-\alpha(L-\ell)} .
```

Here $-\hat\alpha$ is the least-squares slope of $\log_2a_\ell$ over these three levels.
A value of zero enters the fit as the smallest normal number. The finest level is
the first with $B\le\varepsilon/2$ for the target $\varepsilon$. For a scheme of weak
order two the upper limit costs about two levels. The factor 1.1 covers rates that
are still settling.

The variance budget stays at $\varepsilon^2/4$, so the RMSE is at most
$\varepsilon/\sqrt2$ if both budgets hold. A bias budget of $\varepsilon/8$ with a
variance budget of $63\varepsilon^2/64$ is not adopted. On A and B it needs two or
three more levels. The pilots then make the total work four to eight times larger,
and an expected squared error of up to $\varepsilon^2$ leaves no margin for a test.

## Interface

`mlmc` keeps its arguments and defaults. `finest_level` below three raises a
documented error.

- The kernel of a coupled pair returns the correction and the fine payoff. The
  choice of the coarsest level uses the fine payoffs of the pairs, so
  single-level pilots remain only at the base level $b$. This is level zero, or
  `coarsest_level` if it is given.
- `MLMCResult` gains `weak_rate` ($\alpha$), `variance_rate` (slope of $\log_2v_\ell$ over
  the same levels, at least 1/2), `kurtosis` (largest over the corrections),
  `consistency` and `interval(confidence=0.95)`. `bias_estimate` is $B$.
- `interval` adds and subtracts the normal quantile times `standard_error`, plus
  `bias_estimate`.
- `consistency` is the largest value over $\ell=b+1,\ldots,L$ of
  $|\bar P^f_{\ell-1}-\bar P^c_\ell|/(3(s^f_{\ell-1}+s^c_\ell))$, where $\bar P^f_{\ell-1}$ and
  $\bar P^c_\ell$ are the means of the same approximation as fine and as coarse
  member of a pair and $s$ are their standard errors. This is the check of
  Giles (2015), Section 3.3.
- Exact steppers leave only round-off in the corrections. With the machine
  precision $\epsilon$, the kurtosis is zero where the variance of a correction is
  below $(64\epsilon)^2$ times the mean square of the fine payoff. The denominator of
  `consistency` includes $64\epsilon$ times the larger mean.
- A consistency value above one or a kurtosis above 100 gives a warning. At
  kurtosis 100 the variance from 8,192 pilots has a relative standard error of
  11%.
- The documentation says that the counts do not include the pilots, which
  can dominate the work, and names `pilot_paths`.

## Fixtures

All use $T=1$ and $h_0=1/4$.

```python
linear = StochasticReactionDiffusion(
    1,
    2 * pi,
    64,
    h,
    reaction=lambda u: -u,
    diffusivity=1.0,
    first_order_coefficient=0.0,
    sigma=1.0,
    noise_alpha=0.0,
    dealiasing_fraction=None,
)
uniform = StochasticAllenCahn(
    1,
    2 * pi,
    8,
    h,
    diffusivity=0.1,
    lambda_=1.0,
    sigma=0.35 * sqrt(2 * pi),
    noise_spectrum=Modes([(0,)]),
    use_taming=False,
    order=1,
)
```

- **A and B** use `linear` from $u=0$, which solves
  $du=(u_{xx}-u)\thinspace dt+dW$ with space–time white noise. The payoff of A is
  the spatial mean of $u^2$, that of B the spatial mean of $u_x^2$ with the Nyquist
  derivative set to zero. Every mode is Gaussian, so the means, variances and
  kurtosis on all levels follow from three scalar recursions per mode.
- **C** uses `uniform` from $u=0.7$. The mean solves
  $dX=(X-X^3)\thinspace dt+0.35\thinspace dW$. The payoff is the spatial mean of
  $u^2$, here $X^2$.

| | Exact value | Exact corrections at levels 1, 2, 3 |
| --- | --- | --- |
| A | 0.233734089579 | −1.61573e-2, −7.80965e-3, −3.89928e-3 |
| B | 4.766032364306 | −2.29661e-2, −1.71140e-2, −1.28201e-2 |
| C | 0.829639215 | −1.13557e-2, −7.79333e-3, −4.13556e-3 |

The value of C comes from the backward Kolmogorov equation on Chebyshev points and,
to $10^{-8}$, from extrapolation of level means computed with the Gaussian
transition kernel. Recompute all entries independently of these numbers.

## M1 · PASS · Bias rule without sampling

1. Recompute the table. A and B must agree to relative $10^{-9}$ and C to
   $10^{-8}$ by both methods. The propagators and kick covariances used for A
   and B must equal those of the public stepper to relative $10^{-12}$.
2. Pass exact corrections with $v_\ell=0$ to the package's bias function. For A, B
   and C and every $L=3,\ldots,8$ require the exact bias to be at most $B$.
3. Require the same for the 576 linear fixtures with $\nu\in\lbrace0.1,1\rbrace$,
   $c\in\lbrace1,-0.5,3\rbrace$, $N\in\lbrace32,64\rbrace$, Matérn exponent 0, 1 or 2, both
   payoffs, $h_0\in\lbrace1/4,1/8\rbrace$, and initial fields $0$, $0.7+0.2\cos x$, $0.35$ and
   $\cos x$. The linear reaction $-cu$ is explicit.
4. Report the ratio of bias to estimate for the present test on B.

## M2 · PASS · Rates, consistency and kurtosis

Draw 8,192 coupled pairs on levels 1 to 6 and 8,192 single paths on level zero for
A, B and C.

- For A and B every sample mean must lie within 4.5 standard errors of
  $\Delta_\ell$, and every sample variance within $4.5\sqrt{(\kappa_\ell-1)/8192}$ of its exact
  value in relative terms. The exact kurtosis $\kappa_\ell$ is 6.9 to 7.0 for A and
  3.1 to 3.7 for B.
- `consistency` must be at most one for A, B and C and `kurtosis` below 100.
- Control: with the coarse kick of A enlarged by 10%, `consistency` must exceed
  one. The expected value is about 5.
- Report the fitted weak and variance rates next to the exact slopes.

## M3 · PASS · Total error and coverage

Run the public function 1,884 times on each fixture with `pilot_paths=2048`
and targets 0.004 (A), 0.04 (B) and 0.008 (C).

- **Expected error.** For A and B the exact bias at the chosen level and the exact
  variances divided by the chosen counts give the expected squared error of each
  run without the noise of the estimate. It must be at most $\varepsilon^2$ in every
  run and at most $\varepsilon^2/2$ on average.
- **Observed error.** The one-sided upper bounds of the mean squared error divided
  by $\varepsilon^2$, at joint confidence 99%, must be at most one on all three
  fixtures.
- **Coverage.** The interval at 95% must contain the exact value in at least 1,815
  runs on each fixture. The one-sided Clopper–Pearson bounds then lie above 0.95
  at joint confidence 99%.

In review, the exact laws gave expected squared errors of 0.28, 0.31 and 0.31
times $\varepsilon^2$ and coverages of 0.979, 0.989 and 0.985. A fixture with coverage
0.975 passes with probability 0.999. A dry run of the implementation with other keys
and 260, 260 and 400 runs gave 0.28, 0.29 and 0.34, and 254, 260 and 393 intervals
contained the exact value.

Control, reported and not gated: 200 runs of B with the present code at commit
`d95d53ff0b5393121f0001e401cf28ce71d79f45`. The expected values are 1.35 and 0.74.

Use root key 169251225, folded by gate, fixture, level or run. The gates are not
repeated with other keys except under D67.

## M4 · PASS · Contract

- Exact steppers give corrections and a bias estimate below $10^{-14}$.
- Two calls with one key agree, all pilot and estimate keys differ, and the
  estimate uses no pilot path.
- Invalid `finest_level`, unresolved bias and excessive allocation raise the
  documented errors.
- Payoffs, step counts and coupling of the present code are unchanged for fixed
  keys and a fixed hierarchy.

## Diagnostics

- **D1.** The three rules of the first table on 1,500 random linear fixtures:
  $\nu$ log-uniform in $[0.01,3.16]$, $c$ uniform in $[-1,4]$, $N$ from 16 to 96, Matérn
  exponent uniform in $[0,2.5]$, both payoffs, $T$ from 1/2 to 2, $h_0$ from 1/8 to
  1/2 with $ch_0\le1$, and random initial means in modes 0 and 1. The study file
  records the generator and its seed.
- **D2.** Geometric Brownian mean mode with Milstein and Euler–Maruyama at targets
  0.02 and 0.01. The exact kurtosis of the corrections on levels 1 to 6 is 123 to
  2,039 for Milstein, so the relative standard error of a pilot variance reaches
  50%. Multiplicative noise is therefore outside the gates, and the documentation
  says so.
- **D3.** Allen–Cahn with Matérn noise on 64 points against the stored reference,
  with ETDRK1 and corrected ETDRK2, at targets 0.015 and 0.0075: chosen level,
  observed error, and the work of pilots and estimate for the present and the new
  rule.

Allocate four CPU worker-hours. A failed gate follows D67 and D71. Passing
does not move `mlmc` out of `experimental`. That needs the API review of D66 and a
separate decision.
