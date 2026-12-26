# #134 preregistration — stochastic wave and Klein–Gordon equations

Drafted 2026-12-21 (Europe/Athens), before implementation or sampling.
This document follows [D56's reviewed #134 literature note](https://github.com/GVourvachakis/exponax-spde/issues/134#issuecomment-7704253204).
Accept the gates and scope before running the fixtures. A failed gate is
a specification error. Changes after sampling require a dated addendum
and fresh keys.

## Model and scope

Start with the one-dimensional periodic additive equation
```math
du=v\,dt,\qquad
dv=(c^2\partial_x^2u-m^2u)\,dt+dW_Q .
```
Use two channels (displacement, velocity). The mass $m=0$ gives the wave
equation and $m>0$ the Klein–Gordon equation. Force only velocity. Use
finite non-negative modal power on a finite grid. There is no damping,
nonlinear reaction, multiplicative forcing or continuum convergence
claim in this registration.

For the massless deterministic part call the public
[Exponax 0.2.1 Wave](https://github.com/Ceyron/exponax/blob/v0.2.1/exponax/stepper/_wave.py)
stepper with the registered wave speed. Reuse its exact zero-mode
update $(u_0,v_0)\mapsto(u_0+hv_0,v_0)$ and its propagator on nonzero
modes. Use its public Fourier step for the propagation of sampled kicks
when coarsening. For positive mass, the existing independent $2\times2$
Fourier-block exponential takes the oscillator block with $-m^2$
added to the lower-left coefficient. The mass also gives the zero
mode frequency $m$.

## Exact finite-grid step

In an orthonormal real Fourier coordinate with frequency
$\omega=\sqrt{c^2|k|^2+m^2}$, let
```math
F_h=\begin{bmatrix}
\cos(\omega h)&\sin(\omega h)/\omega\\ -\omega\sin(\omega h)&\cos(\omega h)
\end{bmatrix}.
```
At $\omega=0$, take the shear limit $`F_h=\left[\begin{smallmatrix} 1&h\cr 0&1\end{smallmatrix}\right]`$. The update is $F_h X_n+\xi_n$.
For power $q_k$ in the real velocity coordinate the kick consists of
the stochastic integrals of $\sin(\omega s)/\omega$ and
$\cos(\omega s)$ on the same Wiener path, with the time-to-end
variable $s\in[0,h]$. Integrating their products gives
```math
\Sigma_h=q_k\begin{bmatrix}
\bigl(h/2-\sin(2\omega h)/(4\omega)\bigr)/\omega^2& \sin^2(\omega h)/(2\omega^2)\\ \sin^2(\omega h)/(2\omega^2)&h/2+\sin(2\omega h)/(4\omega)
\end{bmatrix}.
```
At zero frequency this is $`q_k\left[\begin{smallmatrix} h^3/3&h^2/2\cr h^2/2&h\end{smallmatrix}\right]`$, including displacement
variance and the cross term. Sample the full correlated covariance
with stable small-$`\omega h`$ limits. Propagation and covariance at
$nh$ are these same formulas with $h$ replaced by $nh$. Fine kicks
coarsen with weights $F_h^{r-1-j}$. Use raw real Fourier transform
increments with the package convention. For tests on $[0,L)$ with an
unnormalised transform, multiply the DC and Nyquist coefficients by
$\sqrt L/N$ and the real and imaginary interior components by
$\sqrt{2L}/N$. This follows by projection onto unit real sine and cosine
basis functions with grid weight $L/N$.

The trigonometric update comes from variation of constants. Freezing
the stochastic integrand at one point can still reproduce a trace
formula while changing the joint kick covariance. Here integrate
both noise kernels over the full step for the exact linear law.
Cohen, Larsson and Sigg use finite elements and derive a half-trace
energy law for their spatially discrete system and numerical method.
Cohen and Quer-Sardanyons use a finite-difference discretisation for
a semilinear one-dimensional problem. Neither fixes tolerances for
this periodic Fourier implementation.
[Cohen, Larsson and Sigg (2013)](https://doi.org/10.1137/12087030X),
[Cohen and Quer-Sardanyons (2016)](https://doi.org/10.1093/imanum/drv006).

## PASS gates

Use a periodic box of length $2\pi$, $N=16$, speed $c=1.25$,
$h=1/16$, and masses $m=0,0.75$. Use CPU float64 and the locked
environment. The only active noise modes are DC, mode 2 (one sine and
one cosine coordinate) and the real Nyquist mode 8. Give each active
real velocity coordinate power $q_k=0.36$. Use the Nyquist endpoint
explicitly in the reference transform and energy calculation. For
deterministic round-off tests use maximum absolute difference divided
by maximum absolute reference, at most $10^{-12}$. Require exact zero
against an all-zero reference.

| Gate | Fixture and verdict |
| --- | --- |
| W1. Deterministic oscillation | Turn noise off. Use $u=0.2+0.3\cos(2x)+0.1\cos(8x)$ and $v=0.4+0.1\sin(2x)-0.25\cos(8x)$. Compare the full state to independent oscillator exponentials at steps 1 and 8. Also compare the massless path with public Exponax Wave and check the DC shear separately. For positive mass check the DC oscillator. |
| W2. Independent covariance oracle | With $h=1/16$, use 32-node Gauss–Legendre quadrature of the two propagated velocity responses on each active real mode. Require round-off agreement of the closed-form reference, including its cross term and DC limit, with the quadrature. Check positive semidefiniteness in the reference. W3 checks the sampled covariance through the public path. Check finite values at $\omega h=10^{-8}$ using the zero-frequency Taylor limit and the next nonzero terms. |
| W3. Joint covariance | From zero state, measure $E[u_k^2],E[u_kv_k],E[v_k^2]$ separately for each active real coordinate and both masses after one step against $\Sigma_h$. There are 24 comparisons. Use seed 134119301 and the statistical rule below. Check the inactive wavenumbers remain zero in exact coordinates to round-off relative to the active amplitudes. |
| W4. Replay and coarsening | With seed 134119302, require a repeated draw and an own-draw supplied-increment replay to agree bit for bit. Coarsen four fine kicks and compare with independent propagation of the individual kicks in NumPy. Compare coarse and fine final states on the same kicks against the round-off bound. |
| W5. Energy trace | From zero state measure energy at steps 4 and 8 for both masses using one trajectory per path and new seed 134119303. Compare against $E H_t=t\thinspace\mathrm{tr}(Q)/2$ for the four active real modes. Use the same family-wise rule as W3. |

For W5, $H=\sum_k(v_k^2+\omega_k^2u_k^2)/2$ in the orthonormal real
coordinates. The drift is skew relative to this quadratic form.
Itô's formula leaves the velocity quadratic variation
$\mathrm{tr}(Q)\thinspace dt/2$, and the stochastic integral has zero
expectation. In this fixture $\mathrm{tr}(Q)=4(0.36)$. The
massless DC displacement has no energy weight.

### Statistics and keys

Use 8,192 independent paths per mass for W3 and W5 in chunks of 512.
For each family seed fold in the mass index, then the path index
starting at zero, then the zero-based time index for trajectory
steps. Use one sample variance per measured scalar or product and
the standard error of its mean. Apply the smaller of five standard
errors and the two-sided normal Bonferroni threshold
$\Phi^{-1}(1-0.01/(2\cdot28))$ across W3 and W5. Also require observed
relative standard error at most 4%. Report targets, estimates,
standard errors, signed normal scores and verdicts.

Each squared normal has coefficient of variation $\sqrt2$. For a
centred Gaussian pair $(U,V)$ with covariance entries $(a,b,d)$,
$\mathrm{Var}(UV)=ad+b^2$ by Gaussian contraction. The registered
W3 product coefficients of variation are below 1.554 using the
analytic moments. A non-negative Gaussian quadratic form has
coefficient of variation at most $\sqrt2$, by diagonalising its
weighted covariance. Thus $\lceil(1.554/0.025)^2\rceil$ paths suffice
for the 2.5% precision plan. For 99.9% power at five standard errors
against a 20% bias the contrast coefficient of variation is at most
$1.554/0.2$, giving $\lceil((5+3.09)1.554/0.2)^2\rceil$ paths before
batch rounding. Both sizes are below 8,192. These laws require no
sizing pilot.

## DIAGNOSTIC fixtures

Reuse W4 with seed 134119304 on time steps $1/8,1/16,1/32,1/64$
to report the round-off floor of the fixed-grid shared-path linear
step. Use an exact coarsening of the finest kicks. Assign no
convergence slope to round-off. Record the mean displacement variance
growth at $m=0$ as context for the DC mode. Treat any timing comparison
as descriptive. This finite-grid fixture makes no statement about a
white-noise continuum limit.

## CPU budget

Budget up to two CPU worker-hours for gates and diagnostics combined.
Run one solver-heavy job at a time and chunk ensembles without
retaining all space-time fields. Record the exact tested commit before
sampling. Preserve any gate failure and report it without tuning.

## 2026-12-21 addendum — small-frequency covariance and joint verdict

W2 also checks each of the four entries of the package covariance at
41 geometrically spaced values of $\omega h$ on $[10^{-8},1]$ in addition
to the fixture values. Compare with 32-node Gauss–Legendre quadrature
using the stable sine-cardinal response and use an entrywise relative
bound of $10^{-12}$. At $\omega h=10^{-4}$ the displacement formula
subtracts terms that agree to roughly eight digits. The test spans
the series switch and includes the exact zero-frequency limit.

For each of the 28 W3 and W5 comparisons require $|z|\le3.57$
(two-sided Bonferroni at family-wise $\alpha=0.01$) and the existing
4% observed relative standard error ceiling. The fixtures, keys,
sample sizes and other verdict rules are unchanged.

Document the update as the exact finite-grid linear law. Cohen,
Larsson and Sigg's stochastic trigonometric scheme is related
work that freezes the stochastic integrand. It has the half-trace
property and a different joint covariance.

Use $T=1$ and the W1 initial field for the diagnostic ladder.

The initial collection attempt on `0b35da9` stopped at constructor
validation before drawing any registered increments. The default
spectral exponent now matches the shared spectrum resolver. The
first sampling run retains the registered keys.

The frozen run on `8377df2` passed W1–W5. The diagnostic harness
interrupted at ratio one because the shared coarsener requires at
least two kicks. Use the finest kick sequence directly at ratio one.
Rerun the diagnostic only with fresh seed 134120304. The numerical
step, registered W1–W5 code and fixture are unchanged.
