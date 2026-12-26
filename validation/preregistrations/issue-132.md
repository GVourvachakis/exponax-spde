# #132 preregistration — periodic stochastic Korteweg–de Vries

Drafted 2026-12-22 (Europe/Athens), before implementation or sampling.
This registration follows [D56's reviewed #132 note](https://github.com/GVourvachakis/exponax-spde/issues/132#issuecomment-7704251081).
Review the scope and gates before freezing the implementation. A failed gate
is a specification error. Changes after sampling require a dated addendum
and fresh keys.

## Model and deterministic reference

On the one-dimensional periodic interval $[0,L)$, use additive forcing and
the Exponax coefficient convention

```math
du=\bigl[-\tfrac{b_1}{2}\partial_x(u^2)-a_3\partial_x^3u
         +\nu\partial_x^2u-\zeta\partial_x^4u\bigr]dt+dW_Q.
```

Reuse the public step of [Exponax 0.2.1 `KortewegDeVries`](https://github.com/Ceyron/exponax/blob/v0.2.1/exponax/stepper/_korteweg_de_vries.py)
for the deterministic update. Set `convection_scale=b1`, `dispersivity=a3`,
`diffusivity=nu`, `hyper_diffusivity=zeta`, `single_channel=True`,
`conservative=True` and `order=4` explicitly. Set both dissipative
coefficients to zero in the invariant and uniform-noise fixtures. Exponax's
default hyperdiffusivity is nonzero. On $e^{ikx}$, with $k=2\pi j/L$,
the symbol is $A_k=-\nu k^2-\zeta k^4+i a_3 k^3$. Thus
$A_{-k}=\overline{A_k}$ and $A_0=0$.

Use $L=2\pi$, odd $N=33$ and `dealiasing_fraction=0.5` in the registered
fixtures. Exponax's inclusive mask retains $|j|\le 7$ for this grid.
Pre- and post-filter the quadratic product as in Exponax. Products of
retained modes have $|j|\le14$, so the retained convolution is alias-free
on this grid. Initial data and forcing live in the retained band. The odd
grid lets every nonzero mode use a paired sine and cosine coordinate. A
separate Nyquist fixture on an even grid would need to specify the treatment
of its single real coordinate. This study covers additive noise on a fixed
Fourier grid.

De Bouard and Debussche treat the whole-line stochastic equation. De Bouard,
Debussche and Tsutsumi give periodic local existence and uniqueness for
additive noise that is white in time and almost white in space. Debussche
and Printems study changes in soliton propagation numerically using finite
elements and least-squares. These works provide context for the model. The
registered tolerances below come from the finite-grid references.
[de Bouard and Debussche (1998)](https://doi.org/10.1006/jfan.1997.3184),
[de Bouard, Debussche and Tsutsumi (2005)](https://doi.org/10.1137/S0036141003425301),
[Debussche and Printems (1999)](https://doi.org/10.1016/S0167-2789(99)00072-X).

## Exact references and coupling

### Linear Airy Ornstein–Uhlenbeck law

Set $b_1=0$ and let $d_k=\nu k^2+\zeta k^4$. Rotation in each real
sine–cosine plane is orthogonal. With independent Wiener intensity $q_k$
in each of the two coordinates, the covariance of the linear kick over
$h$ is a scalar times the identity, with scalar

```math
v_k(h)=q_k\int_0^h e^{-2d_ks}\,ds=q_k h\,\varphi_1(-2d_kh),
\qquad \varphi_1(z)=\mathrm{expm1}(z)/z,\quad \varphi_1(0)=1.
```

At DC there is just one real coordinate, with variance $q_0h$. The
conditional mean propagates by $e^{hA_k}$. The same covariance formula at
$T$ follows from composing independent kicks with weights $e^{(r-1-j)hA_k}$
for $j=0,\ldots,r-1$. Use complex weights for supplied-kick coarsening.

For an unnormalised real Fourier transform, the unit real cosine and sine
coordinates are $\sqrt{2L}\thinspace\mathrm{Re}\thinspace\hat u_j/N$ and
$-\sqrt{2L}\thinspace\mathrm{Im}\thinspace\hat u_j/N$. The unit DC coordinate is
$\sqrt L\hat u_0/N$. These factors follow from orthonormality with grid
weight $L/N$. A spatial mean is $\hat u_0/N$. Use a unit-power `Modes`
profile with `sigma=0.6` and `mean_noise=True` for the Airy fixture,
giving $q_k=0.36$ per selected real coordinate.

### Uniform-noise Galilean reference

Take centred initial data and write the physical Brownian mean as
$W=sB$ for a standard Brownian motion $B$, with $s=0.2$. For DC-only
unit-power forcing use `sigma=s*sqrt(L)` and `mean_noise=True`. The
supplied raw DC kick is $Ns\Delta B$, with all other kick coefficients
zero. The spatial mean then equals $W(t)$. Wadati's transformation in
this sign convention is

```math
u(x,t)=U\left(x-b_1\int_0^t W(r)\,dr,t\right)+W(t),
```

where $U$ is the centred deterministic Korteweg–de Vries solution. The
constant in the flux contributes $-b_1 W U_x$. The shift has finite
variation and supplies this term by the ordinary chain rule. Fourier
translation by $X$ multiplies mode $k$ by $e^{-ikX}$. The projector
commutes with this translation. The identity therefore holds for the
alias-free Galerkin equation with the retained band fixed.
[Wadati (1983)](https://doi.org/10.1143/JPSJ.52.2642),
[package Burgers Galilean reference](https://github.com/GVourvachakis/exponax-spde/blob/v0.6.1/docs/exact_results.md#spatially-uniform-noise-and-random-galilean-translation).

Draw independent standard normals $Z_1,Z_2$ per fine step and set
$\Delta B=\sqrt h\thinspace Z_1$ and
$I=h^{3/2}(Z_1/2+Z_2/\sqrt{12})$. Here $I=\int_0^h(h-r)\thinspace dB_r$ has
variance $h^3/3$ and covariance $h^2/2$ with $\Delta B$. Combine fine
increments by summation. Combine fine $I_j$ by adding each
$(r-1-j)h\Delta B_j$ before summing over a group of $r$ intervals.
Accumulate the physical shift using $\int_0^T W=s\sum_j(hB(t_j)+I_j)$.

The additive update advances the deterministic drift with the left-point
mean before adding the kick. Its exact-drift comparator therefore shifts
by $b_1 h\sum_j W(t_j)$. The missing shift relative to Wadati is
$\delta X=b_1s\sum_j I_j$, with variance $b_1^2s^2Th^2/3$.
The translation bound is
$\Vert U(\cdot-X)-U(\cdot-Y)\Vert_{L^2}\le |X-Y|\Vert U_x\Vert_{L^2}$.
It gives a same-path allowance for temporal splitting, distinct from
error in the deterministic drift. For smooth fixed-grid data with
higher-order deterministic drift, it also predicts leading RMS
$h|b_1|s\sqrt{T/3}\thinspace\Vert U_x(T)\Vert_{L^2}$.

## PASS gates

Use $a_3=0.25$ in every fixture. The two linear configurations are
$(\nu,\zeta)=(0,0)$ and $(1/32,1/512)$, with active mode indices $0,2,4$.
For the nonlinear fixtures use $b_1=1.5$, $\nu=\zeta=0$,
$T=1/4$ and $U_0=0.3\sin x+0.15\cos(2x)$. All comparisons use float64.
For deterministic agreement use maximum absolute difference divided by
maximum absolute reference, at most $10^{-12}$, except for the
independent time-integration allowances stated in K3. Require exact
agreement with an all-zero reference where the quantity is represented
by explicit zero coefficients.

| Gate | Fixture and verdict |
| --- | --- |
| K1. Airy rotation, determinism and replay | Use $h=1/16$, $T=1/4$ and initial data $0.1+0.2\cos(2x)+0.15\sin(4x)$. For both damping configurations compare the noise-free full step at $h$ and $T$ with independent NumPy multiplication by $e^{tA_k}$, including the signed phase. With key `132121101`, repeat one draw and require bitwise own-draw replay. Compare four fine raw kicks coarsened with independent complex propagation weights and compare coarse and fine terminal states to the normwise bound. Also compare the nonlinear no-noise step with public Exponax on $U_0$ at $h=1/64$. |
| K2. Airy covariance | Start at zero and evolve to $T=1/4$ with $h=1/16$. For each damping configuration compare the DC, mode-2 sine and cosine and mode-4 sine and cosine second moments with $v_k(T)$. All ten comparisons must meet the statistical rule. Report centred cross-covariances descriptively in absolute units, since their targets are zero. |
| K3. Wadati path and sign | Use four paths at $h=1/512$ from key `132121103`. Compute $U(T)$ with public Exponax at steps $1/4096$ and $1/8192$. Before sampling, require their $L^2$ difference at most $2\times10^{-10}$. Also compare the finer reference at $T$ to a SciPy DOP853 solution of the independent, non-circular finite Fourier convolution, with `rtol=3e-13`, `atol=1e-15` and the same $2\times10^{-10}$ agreement bound. On every path require the terminal $L^2$ error against the left-point shifted comparator to be at most $2\times10^{-8}$. Against the Wadati comparator require the error to be at most $\lvert\delta X\rvert\thinspace\Vert U_x(T)\Vert_{L^2}+2\times10^{-8}$. The additive allowance is for deterministic time integration, with the stricter reference check fixed independently. |
| K4. Exact mean | On the same four paths, at every step compare the DC coefficient to $Ns\sum_{i<j}\Delta B_i$ from independent accumulation. Use the normwise rule over each history. Confirm the deterministic step preserves the input mean and the no-mean-forcing switch produces an exact zero DC kick. K2 also checks the DC Brownian variance. |

### Statistics and fixed keys

Use 4,096 independent paths per damping configuration for K2, in batches
of 128. Use root `132121102`. Fold in the zero-based damping index for
K1 and K2, then the path index and time index. K3 and K4 share the same
four paths, folding in the path index and then the time index for the
fine Brownian pairs. The marginal samples for K2 are Gaussian squares,
with coefficient of variation $\sqrt2$. At least 3,200 paths give the
planned 2.5% relative standard error. The 99.9% five-standard-error
power calculation for a 20% bias uses
$\lceil((5+\Phi^{-1}(0.999))\sqrt2/0.20)^2\rceil$, below 4,096 after
batch rounding. Require observed relative standard error at most 4%
and $|z|\le 3.29$, the conservative rounded two-sided Bonferroni threshold
at family size ten and $\alpha=0.01$. Report targets, estimates, standard
errors and signed normal scores.

## DIAGNOSTIC fixtures

**D1 — uniform-noise shared-path refinement.** Use steps $1/32$, $1/64$,
$1/128$ and $1/256$ on a common $1/512$ Brownian skeleton. Compare the
terminal states to the same-path Wadati reference with exact integrated
Brownian pairs and the verified deterministic $U(T)$. Report RMS and its
standard error at each level, the predicted leading coefficient and the
ordinary least-squares slope on the three finest levels with a paired
99% bootstrap interval. First order is expected for this finite-grid
fixture. The slope and discrepancy remain descriptive.

**D2 — squared $L^2$ trace law.** Turn off both dissipative coefficients
and use nonuniform noise only in modes 2 and 4, with `mean_noise=False`
and power $q_k=0.36$ per real sine and cosine coordinate. Use the same
initial data, $T$, time ladder and finest time step as D1. Couple the exact
linear kicks by fine-to-coarse propagation. The Fourier Galerkin drift is
orthogonal to the state. The
third derivative is skew-adjoint and the convection term integrates to
a derivative of $u^3$. Itô's formula therefore gives
$E\Vert u(T)\Vert_{L^2}^2=\Vert U_0\Vert_{L^2}^2+T\thinspace\mathrm{tr}\thinspace Q$ with
$\mathrm{tr}\thinspace Q=4(0.36)$. Compute the norm with grid weight $L/N$.
Report each mean and its residual from the trace, with standard errors
and paired intervals for differences across steps. The finite-step
deterministic update and addition of the kick need not preserve this
semi-discrete trace exactly. Treat residuals as descriptive and express
their uncertainty in absolute units.

Use independent 1,024-path pilots and 2,000 seed-fixed whole-path
bootstrap resamples. For D1 size from the one-sided 95% upper bootstrap
bound for the coefficient of variation of squared errors, using the
delta-method factor $1/2$ for RMS. For D2 size from the coefficient of
variation of the terminal squared norm. Plan 2.5% relative standard error
and flag observed values above 4%. Use the largest level-specific target
in each diagnostic, round up to a batch of 128 and cap at 8,192. Report
an unresolved precision target when the cap or CPU budget is reached.
Resample paths jointly across levels for the evaluation intervals.

| Study | Pilot root | Pilot bootstrap seed | Fresh evaluation root | Evaluation bootstrap seed |
| --- | ---: | ---: | ---: | ---: |
| D1 | 132121201 | 132121202 | 132121203 | 132121204 |
| D2 | 132121211 | 132121212 | 132121213 | 132121214 |

## CPU budget

Allocate at most two CPU worker-hours for gates and four for diagnostics.
Run one solver-heavy job at a time in the locked environment. Chunk
ensembles, preserve only final statistics plus the four K4 DC histories,
and freeze the tested commit before drawing paths. Keep fast and slow
tests within the repository limits. If the diagnostic budget is reached,
retain completed batches and report the achieved denominators and
uncertainty.

## 2026-12-22 addendum — complex-symbol deterministic drift

The original K3 prerequisite failed without drawing any registered keys.
D64, amended by D65, keeps Exponax's Korteweg–de Vries symbol and conservative
quadratic flux with full complex ETDRK weights at dispersive modes. Real
modes retain the stock contour weights. See the [corrected integrator](https://github.com/GVourvachakis/exponax-spde/pull/244).

K1's nonlinear subcheck uses the same $U_0$ and $h=1/64$. At $a_3=0$ it
requires bitwise parity with the public stock step. At $a_3=0.25$ the
reference is a NumPy ETDRK4 step with direct signed-mode convolution and
complex weights computed from the integral definitions by 32-node
Gauss–Legendre quadrature. Its normwise bound is $10^{-12}$.

For K3, both deterministic reference levels use the corrected drift.
The steps, independent DOP853 comparison, tolerances, law, keys and
verdict remain as registered. The earlier failed reference comparisons
are retained in the evidence record.
