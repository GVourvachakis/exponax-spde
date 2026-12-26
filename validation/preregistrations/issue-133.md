# #133 preregistration — stochastic β-plane quasi-geostrophic flow

Drafted 2026-12-22 (Europe/Athens), before implementation or sampling.
This registration follows the [reviewed #133 literature note](https://github.com/GVourvachakis/exponax-spde/issues/133#issuecomment-7704251618).
Review the model, fixtures and verdicts before sampling. A failed
statistical gate follows D67, as recorded in the dated addendum below.
Changes after sampling require a dated addendum and fresh keys.

## Model, inversion and phase

Use a square periodic domain with $x$ eastward and $y$ northward. Evolve
the potential-vorticity anomaly $q$ and define the streamfunction and
velocity by

```math
q=(\Delta-F)\psi,\qquad \mathbf u=(-\partial_y\psi,\partial_x\psi),\qquad
dq=[-J(\psi,q)-\beta\partial_x\psi-rq+\nu\Delta q]dt+dW_Q.
```

Here $J(\psi,q)=\psi_xq_y-\psi_yq_x$, $F\ge0$ is the inverse squared
deformation radius, $r\ge0$ is linear drag and $\nu\ge0$ is potential-
vorticity diffusivity. $F=0$ gives barotropic vorticity. Set the mean
potential vorticity and mean streamfunction to zero and exclude DC from
forcing in both cases. This fixes the gauge at $F=0$ and selects the
zero-mean, zero-background-flow convention at $F>0$.

Reuse the package's [two-dimensional vorticity machinery](https://github.com/GVourvachakis/exponax-spde/blob/v0.6.1/exponax_spde/stepper/_navier_stokes.py)
for the dealiased Jacobian and its complex-symbol additive increment
protocol. Replace the inverse Laplacian factor by
$-1/(|k|^2+F)$ on nonzero modes. Independent references use full complex
Fourier coefficients with explicit retained-mode convolution. For a
wave written as $e^{i(k_xx+k_yy-\omega t)}$,

```math
\omega=-\frac{\beta k_x}{|k|^2+F},\qquad
A_k=-r-\nu|k|^2-i\omega .
```

For nonzero $\omega$, $A_k$ is complex. The nonlinear drift uses the
D64/D65 ETDRK4 weights: stock weights at real modes and full complex
$\varphi_1$–$`\varphi_3`$ weights elsewhere. Run the deterministic order gate
Q5 before drawing any stochastic keys.

Thus $\omega/k_x<0$ for $\beta>0$ and $k_x\ne0$. At positive $k_x$ the
coefficient rotates through a positive angle while the physical phase
moves west. Purely zonal states, with $k_x=0$, have zero Rossby frequency.
The paired sine and cosine coordinates receive the same noise intensity.
Their one-step kick covariance is $q_kh\varphi_1(-2h(r+\nu|k|^2))I$,
where $q_k$ is the Wiener variance rate in each unit real coordinate and
$\varphi_1(z)=\mathrm{expm1}(z)/z$ with $\varphi_1(0)=1$. Coarsen
supplied kicks with $e^{(m-1-j)hA_k}$ for fine index $j=0,\ldots,m-1$.

## Balance references

Use grid weight $(L/N)^2$. In unit real Fourier coordinates the energy
and potential enstrophy are

```math
E=\frac12\sum_{\ell}\frac{q_\ell^2}{|k_\ell|^2+F},\qquad
Z=\frac12\sum_{\ell}q_\ell^2.
```

Here $q_\ell$ is a state coordinate, distinct from the forcing rate
$Q_\ell$. The sum includes each real sine or cosine coordinate once and
omits DC. For an interior nonzero $k$ an unnormalised Fourier coefficient
gives cosine and sine coordinates via $\sqrt2L/N^2$ times its real part
and negative imaginary part, respectively. The factors follow from
discrete orthonormality. Count each signed pair once. The Jacobian pairs
to zero with $q$ and $-\psi$ by periodic integration by parts. The
orthogonal Galerkin projector preserves those inner products. The
Rossby term is skew in both diagonal quadratic forms. Itô's formula
therefore gives the instantaneous forcing rates
$\epsilon_E=\frac12\sum_\ell Q_\ell/(|k_\ell|^2+F)$ and
$\epsilon_Z=\frac12\sum_\ell Q_\ell$. Drag and diffusion contribute
$-\sum_\ell d_\ell q_\ell^2/(|k_\ell|^2+F)$ and
$-\sum_\ell d_\ell q_\ell^2$, respectively, where
$d_\ell=r+\nu|k_\ell|^2$. The exact linear step reproduces the integrated
balances. A time-discrete nonlinear method can have a balance defect.

## PASS gates

Use float64, $L=2\pi$, odd $N=25$, the half-rule mask and $F=0,4$.
The retained square has $|j_x|,|j_y|\le5$ and its products are alias-free
on this grid. Use $\beta=3$, $h=1/32$, $T=1/4$. The linear forcing uses
the signed pairs represented by $(1,0)$, $(0,2)$ and $(2,1)$, with rate
0.36 per real coordinate. The damped case uses $r=1/8$, $\nu=1/64$.
For deterministic comparisons use maximum absolute error divided by
maximum absolute reference, at most $10^{-12}$, unless stated below.

| Gate | Fixture and verdict |
| --- | --- |
| Q1. Inversion and signed phase | From each registered real sine or cosine mode, compare deterministic propagation with the NumPy Fourier multiplier at $h$ and $T$. Derive the observed phase from its complex coefficient relative to the initial value and require the westward sign for positive $k_x$, zero phase for $k_x=0$, and conjugate symmetry. Check the inversion independently against the prescribed streamfunction. At $F=\beta=0$ compare the zero-noise nonlinear step with the existing public vorticity stepper with matching drag, diffusivity, order and mask. The parity comparison uses $\beta=0$ so every mode follows the stock real-symbol path. A single Rossby wave has a vanishing Jacobian and tests only the linear propagator. |
| Q2. Damped linear covariance and replay | Turn off the Jacobian and start at zero. Compare the six modal second moments for each $F$ to $0.36T\varphi_1(-2T(r+\nu\lvert k\rvert^2))$. For both $F$ values require bitwise own-draw replay on a repeated key, and compare four fine kicks coarsened with independent complex propagation weights. Compare fine and coarse terminal states with the same supplied kicks. A sampled DC kick is exactly zero. |
| Q3. Quadratic invariants of the Galerkin drift | Turn off noise, drag and diffusion. Use $q=0.4\cos x+0.2\sin(2y)+0.3\cos(2x+y)$. Compute the Jacobian by explicit non-circular convolution and require its energy and enstrophy inner products to vanish to relative $10^{-12}$, normalising by the product of the corresponding $L^2$ norms. Verify the stepper's tendency through zero-kick steps of lengths $h_a=2^{-14}$ and $h_a/2$. Compare the extrapolated difference quotient $2(q_{h_a/2}-q)/(h_a/2)-(q_{h_a}-q)/h_a$ with the independent Fourier tendency to a fixed normwise $2\times10^{-7}$, allowing the $O(h_a^2)$ time residual. The extrapolation cancels the $O(h_a^2)$ defect in the unscaled step (the $O(h_a)$ tendency error), so this checks the tendency and is insufficient to establish ETDRK4 order. |
| Q4. Exact additive injection | Disable the Jacobian, drag and diffusion and start at zero. At $T$ compare both $E$ and $Z$ for each $F$ with $T\epsilon_E$ and $T\epsilon_Z$. These targets follow from the exact covariance even with nonzero $\beta$. Keep finite-step nonlinear balance defects diagnostic. |

### Q5. Nonlinear deterministic order

Set $r=1/8$, $\nu=1/64$, $\beta=3$ and $F\in\lbrace0,4\rbrace$, using the
three-wave initial state from Q3, zero supplied kicks and ETDRK4.
Integrate to $T=1/2$ at $h\in\lbrace1/8,1/16,1/32,1/64\rbrace$ on the same
$25^2$ grid. An independent DOP853 reference evolves the full signed band
by explicit mode-pair convolution with coefficient
$-(\ell_x m_y-\ell_y m_x)/(|\ell|^2+F)$ for $\ell+m=k$, excluding DC.
Use relative and absolute solver tolerances $3\times10^{-14}$ and
$10^{-16}$. Repeat with $2.3\times10^{-14}$ and $2\times10^{-17}$ to verify
that the reference shift is below 1% of the finest measured error.

Compare terminal Fourier states using the normwise relative maximum.
For each $F$ require $\log_2(e_h/e_{h/2})\in[3.9,4.1]$ for all three pairs
and $e_{1/32}\le2\times10^{-8}$. The fixed-step check detects the
first-order error even when all runs integrate on the same grid.

### Statistics, keys and budget

For each $F$ use 4,096 independent paths in batches of 128 for Q2 and
Q4. Use root `133122102` for Q2 covariance, `133122101` for its replay
and `133122104` for Q4. Fold in the $F$ index, then path and step index.
The modal squares have coefficient of variation $\sqrt2$. Each positive
linear combination in Q4 has coefficient of variation at most $\sqrt2$.
At least 3,200 samples give the planned 2.5% relative standard error.
For 99.9% power to detect 20% bias at five standard errors, the bound
$\lceil((5+\Phi^{-1}(0.999))\sqrt2/0.20)^2\rceil$ also fits after batch
rounding. Across the 16 Q2 and Q4 comparisons require observed relative
standard error at most 4% and $|z|\le\Phi^{-1}(1-0.01/(2\cdot16))$.
Report targets, estimates, standard errors and signed z statistics.

## DIAGNOSTIC — jets and balance defects

Use $F=0$, $\beta=8$, $r=0.1$, $\nu=10^{-4}$, $N=33$ on the same
periodic box. Use a symmetric band $5\le |j|\le7$ within the half-rule
square and choose the common power to give energy injection rates
0.02, 0.08 and 0.32. For unit-power modes set
$\sigma^2=2\epsilon_E/\sum_\ell (|k_\ell|^2+F)^{-1}$, summing over the
forced real coordinates. From rest, run to
$T=40$ at $h=1/64$ and average over $20\le t\le40$ with samples spaced
by 1/4. Use one coupled forcing realisation across the three rates by
scaling the same underlying increments. Record zonal energy fraction,
dominant meridional jet index and the finite-step energy and enstrophy
balance residuals. Use an operational flag when the time-averaged zonal
energy fraction reaches 1/2. If sampled rates lie on either side of a
one-half flag probability, report the bracket and its uncertainty.
This is a finite-box descriptive threshold at the specified horizon.

Use root `133122201` and 1,024 independent pilot paths, 2,000 fixed-seed
whole-path resamples with seed `133122202`, and fresh evaluation root
`133122203` with resampling seed `133122204`. Use a one-sided 95% upper
bootstrap bound on the coefficient of variation for nonzero continuous
observables, or the Bernoulli coefficient of variation for the flag.
Plan 2.5% relative standard error, round to batches of 32 and cap at
4,096 evaluation paths. If a pilot has all-zero or all-one flags at any
rate, use the 4,096-path cap for the shared evaluation. Report exact
binomial intervals for each rate and paired path-bootstrap intervals
for differences of continuous observables. If an evaluation has zero
crossings, report the exact upper probability bound and mark relative
precision unresolved. For all-one flags, report the exact lower bound.
Flag relative standard error above 4% and unresolved precision or
brackets when the pilot or evaluation reaches the budget. Report
absolute uncertainty for residuals near zero.

Srinivasan and Young's zonostrophic-instability analysis and Constantinou,
Farrell and Ioannou's second-order statistical closure distinguish
regimes, jet scales and equilibration in their fixtures. Bouchet, Nardini
and Tangarife derive a slow jet description in a kinetic regime. Use
these as comparisons for the nonlinear simulations. Their model regimes,
closures and resolution choices do not set tolerances for these gates.
[Srinivasan and Young (2012)](https://doi.org/10.1175/JAS-D-11-0200.1),
[Constantinou, Farrell and Ioannou (2014)](https://doi.org/10.1175/JAS-D-13-076.1),
[Bouchet, Nardini and Tangarife (2013)](https://doi.org/10.1007/s10955-013-0828-3).

Allocate at most two CPU worker-hours for the gates and four for
diagnostics. Use one solver-heavy job at a time in the locked environment,
freeze the tested commit, and retain final scalars and time averages in
batches. Keep completed batches if the budget is reached and report the
achieved sample size and uncertainty.

## 2026-12-22 addendum · Q4 exact law and confirmation

> D67: "A failed statistical gate stops the pull request it belongs to; other steps of the round continue. The failing row is archived as FAIL and its keys are never reused. If the exact law of the implemented update, computed without sampling, meets its target, one confirmatory run may follow under a dated addendum. It uses fresh keys, at least four times the original paths, at least 99.9% power against the deviation that failed, and the standard error of the exact law where that is known. The confirmatory verdict is final: a second failure is treated as a defect until its cause is found. In new registrations, wherever a covariance can be computed without sampling, that check is the gate for the covariance and Monte Carlo moments only confirm the random-number path."

The Round 124 Q4 comparison at F = 0 gave energy 0.125657136
(target 0.1305, SE 0.001425099, z = −3.398265) and potential enstrophy
0.261807735 (target 0.27, SE 0.002367076, z = −3.460922). The original
family threshold was 3.420527. The failed row stays archived as **FAIL**.
Retire root `133122104` for both F values, including the F = 4 fixture
subsequently evaluated by the independent reviewer. The reviewer
reproduced the estimates and verified the covariance without sampling.

### Q4a · Exact covariance

Turn off the Jacobian. Use the same grid, eight steps, normalisation
and forced coordinates as Q2 and Q4. Before differentiating, check
bitwise equality between a kick formed as the package draws it and
`sample_increment` for the one fresh key `133122106`. Use the same key
in all four deterministic-covariance fixtures. This key is used only
to check the kick formula. Then use reverse-mode differentiation of the
six terminal coordinates with respect to the 8 × 625 standard normals,
passing the formula's kicks to `step_with_increment`. Evaluate the
Jacobian at zero. There are no sampled moments in this covariance gate.

For F = 0 and 4, test Q2's damping and the undamped Q4 fixtures.
Require maximum absolute error in $MM^\top$ divided by the largest
diagonal entry of the exact diagonal covariance to be at most
$10^{-12}$. Each paired real-coordinate variance is
$0.36T\varphi_1(-2T(r+\nu|k|^2))$. For both undamped cases form energy
and potential enstrophy from the trace in their respective quadratic
forms. Their targets are (0.1305, 0.27) at F = 0 and (0.03925, 0.27)
at F = 4, each with a $10^{-12}$ relative bound.

### Q4b · One confirmatory run

After Q4a passes, use fresh root `133122105`, folded by F index, path
and step. Run 16,384 paths per F in batches of 128. For the four
comparisons use the two-sided 1% Bonferroni threshold
$\Phi^{-1}(1-0.01/8)$. Compute exact standard errors as
$0.36T\sqrt{\sum_j w_j^2/16384}$, with pair weights
$w_j=1/(|k_j|^2+F)$ for energy and $w_j=1$ for enstrophy.

| F | Observable | Target | Exact SE |
| --- | --- | ---: | ---: |
| 0 | Energy | 0.1305 | 7.38281e-4 |
| 0 | Potential enstrophy | 0.27 | 1.217848e-3 |
| 4 | Energy | 0.03925 | 1.83313e-4 |
| 4 | Potential enstrophy | 0.27 | 1.217848e-3 |

The observed Round 124 deviations are 6.56 and 6.73 exact standard
errors at this size, giving over 99.97% normal power against either.
Report z statistics with estimated SE descriptively as well. If Q4a
or Q4b fails, stop #133. A second confirmatory run is forbidden.
The jet protocol and all its keys remain as registered.
