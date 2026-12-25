# Time integration schemes

- [ETDRK drift orders](noise_model.md#drift-order) describe the deterministic
  integration used with the stochastic increment.
- [Multiplicative Euler–Maruyama and Milstein](noise_model.md#multiplicative-noise-and-milstein)
  are available for periodic Allen–Cahn. Milstein needs trace-class noise.
- [Taming](noise_model.md#drift-order) controls the Allen–Cahn cubic and caps
  deterministic accuracy at order one.
- [Lie and Strang splitting](noise_model.md#exact-flow-allencahn-splitting)
  for Allen–Cahn use an exact reaction flow with additive noise.

## Dealiasing cutoff

Keep every linearly unstable mode inside the nonlinear dealiasing cutoff.
Outside it, the linear step can amplify a perturbation with no nonlinear
saturation. The cutoff applies to each axis. A concrete stepper construction
warns if a resolved, excluded mode has positive linear growth, using the
largest real part of the linear eigenvalues for a coupled symbol. The suggested
grid retains the unstable modes resolved on the current grid. An instability
beyond the current grid can require further refinement.

## Pointwise nonlinear terms

A reaction acts on the field value by value, $F(u)(x)=f(u(x))$. Such a map is
called a Nemytskii or superposition operator. Allen–Cahn, Swift–Hohenberg, the
Ginzburg–Landau equations and the reaction–diffusion systems use one. In
Cahn–Hilliard it stands under a Laplacian. Convection terms contain
derivatives and do not belong to this class.

??? info "What holds in function space"

    - If $f$ has the Lipschitz constant $\Lambda$, so does $F$ on $L^2$.
    - A polynomial of degree $p$ maps $L^{2p}$ to $L^2$. It is Lipschitz on
      sets of uniformly bounded fields, not on $L^2$.
    - On $L^2$, $F$ is Fréchet differentiable only if $f$ is affine. Convergence
      proofs of higher order therefore work in stronger norms. A fixed grid
      has no such restriction, but its constants can grow with the resolution.
    - The noise term $\sigma(u)\,dW$ is a pointwise product as well. Its
      directions commute, so Milstein needs no iterated integrals of
      different noises.

    [Appell & Zabrejko (1990)](https://doi.org/10.1017/CBO9780511897450) ·
    [Jentzen & Röckner (2015)](https://doi.org/10.1007/s10208-015-9247-y)

On the grid the ETDRK schemes evaluate $P f(Pu)$, where $P$ is the dealiasing
mask. The mask acts before and after the product, with these consequences for
$f=-V'$:

- **Gradient.** In the grid inner product, $P f(Pu)$ is the negative gradient
  of the mesh energy $\sum_j V((Pu)_j)\,\Delta x^d$. A mask on one side only would lose this.
- **One-sided Lipschitz bound.** If $f'\le\lambda$, then
  $\langle Pf(Pu)-Pf(Pv),u-v\rangle\le\max(\lambda,0)\,\|u-v\|^2$, as in the
  continuum.
- **Aliasing.** For degree $p$ the result is the exact Galerkin projection if
  the retained wavenumbers satisfy $(p+1)K<N$, so if the retained fraction is
  at most $2/(p+1)$: 2/3 for a quadratic, 1/2 for a cubic and 1/3 for degree
  five. Above it the mesh energy differs from the integral, although the
  first two properties stay. The default 2/3 of `StochasticAllenCahn` keeps
  some cubic aliasing. Pass `dealiasing_fraction=0.5` to remove it.
- **Taming.** Pointwise taming replaces $f$ by $f/(1+h|f|)$, with slope
  $f'/(1+h|f|)^2$. It is again a pointwise gradient with the same one-sided
  bound, and it is globally Lipschitz for a fixed step. Norm taming couples
  all grid points and is not a gradient in general.
- **Splitting.** Exact and production–loss reaction flows act on the grid
  values without a mask.

Rational and other non-polynomial reactions keep some aliasing at every
fraction. These statements are derived here and tested for the cubic on a fixed
grid. They say nothing about the limit of rough noise, which is covered under
[regularity](regularity.md). A gradient drift gives a Gibbs law only together
with white noise or matched mobility, see the
[reversibility screen](noise_model.md#stationary-spectrum).

## Allen–Cahn norm taming

Periodic, unreflected additive ETDRK1 accepts `taming="norm"`. The default
is `taming="pointwise"`, and `use_taming=False` still disables taming.
The norm option uses the post-dealiased cubic $N(u)=-\lambda P[(Pu)^3]$ and
updates the drift by $h\phi_1(hA)N(u)/(1+h\|N(u)\|_{L^2,h})$.
Here $\|v\|_{L^2,h}^2=\Delta x^d\sum_i|v_i|^2$. For a domain of side $L$,
$\|N\|_{L^2,h}=L^{d/2}\,\mathrm{RMS}(N)$, so norm taming grows with
physical domain size at fixed RMS. At $L=2\pi$ the factors are about 2.507
in one dimension and 6.283 in two. At the oracle side length 3.25 they
are about 1.803 and 3.25. At fixed domain size the cell volume
makes the norm independent of sampling density for a resolved field.
The implementation uses Parseval on the projected rFFT, with unit weight
on the final-axis zero and even Nyquist planes and double weight elsewhere.
The linear map and exact additive stochastic convolution are unchanged.

[Hutzenthaler, Jentzen and Kloeden, Eq. (8)](https://doi.org/10.1214/11-AAP803)
use the Euclidean norm of the **whole** drift in Euler–Maruyama. This
option instead tames the projected cubic with the physical L² norm and
advances the linear operator exponentially. Their strong convergence
result is not a theorem for this ETD variant.

For a uniform field, $\|N\|_{L^2,h}=L^{d/2}|N|$. In the **taming
denominator**, norm taming therefore acts like pointwise taming at a step
$L^{d/2}$ times larger (2.51× in 1-D and 6.28× in 2-D at $L=2\pi$).
This does not rescale the linear propagator or the noise increment.

At the finer tested stiff steps, the norm-tamed RMS at step $h$ was within
roughly 10–15% of the pointwise RMS interpolated at $h L^{d/2}$. The
coarser steps did not follow that approximation. At equal RMS, norm taming
took 2.60–2.81× as long in 1-D. In 2-D it reached none of the tested
accuracy targets. Use pointwise taming for these stiff problems. The norm
option is available for comparison with norm-tamed schemes in the literature.
See the [Round 62 study log](#round-62-norm-taming-study-log).

### Round 62 norm-taming study log

??? example "Finer-step comparison and matched accuracy (diagnostic)"

    This is the summary of the float64 stiff additive study. It used
    $L=2\pi$, 1,024 coupled paths, 1-D $N=256$ and 2-D $N=64$, and an
    untamed $h=1/1024$ reference. The pointwise RMS at the rescaled step
    was interpolated in log step and log RMS from adjacent tested widths.

    | Geometry | Norm step | Norm RMS | Interpolated pointwise RMS | Ratio |
    | --- | ---: | ---: | ---: | ---: |
    | 1-D | 1/128 | 0.08689 | 0.07975 | 1.089 |
    | 1-D | 1/256 | 0.03788 | 0.03427 | 1.105 |
    | 1-D | 1/512 | 0.01820 | 0.01652 | 1.102 |
    | 2-D | 1/256 | 0.31223 | 0.27153 | 1.150 |
    | 2-D | 1/512 | 0.12534 | 0.10867 | 1.153 |

    | Target RMS | 1-D pointwise (ms) | 1-D norm (ms) | 2-D pointwise (ms) | 2-D norm |
    | ---: | ---: | ---: | ---: | --- |
    | 0.025 | 23.000 | 64.666 | 711.711 | No bracket |
    | 0.05 | 12.558 | 34.628 | 356.902 | No bracket |
    | 0.1 | 7.841 | 20.387 | 188.059 | No bracket |

    Times use warmed 32-path runs and adjacent finite brackets with no
    extrapolation. [Original study summary on #77](https://github.com/GVourvachakis/exponax-spde/issues/77#issuecomment-7439658106)

## Multiplicative Wagner–Platen

For smooth noise on periodic Allen–Cahn, set `scheme="ewp"` and
`noise_type="multiplicative"`. The experimental scheme uses fixed stages
(`order=1`). It does not combine with taming, reflection, Milstein or
bounded domains. With zero noise its linear heat update agrees with ETDRK,
but the nonlinear deterministic Taylor stages are different.

??? example "Reduction of Becker, Jentzen and Kloeden Eq. (3)"

    Write $S=\exp(hA/2)$, $A=\nu\Delta+\lambda$, $F(Y)=-\lambda P[(PY)^3]$,
    and $D=AY+F(Y)$. The mask $P$ acts on the drift. The noise vector
    fields $B_j(Y)=Yg_j$ are collocated and commute. For the rate
    $c(x)=\sum_jg_j(x)^2$, sample the joint pair
    $w=\Delta W$ and $I=\int_0^h(h-t)\,dW_t$, both including the noise amplitude.
    The update is $S^2Y$ plus $S$ applied to the sum below.

    | Term in Eq. (3) | Pointwise reduction or drift contribution |
    | --- | --- |
    | Drift and its derivative | $hF(Y)+(h^2/2)F'(Y)D$ |
    | Integrated Wiener correction to the drift | $F'(Y)[YI]$ |
    | Drift Hessian trace | $(h^2/4)\sum_j F''(Y)[Yg_j,Yg_j]$ |
    | First Wiener kick and semigroup correction | $Yw + A[Y(I-hw/2)]$ |
    | Drift correction to the diffusion | $D(hw-I)$ |
    | Iterated Itô integrals | $Y(w^2-hc)/2 + Y(w^3-3hcw)/6$ |
    | Diffusion Hessian | Zero for linear multiplicative diffusion |

    Stochastic Fubini gives the complementary integral $hw-I$.
    Itô's formula gives the quadratic and cubic polynomials because
    the pointwise fields commute. Automatic differentiation computes the
    drift derivatives. In the Hessian term the mask acts on each
    $Yg_j$ before summation. A direct sum over the filtered grid basis
    avoids materialising all directions but costs $O(N^{2d}\log N)$ per
    step, with $N^d$ directions. The masked contraction
    $W(p,p')=\sum_m a_m^2 P_{p+m}P_{p'+m}$ generally depends on more than
    $p-p'$, so there is no general shortcut as a single FFT convolution.
    If fewer than $N^d/4$ signed modes have nonzero amplitude, the code
    switches to the Fourier basis and uses one inverse FFT per active mode.
    This sums the same covariance, with no truncation of nonzero modes.

    Above 64 grid points the construction warning distinguishes dense and
    sparse costs. The dense replay median was
    0.289 ms on 8² points, 1.345 ms on 16² and 9.136 ms on 32² in the
    float64 CPU cost check. The exact order gates set the cubic drift
    coefficient to zero. Cubic terms are checked by the independent
    one-step oracle and the spatial-noise diagnostic.

    Replay takes a pair of raw Fourier arrays. Coarsening sums the kicks
    and adds the remaining time times each kick to the integrated leaf.
    [BJK Eq. (3)](https://arxiv.org/pdf/1309.4648) ·
    [Exact reference and measured order](exact_results.md#multiplicative-heat-flow-with-a-spatially-constant-factor) ·
    [Frozen EWP evidence](validation_evidence.csv)


### Increment trace

Set `ewp_trace="increment"` to reuse the physical Wiener kick $w$.
The default `"exact"` retains the dense or sparse projected trace.

??? example "Why the estimator preserves the measured order"

    Write $t=\sum_j(P(Yg_j))^2$ for the exact pointwise contraction.
    Given the current state, $P(Yw)$ is Gaussian with pointwise
    variance $ht$. The incremental variant substitutes
    $(h/4)P[f''(PY)(P(Yw))^2]$ for $(h^2/4)P[f''(PY)t]$.
    The local difference is centred with RMS $O(h^2)$.
    Under stability and moment bounds this is consistent with strong
    order $3/2$. No new random draw or basis loop is needed.
    The work per step is $O(N^d\log N)$ on supported periodic grids.

    On the masked $N=16$ test, the coupled variant difference fitted
    1.556 [1.526, 1.583] in the paired design and 1.525 [1.474, 1.577]
    independently. The six conditional unbiasedness checks also passed.
    [Frozen evidence](validation_evidence.csv) ·
    [Replay costs](performance.md#multiplicative-replay-cost)

## Multiplicative ERKM1.5

For smooth noise on untamed, unreflected periodic Allen–Cahn, set
`scheme="erkm15"` and `noise_type="multiplicative"`. It uses the same
replay pair as Wagner–Platen, with an independent keyed stream. Its fixed
stages require `order=1`. Order 1.5 requires a pointwise reaction or
mean-only noise. With spatial noise and a non-identity mask, the
difference from EWP falls toward order one. Use `dealiasing_fraction=None`
or choose `scheme="ewp"` for higher order. Even a fraction of 1.0 drops
Nyquist. A fraction that retains every mode is also an identity mask.
Concrete masked-cubic configurations with non-mean noise warn at
construction. It has no Hessian or direction sum and costs $O(N^d\log N)$ per step.

??? example "Stages and scope"

    Use equations (4)–(5) and the all-ones variant of Table 1, which
    the authors use as V1. For $b(Y)=Y$, the six diffusion stages reduce
    algebraically to pointwise expressions in $\Delta W$, $I$ and $c$.
    The code evaluates the masked drift at all five active drift stages.
    At zero noise these reduce to two deterministic drift evaluations
    with midpoint semigroup placement. This is not an ETDRK update
    with nonlinear drift. For pure heat it agrees bit for bit.

    The exact constant-factor reference gave order 1.499 [1.482, 1.517]
    by paired bootstrap, and 1.514 [1.494, 1.533] independently. The
    cubic measurements are **DIAGNOSTIC**. The spatial EWP–ERKM
    difference fitted 1.044 at $N=8$ and 1.427 at $N=16$, below 1.5.
    The ERKM1.5 self-reference at $N=64$ fitted 1.805.

    Without masking, the EWP–ERKM difference slopes were 2.061 and 2.042
    at $N=8$ and $N=16$. ERKM slopes against fine EWP were 1.795 and 1.796.
    These are fixed-grid diagnostics for the cubic.

    A masked spectral drift is nonlocal. The mixed stage contrast gives
    $I F'(Y)[Y]$ instead of $F'(Y)[Y I]$. The trace contrast uses the local
    $cY^2$ inside the pointwise expansion, whereas the required
    contraction sums $(P(Yg_j))^2$ over the noise directions. The stochastic stage contrast
    applies the integrated noise after the drift evaluation, while
    Wagner–Platen applies the drift derivative to the noise-weighted
    state. These need not agree, because the mask does not commute with
    spatial multiplication. The measured rates therefore do not
    establish order 1.5 for general spatial noise and masked cubic drift.

    [von Hallern, Mißfeldt and Rößler, Eqs. (4)–(5), Table 1 and Theorem 2.2](https://arxiv.org/abs/2412.08299) · [Published version](https://doi.org/10.1093/imanum/drae064) ·
    [Exact reference](exact_results.md#multiplicative-heat-flow-with-a-spatially-constant-factor) ·
    [Frozen evidence](validation_evidence.csv) ·
    [Replay costs](performance.md#multiplicative-replay-cost)

::: exponax_spde.TamedPolynomialNonlinearFun
::: exponax_spde.TamingOrderWarning

::: exponax_spde.stepper.phi1

::: exponax_spde.SchemeScopeWarning

## Multilevel Monte Carlo (validation)

The estimator sums a coarsest-level mean and independent means of
fine-minus-coarse payoffs. Each difference shares its Brownian path
through increment coarsening. For sampling variance budget $v$, the
allocation is proportional to the square root of correction variance
divided by measured cost. Separate pilots estimate variance and bias.
[Giles (2015), §§1.3, 2.1 and 3.1](https://doi.org/10.1017/S096249291500001X)

The fixed-grid geometric-mode problem has an exact second moment. The
linear reaction–diffusion problem also has an exact Gaussian target,
but explicit reaction gives a non-exact finite-step transition. Moving
the reaction into the analytic symbol instead gives the exact
Ornstein–Uhlenbeck update: the coupled corrections vanish to round-off
for both array and joint increments.

??? example "Why the variance study uses a fixed sample count"

    The original geometric correction-variance intervals met their rate
    bands, but the variance estimates missed the precision ceiling. The
    fourth moments were poorly resolved by the pilots. The fixed-count
    rerun keeps the rate bands and the 4% standard-error ceiling, using
    fresh keys, whole-pair resampling in groups, and a sample kurtosis for
    every level. Estimator cost and complexity are not inferred from the
    correction slope alone. [Historical evidence](validation_evidence.csv)

    At 1,048,576 paths per level, geometric EM gave $\beta=0.972$ (99%
    interval 0.958–0.986), and Milstein gave $\beta=2.037$ (2.015–2.059).
    The maximum variance RSE was 1.71%. Across all 12 case/target
    combinations, the largest one-sided 95% upper limit on the repeated
    MSE divided by the squared target RMSE was 0.479, below 1.5.
    The finite-target work comparison is diagnostic.
    [Full measurements and allocations](https://github.com/GVourvachakis/exponax-spde/blob/main/validation/mlmc_phase_one_results.json)

### Nonlinear Allen–Cahn · DIAGNOSTIC

At fixed spatial resolution, the coupled payoff is the spatial mean of
the squared state. The fourth moment is diagnostic. The expected
correction-variance slopes are two for ordinary ETDRK1 and three for
corrected ETDRK2 when leading stochastic strong errors dominate and the
payoff retains their leading variation. Smooth forcing alone does not
guarantee that the tested steps are in that range.

At 64 points, ETDRK1 fit 2.149 (99% interval 2.135–2.163). Corrected
ETDRK2 fit 3.508 (3.490–3.524), wholly above its predeclared upper
bound of 3.35. Its adjacent slopes decreased under refinement.
Both methods cleared the variance-precision ceiling. The study stopped
at the rate miss, before the independent reference, allocations and
repeated-accuracy checks. This is not a validated work comparison or a
different claimed order. [Frozen diagnostic rows](https://github.com/GVourvachakis/exponax-spde/blob/main/validation/mlmc_nonlinear_diagnostic.jsonl)

[Giles](https://doi.org/10.1017/S096249291500001X) supplies the work
allocation and weak-tail heuristic. [Barth, Lang and Schwab](https://doi.org/10.1007/s10543-012-0401-5)
study multilevel discretisation of parabolic SPDEs, not these fixed-grid
payoff rates.

### Finer nonlinear Allen–Cahn levels

On fresh keys, the adjacent slopes on levels 8–9 were 2.003
(99% interval 1.938–2.069) for ETDRK1 and 3.114 (3.054–3.172) for
corrected ETDRK2. The maximum variance relative standard error was 1.31%.
The full-range fit and a weighted two-term variance fit were diagnostic.
The latter was consistent with a positive stochastic leading term plus a
higher-order contribution. These are fixed-grid measurements, not an
order result for the continuum equation.
[Variance and fit results](https://github.com/GVourvachakis/exponax-spde/blob/main/validation/mlmc_fine_variance.jsonl)

The independent single-level reference at level 7 met the weak-tail
and sampling-precision checks. All eight 32-repetition accuracy checks
passed. The largest reference-adjusted 95% upper limit on the ratio of
MSE to squared target was 1.452 against the limit of 1.5.

At the tightest tested target, corrected ETDRK2 took about 6.3 times
less wall time with MLMC than with single-level sampling. MLMC with
ETDRK1 was slower throughout the tested range. This comparison is
diagnostic and matches the accuracy target, not the realised error.
[Allocations, errors and work](https://github.com/GVourvachakis/exponax-spde/blob/main/validation/mlmc_fine_accuracy.jsonl)

### Choosing the coarsest level

In the same Allen–Cahn case, starting ETDRK1 at level zero gave a
high-variance payoff and a high-variance first correction. The rounded
allocations imply variances about 0.34–0.38 and 0.29–0.31, compared with
about 0.023–0.029 for the finest payoff. Levels zero and one used
68–73% of the earlier MLMC work. A separate pilot measured both
single-payoff variance and coupled-correction variance for each level.

The new study chose the coarsest level from the pilot while holding the
finest level fixed. It replaces the level-zero base payoff by the
uncoupled payoff at the chosen level and keeps the remaining coupled
differences. [Giles](https://doi.org/10.1017/S096249291500001X) gives
the allocation criterion. [Haji-Ali et al.](https://doi.org/10.1007/s40072-015-0049-7)
discuss fixing the coarsest mesh when larger meshes are not usable.

The pilot chose level three for ETDRK1 and level one for corrected
ETDRK2 at the four tested targets. At the two tightest targets, ETDRK1
used 8.3–9.6% of the level-zero estimated work and ran faster than
single-level sampling. Corrected ETDRK2 used 83–97% of the
level-zero estimated work. All eight selected-hierarchy accuracy
checks passed against the independent level-seven reference. These
are diagnostic equal-target comparisons,
not equal-achieved-error or general speed claims.
[Full pilot, allocations and accuracy](https://github.com/GVourvachakis/exponax-spde/blob/main/validation/mlmc_coarsest_results.jsonl)

The [experimental MLMC API](experimental.md#multilevel-monte-carlo)
provides the same coupled increment and selection protocol with a
deterministic step-count cost by default.

## Adaptive stepping (validation)

A state-based dyadic controller for periodic Allen–Cahn selects from fixed
ETDRK1 steppers before drawing the next noise block. It uses the ratio of
the state norm to the projected cubic-drift norm, limits growth to one
level at a time, and respects grid alignment and output times. A tamed
finest step acts as the backstop. This adapts the state criteria of
[Kelly and Lord](https://doi.org/10.1093/imanum/drx036) and
[Campbell and Lord](https://arxiv.org/abs/1812.09036).
[Chen, Dang and Hong](https://doi.org/10.1093/imanum/drae009) analyse
adaptive additive stochastic Allen–Cahn. Those results do not prove
convergence for this dyadic implementation.

Coarsening exact additive convolutions or summing multiplicative Wiener
increments lets fixed and adaptive runs share the same Brownian path.
The forced coarse and fine ladders test the coupling, while changing
the unseen suffix tests that it does not affect the current decision.
The output times lie on the largest-step grid and are hit exactly.

Batched paths can have unequal step counts. The ratio of useful steps
to executed loop lanes measures this imbalance, but does not include
the cost of selecting among several compiled branches. Strong errors
and cost comparisons are diagnostic. [Verification rows](validation_evidence.csv)
· [Error-controlled rejection follow-up](https://github.com/GVourvachakis/exponax-spde/issues/90)

In the large-initial-data experiment, the coarsest three untamed fixed
levels became non-finite on every path for both noise laws. Adaptive
paths stayed finite, using a mean of four backstop steps per path. Tamed fixed
stepping also stayed finite, but its coarser levels incurred larger
errors. These are diagnostics for the tested finite grid, not a
stability guarantee. See the [complete comparison](https://github.com/GVourvachakis/exponax-spde/blob/main/validation/adaptive_study_results.jsonl).

### Gathered adaptive replay (validation)

A single ETDRK1 update gathers the propagator and cubic coefficient
for the selected level. The controller's cubic spectrum is reused by
the untamed step. For each largest-step slab, public increment sampling
and coarsening prepare a table of aligned dyadic kicks with the correct
covariance. The selected kick is gathered from that table. The bank
does not grow with the total rollout horizon. Preparing it before the
updates does not affect predictability because the step selector never
reads the bank.

The earlier switch and the gathered kernel replay the same noise.
The four original noise and initial-data cases retained their
controller decisions and matched to within $10^{-14}$ in the raw
Fourier outputs. The remaining differences are round-off under
different batched operation grouping. The fixed-step backstop still
tames the cubic in physical space. [Exact verification](validation_evidence.csv)

The replay measurements distinguish executed branch updates from
active lane counts, and time the full coupled rollout separately from
a step with an already supplied kick. Speed and stability results are
diagnostic. No new public interface or rejection protocol is provided.

### Adaptive direct draws (validation)

The controller selects the width before sampling its increment. Direct
draws replace the replay bank with one fresh exact OU or Wiener draw per
step. The linear propagator, projected cubic coefficient and kick
amplitude can be gathered from level tables or computed from the chosen
width. Both coefficient paths agree with a high-precision reference.
The update comparison scales by the sum of the term magnitudes because
the propagated field and cubic term can nearly cancel. The gathered
update matches the public ETDRK1 step exactly.
[Exact verification](validation_evidence.csv)

For the linear controls, the additive modal Gaussian law and the
mean-mode geometric law apply at each output time for predictable
widths. Those controls isolate the draw and time selection from
nonlinear discretisation error. The parameter `delta` selects widths.
It does not estimate or control error. Rejection and conditioned OU
bridges remain a [separate follow-up](https://github.com/GVourvachakis/exponax-spde/issues/90).

**Endpoint bias (diagnostic).** Each adaptive route was below the fine
fixed reference for mean square field in seven of eight cases. Six
cases were below it for both the direct and coupled routes. In ordinary
cases the coupled estimates were 3.3–4.2% low, including −2.95 combined
standard errors for the additive $64^2$ grid. Direct and coupled
estimates agreed within 1.4 combined standard errors. The shared
direction points to weak time-step bias, not to the direct draws.
[Endpoint estimates](https://github.com/GVourvachakis/exponax-spde/blob/main/validation/adaptive_direct_results.jsonl)

The separate all-level gate scrambles proposals using the current
Fourier mode, then aligns the step to the output grid. All four law and
coefficient-strategy combinations passed the 1% family-wise gate on
8,192 fresh paths each. The least-used width accounted for 10.66% of
steps, above the 5% gate.

**Matched-RMS timing (diagnostic).** Time the two bracketing fixed levels
and interpolate in log time against log archived RMS. Selecting only the
finer endpoint had compared ordinary adaptive runs with untamed fixed
runs at 52–57% of their RMS. With the bracket, direct adaptive was
0.69–0.92× as fast as untamed fixed in the ordinary cases, and
2.05–2.45× and 3.19–3.68× as fast as tamed fixed in the stiff 1-D and
2-D cases, respectively. Speed is matched comparator time divided by
direct time. The stiff untamed brackets cross a sharp change in RMS and
the next wider archived levels were non-finite. Do not extrapolate these
timings to a stability or error-control claim.
[Timing and bracket rows](https://github.com/GVourvachakis/exponax-spde/blob/main/validation/adaptive_direct_brackets.jsonl)
