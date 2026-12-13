# #190b pre-registration: coupled Swift–Hohenberg and Ginzburg–Landau

Registered 2026-12-13, before C1 or pilot sampling. Stage A runs C1 and
the sizing pilot only. Stage B production requires Claude's review of
this registration, C1 and the pilot. Any specification change requires a
dated addendum before production. A failed gate is reported as a
specification error. No tuning or reuse of its production keys.

## Continuum reference and finite experiment

Use the [revised 23 November 2004 text](https://www.hairer.org/papers/AmplLarge.pdf)
of [Blömker, Hairer and Pavliotis (2005)](https://doi.org/10.1007/s00220-005-1368-8).
Theorem 1.1 and (1.5) bound the Lᵖ norm of the physical time-space supremum
error by Cκ,p ε^(3/2−κ) for suitable joint realisations. The August 2004
arXiv v1 uses Theorem 1.2, (1.3) and Definition 3.2 in place of
Theorem 1.1, (1.5) and Definition 3.4.

| Hypothesis in the revised text | Fixture |
| --- | --- |
| Real periodic Swift–Hohenberg (SH) on [−L/ε,L/ε], slow domain [−L,L], detuning zero when L lies in επℕ | L=2π, ε=.2,.1,.05,.025, carrier Nε=2/ε=10,20,40,80. The grids start at zero on the same tori. |
| SH drift −(1+∂ₓ²)²U + ε²νU − U³, growth measured on the slow scale | ν=1, critical number 1, reactivity ε², polynomial (0,0,0,−1). |
| (1.1), Assumptions 7.3–7.4 | Additive, real space–time white noise of physical intensity ε³, DC included. q̂≡1 is bounded and globally Lipschitz. The periodic square-root comparison holds with zero error, as in Example 7.5. |
| (1.2), Definition 3.4 | A₀(X)=0.4+0.2 exp(iX/2) is deterministic, uniformly H¹, with the Gaussian part of the admissibility decomposition set to zero. Set U₀(x)=2ε Re(A₀(εx)e^(ix)). |
| (1.4) Ginzburg–Landau (GL) | μ=ν, D=4, g=3, circular complex white noise of rate q̂(1)=1, including DC. Each real channel has rate 1/2 by Lemma A.2. |
| Theorem 4.1, (7.4), Proposition 7.8 | Couple the complex GL mode K to the positive SH mode Nε+K for −Nε<K<Nε on each slow time interval. The real SH field includes the conjugate negative mode. All unpaired modes are independent. |
| T₀ and continuum supremum | T₀=1, ΔT=1/400, dtSH=ΔT/ε², dtGL=ΔT. SH uses 16Nε points and GL 4Nε points, ETDRK2 and dealiasing fraction .5 in both. |

The theorem does not cover the Galerkin/time-discrete pair. In particular
the computed maximum is a grid and time-point maximum. N1 checks finite
discretisation sensitivity separately.

## Joint increments and normalisation

Write ℓ=2L=4π. Sample in Fourier-series units (raw FFT divided by its grid
size). For SH use V=U/ε and slow time T=ε²t. Its positive, non-Nyquist
Fourier-series coefficient has complex Wiener rate
ε³·ε⁻²·ε⁻²/(ℓ/ε)=1/ℓ. GL has the same complex rate, the sum of its
two real-channel rates. SH DC and the unpaired Nyquist coordinate are
real with variance equal to the full modal power. Positive interior
coefficients are circular with half that variance in each real part.

For K coupled, use rates r=ν−(K+εK²/4)² and s=ν−K².
A unit-rate circular Gaussian pair of step convolutions carries powers
I_h(2r), I_h(2s) and real conjugate cross-covariance I_h(r+s), where
I_h(z)=h φ₁(hz). Factor these analytically known covariance matrices
before drawing, with the equal-rate pair using the same sample.
Use the factor 1/√ℓ and transform SH to raw increments by ε nSH.
For GL, if C_K are full complex Fourier-series increments, then the
real-channel coefficients are (C_K+conj C_−K)/2 and
(C_K−conj C_−K)/(2i). Convert each to raw rFFT by nGL. Independent
full-series C_K outside the coupled band give the remaining GL modes.
Use only supplied-increment, coarsening and public step calls.

For pilot controls, share all common Fourier coordinates. At the coarse
SH Nyquist, use √2 times the real component of the newly paired fine
mode so the real variance remains unchanged. Extra GL modes beyond the
baseline grid are independent of the SH and original GL modes.
For a half step, draw two independent jointly coupled SH/GL increments
and coarsen each model using its own propagator. Spatial controls at the
same time step use those same coarsened kicks when running the time
control alongside them.

## C1 main exact-linear family (stage A)

Keep the spatial grids, ΔT and T₀ above. Use ν=−1, zero initial data,
zero SH polynomial, g=0. At each ε use 4,096 independent paths in groups
of 128. Simulate the linear chain's state before its last step by
aggregating its independent kicks in law over T₀−ΔT using the same
covariance formula. Draw the final step separately on that state with
the registered joint sampler and apply both public steppers. This is
exact in law from zero by the linear semigroup. A small supplied-kick
fixture also replays two adjacent steps and their coarsening through the
public path. Check replay exactly and coarsening to 1e-12 normwise.

At every ε and K=0,±1,±2,±5 record 8 results: SH (V after shifting mode
Nε+K to K) and GL powers, their individual real and imaginary variances,
the real conjugate cross moment, and the difference power. Independently
compute the reference with the continuous-time Itô integrals from 0 to
T₀. In particular, calculate the difference power by integrating
(expm1((r−s)t) exp(st))²/ℓ, which avoids subtracting near-equal powers.
For a centred circular pair with powers v,w and covariance c, a complex
square has SE equal to its mean divided by √M, each real square has SE
√2 times its mean divided by √M, and Re(S conj A) has SE
sqrt((vw+c²)/(2M)). The RSE uses the observed sample SE divided by the
magnitude of the observed moment. The K=0 difference is excluded from
the statistical family (exact target zero); compare the two solver
outputs normwise to 1e-12. For the other 220 comparisons apply the smaller
of 5 and the two-sided normal Bonferroni threshold for family α=.01.
Require observed RSE ≤4% in each positive-target comparison. The largest
analytical CV is √2, giving at most 2.21% planned RSE. At ε=.2 the most
separated rate pair still has a nonzero, positive covariance.

C1 uses NumPy PCG64 SeedSequence entropy [104190101, i] for each ε index
i in ascending carrier order, with independent normals drawn sequentially
for the initial aggregate and final increment in each batch. The replay
test uses entropy [104190102, 0]. Keys are disjoint from the pilot.

## Pilot and proposed production sizes

Run 64 independent paths per ε with JAX key fold_in(104190201,i);
fold in the absolute path and slow-interval indices before splitting for
the spectrum and joint-pair draws. At the smallest ε, use one joint
finest-mode and finest-time draw for the baseline and all three controls.
No production sample draws are permitted in Stage A.

On each path retain the time maximum of the spatial maximum squared and
the time maximum of the spatial mean squared of E=V−π_εA, including t=0.
For π_ε use the full GL Fourier series evaluated exactly on the SH grid
and the carrier e^(ix). The finite-time step control observes all 800
time levels on the fine path. Retain the terminal K=0,±1 powers of both
models as a diagnostic. Report S₂ (square root of the mean of the first
path statistic) and R₂ (square root of the mean of the second), and
relative changes for the three paired controls.

From 2,000 resamples of whole paths per ε, use the empirical upper 95%
bootstrap quantile of CV(max |E|²), using NumPy SeedSequence
[104190202,i]. Apply the delta method. The provisional path count for
4% RMS RSE is ceil((CV₉₅/.08)²), rounded up to the next multiple of 64
and capped at 4,096. Report a size beyond the ceiling as infeasible.
Keep the provisional count separate from any reviewed production
decision. The specified 64-path pilot is an early sizing estimate.
For pilot warnings, flag any non-decrease in S₂ or any absolute paired
control change above 5%. An addendum proposes any remedy before production.

## M1, M2 and N1 (stage B, pending review)

Reserve JAX seed 104190301 for production, folded in by carrier index
and path as for the pilot, and NumPy seed 104190302 for bootstrap
families. Production estimates must have observed S₂ RSE ≤4% per ε.
For M1, bootstrap whole paths independently by ε, with 20,000
resamples and three one-sided Bonferroni upper bounds at family α=.01.
Require each bound on S₂(ε/2)/S₂(ε) to be below 1. For M2 use those
same resamples and the unweighted slope over .1,.05,.025. Require its
one-sided 99% lower bound to be at least .25. The theorem supplies an
upper bound on the error with an unknown constant, so a steeper decrease
passes. The maximum over O(1/ε) grid points adds a √log factor in the
heuristic, giving an expected slope near .42. R₂'s slope (heuristically
near 1/2) and terminal K=0,±1 modal powers are diagnostics.

N1 uses the baseline paths at ε=.025. Refine separately to 32Nε SH
points, ΔT=1/800, or 8Nε GL points with independent new modes as above.
Require the absolute paired S₂ change to be at most 5% of the baseline
for each control. Report the paired-bootstrap uncertainty without a
second acceptance bound.

## 2026-12-13 addendum: proposal after the Stage A pilot

S₂ decreased across the four registered ε values. At ε=.025, doubling
the Swift–Hohenberg grid changed S₂ by +1.30%, halving ΔT by +1.37%,
and doubling the Ginzburg–Landau grid by +10.00%. The latter exceeded
the registered 5% early-warning threshold. Its descriptive paired 99%
interval was [+7.86%, +12.29%]. This is a pilot warning and no production
verdict was evaluated.

Proposed for review: use 8Nε Ginzburg–Landau points at all four rungs
and compare to 16Nε at the smallest ε in N1. Preserve the forcing law,
coupling band, joint convolution, 5% threshold and the Swift–Hohenberg
and time controls. Newly resolved Ginzburg–Landau modes remain
independent beyond the coupling band. A reviewed, separately keyed pilot
would establish whether this baseline controls the cutoff sensitivity
and recompute the sizing estimates. The current results do not establish
that this change will pass N1. No pilot rerun or production sampling
under the proposal occurred in Stage A.

## 2026-12-13 addendum: Stage B review and fixed observation set

> D51 review (round-104): the registration, C1 and the pilot are reviewed. Stage B production may start once the dated addendum specified in the round-105 prompt is committed and gate S0 passes, using the registered keys 104190301 and 104190302. A failed gate stops the run as a specification error.

The 8Nε/16Nε proposal is withdrawn. Keep the 16Nε SH and 4Nε GL
baseline at ΔT=1/400 for all four rungs. The review reproduced the
smallest-ε pilot S₂=0.244231 and found the following changes.

| Control at ε=.025 | Registered observation set | Baseline points, times and modes |
| --- | ---: | ---: |
| Double SH grid | +1.30% | −0.06% |
| Half time step | +1.37% | −0.02% |
| Double GL grid | +10.00% | −0.02% |

The full GL refinement raised pilot R₂ by 8.03%. A Gaussian extra-band
calculation predicted 7.6%. The original controls changed the
observation set by including denser grids or independent extra modes.
The comparison on the original observation set isolates discretisation
for those observables.

For amended N1, evaluate E at the baseline SH grid points and at only
the 401 baseline times, including t=0. Form π_εA from only the
modes −2Nε ≤ K < 2Nε, retaining the original complex Nyquist
coordinate convention. Compare the three refinements on shared paths.
The gate is |ΔS₂|/S₂ ≤5% for each refinement. Report the two-sided
99% paired percentile bootstrap interval with 20,000 resamples.

Record the original full-observation changes separately as diagnostics.
At every ε also record the S₂ and R₂ changes on doubling the GL grid
with independent extra modes. Share all original modes by cropping
from that finest GL draw. For the Gaussian prediction, let v_K be the
terminal Fourier-series power of the unit complex-rate linear GL mode,
I_T₀(2(ν−K²))/(4π). The independent extra-band contribution to the
point variance of 2 Re(Ae^(ix)) is 2 Σ v_K over the added modes. Predict
the relative R₂ change by sqrt(1 + 2 Σ v_K/R₂²) − 1. This is a
descriptive tail estimate for the spatial mean-square statistic and is
expected to be roughly constant across ε.

Use 1,024 paths per ε, streamed in batches of 32. Report the separately
registered pilot RSE sizing result as well as observed production RSE.
Use JAX seed 104190301 and NumPy seed 104190302. Fold JAX keys in by
ε index, path and slow-interval index as registered. For N1 and its
diagnostics, continue the NumPy sequence after the M bootstrap, using
the same resampled path indices for the baseline and all paired
refinements. M1 and M2 retain their registered one-sided bounds, family
and decision rules.

S0 is deterministic and precedes production. Turn off both cubics and
advance a Fourier state with unit coefficients and zero supplied kicks.
For all four ε and ν=±1 compare every returned SH rFFT mode m against
exp(ΔT(ν−(K+εK²/4)²)), K=m−Nε, and each GL rFFT channel against
exp(ΔT(ν−K²)). The negative GL modes share the even symbol with
their stored positive counterparts. For each model and each ν use
1e-12 relative tolerance in the maximum norm, scaled by the maximum
reference magnitude. Include DC, Nyquist and all modes with
underflowing propagators. Report each model's maximum absolute and
relative errors.

Re-run C1 with its registered keys on the final executable tree and
compare all emitted numbers to Stage A. Attribute the C1 evidence to
that re-run. Attribute S0 and the production rows to their own runs.

## 2026-12-13 addendum: Stage A sizing disclosure

> D53: The #190b Stage A sizing pilot used 64 paths per ε, below the AGENTS.md minimum of 1,024 paths for statistics of unknown law, because the round-104 prompt specified that size. The registration discloses the deviation and records the pilot's per-ε sizing results. Production used 1,024 paths per ε and asserted the registered 4% relative-SE bound directly, with observed values of at most 0.245%, so no row is resized. The AGENTS.md minimum stays in force for later studies.

The 64-path sizing result is provisional. The reviewed Stage B addendum
set the production count independently to 1,024 paths per ε. The
production implied CV of the squared error is 2√1024 × RSE, using
the observed relative standard error of S₂ as a fraction.

| ε | Pilot S₂ | Pilot RSE | Pilot bootstrap CV₉₅ | Provisional paths | Production RSE | Production implied CV |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 | 0.619665344 | 1.015850% | 0.184496720 | 64 | 0.244559% | 0.156517986 |
| 0.1 | 0.452103235 | 0.733688% | 0.138311445 | 64 | 0.190596% | 0.121981472 |
| 0.05 | 0.329604797 | 0.733010% | 0.131573297 | 64 | 0.171164% | 0.109544709 |
| 0.025 | 0.244230983 | 0.671127% | 0.132828001 | 64 | 0.164986% | 0.105591000 |

The production rows stand. No row is resized. The 1,024-path minimum
for pilots of unknown laws applies to later studies.
