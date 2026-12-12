# #187 verification pre-registration

Frozen on 2026-12-12 at base 63c21fa. CPU float64 is the numerical gate.
The preset uses the diagonal system in dimensions 1–3. The reduction and
the statistical fixture are one-dimensional. No sampled result selects a
key, path count, step size or threshold.

## G1 and G2 — linear stationary law and circular covariance

Use N=8, L=2π, h=1/2, μ=−1/2, D=4, g=0, ETDRK2, and both mean
switches on. The zero cubic isolates the linear law. It is not the
stationary law of the nonlinear amplitude equation. Use unit-direction
Modes power 0.75, 0.5, 1, 1.25 at modes 0, 1, 2, 4, with unforced mode
3. Use independent amplitudes (0.25, 0.5) on the same pair of spectra and
circular forcing with noise_factor diag(0.5, 0.5) on the common spectrum.
Thus the circular input has real rate q_R(k)=q(k)/4 in each channel
and complex rate q_C(k)=2q_R(k). Let λ_k=μ−Dk². The target power of
each real orthonormal Fourier coordinate is V_c=Q_cc(k)/(−2λ_k)
at stationarity and V_c[1−exp(2λ_k h)] from zero after one step.
Cross-channel covariance is zero.

Use both a zero start and a stationary start drawn independently by
NumPy, with stationary seed 930101, folded by the forcing case using
SeedSequence([930101, case]). JAX keys use 930102 folded by case
(independent=0, circular=1), start (zero=0, stationary=1) and increasing
path index. For a real orthonormal sine and cosine pair, raw rFFT
coefficients are N(a_cos−i a_sin)/sqrt(2L). For DC and Nyquist they are
N a/sqrt(L). Convert to those real coordinates for each comparison.
Check both powers in six real coordinates for each start and forcing
case (48 G1 comparisons) and the covariance of the two channels in
each coordinate for each circular start (12 G2 comparisons). Require
exact zeros at the unforced mode and zero imaginary parts at DC and
Nyquist. The analytic targets are independent of the production symbol
and sampler.

Use 16,384 paths per case/start, in chunks of 256 with host accumulation
of first and second product moments. For Gaussian squares exact
RSE is sqrt(2/16384)=1.105%. For covariance products use analytic
SE sqrt((V_i V_j+C_ij²)/M). The five-SE 99.9%-power count for a
10%-of-power variance contrast is ceil(((5+3.09) sqrt(2)/0.1)²),
rounded up to a power of two. This also covers a normalised 0.1
cross-covariance under Gaussian products. For every comparison require
|z| ≤ min(5, Φ⁻¹(1−0.01/(2·60))) using this SE. Require observed RSE
≤4% for nonzero targets. Report the absolute SE for zero covariance.
Report all estimates, targets, SEs and observed maximum RSE.

## G3 — complex ETDRK2 drift oracle

N=16, L=2π, h=1/16, μ=−0.3, D=4, g=3, σ=(0,0), half-rule drift
mask, key 930103. Use A=0.3+0.12 cos(x)+0.04 cos(5x)
+i(0.2+0.15 sin(2x)−0.035 sin(5x)). Use a full complex NumPy FFT
and retain |k|≤3 before and after the cubic. Independently evaluate
Cox–Matthews ETDRK2 using the real exponential and φ₁, φ₂ from their
analytic integral or special-function forms. This deliberately uses
a different FFT, nonlinear expression and coefficient evaluation.
Compare max absolute error to 1e-12 times the maximum reference
magnitude. FFT and coefficient round-off are O(ε log N) at this size.
The bound allows round-off in both paths and is far below the change
from omitting either channel's contribution to |A|² or the drift mask.

## G4 — uniform nonlinear saturation

Use N=8, L=2π, μ=1, D=4, g=3, σ=(0,0), ETDRK2, half-rule,
h in (1/16, 1/32), and A(0)=(3+4i)/(5 sqrt(12)).
Compare |A|² at T=1 and 6 to the exact logistic law
S(T)=(μ/g)/[1+((μ/g)/S(0)−1)e^(−2μT)], S(0)=1/12.
Use absolute bound h²/2 at both times, of the second-order drift
scale for O(1) parameters. Check that the T=6 distance from μ/g is
at most the exact finite-horizon gap plus h²/2. Key 930104, split by
the public rollout into step keys.

## G5 — replay and coarsening

N=8, L=2π, fine h=1/8, coarse h=1/2, μ=−1/2, D=4, g=0, ETDRK2,
both DC switches on, σ=(0.25,0.5), default Matérn spectra. Start from
A=0.2+0.1 cos(x)+i(0.1+0.1 sin(x)). Draw four fine kicks by splitting
key 930105. Repeat the same supplied operation for exact replay.
Independently sum raw rFFT kicks with weights exp((3−j)hλ).
Compare at 1e-12 normwise relative for the combined kicks and the
coarse versus four fine updates. The bound covers a finite sum of
Fourier operations in float64. Zero references require exact zero.

## G6 — compatibility

Keep all existing API defaults and compare the 102 locked CPU float64
fingerprint hashes with the v0.6.0 manifest. Preserve the frozen
evidence prefix. Check dimension 2 and 3 construction and one step
with N=8, L=2π, h=1/16, default model, uniform (0.2,0.1), key 930106
folded by dimension. Check explicit signature defaults, input guards
and exports.

## Diagnostics

- Cite the existing `test_swift_hohenberg_exact_linear_law` finite-time
  convolution check. In the stable linear symbol, compare the modal
  `ε² S(1+εq)` for r=−ε² and unit input rate against the amplitude
  Lorentzian `1/[2(1+4q²)]` at q=−2,…,2 and ε=1/8,1/16,1/32.
- Compute the two-dimensional stable Swift–Hohenberg ring sum of
  `1/[|r|+(1−|k|²)²]` over 0.75≤|k|≤1.25 on square lattices of
  Δk=1/32,1/64,1/128. Multiply by Δk²/(2π), report values and fitted
  log-log slope for |r|=1/16,1/64,1/256,1/1024, with the local infinite
  radial result π/(2√|r|). This is a linear, finite-lattice diagnostic.
- Compare a deterministic 1-D Swift–Hohenberg–amplitude pair at
  ε=1/8,1/16,1/32, N=32/ε on both grids, physical extent 2π/ε and
  slow extent 2π. Start from A(X)=0.25+0.1 exp(iX). In the
  Swift–Hohenberg stepper, set r=ε², critical number 1, cubic −u³,
  ETDRK2, zero noise, half-rule and h=1/8. Evolve the amplitude with
  μ=1, D=4, g=3, same deterministic options and slow step ε²h.
  At slow T=1/8 compare u to 2ε Re(A(εx)e^(ix)); report the RMS
  physical defect and the relative RMS. Use zero-noise rollout key
  930107 folded by the epsilon index. The illustration has no
  acceptance band and is not a proof of the continuum reduction.

If a gate fails, retain the result as FAIL, specification error.
No tuning. Any repeat requires a dated amendment and fresh keys.

## 2026-12-12 addendum — installation provenance and finite-annulus diagnostic

> D40: Evidence rows that are not yet on main may be regenerated only to correct provenance, using the registered keys and code, and only if every numerical field is byte-identical; the regeneration is recorded as a dated addendum. Rows on main are never rewritten.

The original registration has SHA-256
`38ebce5d26852323d08b0de7f533c7e4f945ac8fe8a24d8275e6efe65a64ef09`.
The 12 rows on PR #215 identify the correct executed library tree.
The installed version label reflects stale development metadata. Reinstall
from the checkout and re-collect the same tests with the original keys.
Replace only the provenance after comparing the complete evidence
output of every row byte for byte. Preserve the 964 rows on main.

For the ring diagnostic, retain the original lattice sums and slope.
With the ring normalised by `1/(2π)`, polar integration over
`3/4 ≤ |k| ≤ 5/4` and the substitution `u = |k|²−1` give the
finite-annulus integral
`[arctan(0.5625/√|r|) + arctan(0.4375/√|r|)]/(2√|r|)`.
For each registered spacing and damping, report the signed relative
deviation of the lattice sum from this integral. Divide each sum by
the annulus fraction
`[arctan(0.5625/√|r|) + arctan(0.4375/√|r|)]/π`
and fit the log-log slope on the same ladder. The supplementary
calculation uses the evidence row as input and remains diagnostic.
