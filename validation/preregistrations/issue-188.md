# #188 pre-registration for lattice counterterms and Wick drifts

Frozen on 2026-12-12 at base 93a7bc5, before sampling. The reference
linear drift is −ν|k|²−m with ν,m>0 on the periodic box of side L and
volume L^d. The basis is real and L²-orthonormal. The cutoff is the
complete Cartesian N-point grid on each axis, keeping the even
Nyquist frequency once. The cubic dealiasing mask does not filter
the reference forcing. The multiplicity is two for an interior
frequency along the compressed last FFT axis and one at zero and
even Nyquist. Drop DC only when the mean switch is off.

The scalar API takes a periodic unreflected additive Allen–Cahn or
diffusion stepper for its public forcing profile and geometry, or
an explicit d, L, N, σ, spectrum and mean switch. Both forms take
ν and m. For an amplitude use the explicit total complex rate
σ² q(k), shared equally between real channels. The same scalar sum
then gives c=E|A|². The natural-log subtraction in d=2 is
σ² log(N)/(4πν) for this square cutoff at fixed L. It is the
white-noise comparison even for a coloured profile. Dimensions
one and three have no prescribed subtraction. The three-dimensional
value is a linear diagnostic only.

Record a gate miss as FAIL, specification error. Stop without tuning.
A changed specification requires a dated addendum and fresh keys.
Numerical gates use the locked CPU float64 environment. Normwise
bounds use the maximum absolute reference value and require exact
zero for a zero reference. Gates W1 and W4 allow 1e-13 and 1e-12
respectively for double-precision summation, transforms and ETDRK
coefficient evaluations, well below a missing multiplicity or drift
term at these grid sizes.

## W1 — independent finite sum

Use d=1,2,3, N=7,8, L=5, ν=0.75, m=0.6, σ=0.4 and both DC
switches. Compute the full signed Cartesian frequency lattice
independently in NumPy. Use Matérn exponent 0.7 with length scale
0.8, or directional Modes with weights (0.75,1,1.25) at DC,
(1,…,1) and (floor(N/2),…,floor(N/2)), including antipodes once.
Compare c to σ²/L^d times the sum of q_k/[2(ν|k|²+m)].
Check both explicit and scalar-stepper forms, cutoff, DC and the
specified subtraction. The record is frozen.

## W2–W3 — stationary point law and Gaussian contractions

Use N=7 in d=1 and N=8 in d=2, L=2π, ν=1, m=0.75, σ=0.5,
h=1/4, Matérn exponent 1/2 and DC on. Use three linear chains at
each dimension: scalar additive reaction–diffusion with zero point
drift, real-coefficient Ginzburg–Landau with g=0 and circular
forcing, and complex Ginzburg–Landau with g=0 and α=0.35. Circular
forcing has per-channel rate σ²q_k/2. For each of 131,072 paths
draw the exact stationary initial state by independently filtering
NumPy real white fields in Fourier space, with the factor
sqrt(σ²q/[2(ν|k|²+m) dx^d]) for the real case and an additional
1/√2 per channel for the complex cases. Advance one public step
and read the origin. Stationary initial draws use
SeedSequence([980201,d,case]), case 0,1,2 in the order above. Noise
uses key 980202 folded by d, case and path index. Stream chunks of
256, accumulating first and second product moments on the host.

W2 measures X² or S=|A|² against the finite-lattice c. W3 uses that
exact c in the contractions. For the real Gaussian gate X⁴,
(X³−3cX)X and X³−3cX with targets (3c²,0,0) and variances
(96c⁴,42c⁴,6c³), from E[X^(2j)]=(2j−1)!! c^j. For each
circular complex Gaussian gate S² and (S−2c)S with targets
(2c²,0) and variances (20c⁴,8c⁴), from E[S^j]=j! c^j.
The W2 variances are 2c² (real square) and c² (complex power).

Use one 20-comparison family. Require
|z| ≤ min(5, Φ⁻¹(1−0.01/(2·20))) and observed RSE ≤4% for
nonzero targets. Report analytic and observed SE for every statistic.
Nulls use absolute SE, sizing for a 0.1 contrast relative to
c², c^(3/2), or c² for the real fourth, real third and complex
fourth contractions respectively. For the most variable null use
CV=sqrt(42)/0.1 in the power formula (equivalently sqrt(42) divided
by the fractional contrast); 131,072 covers a 0.15 c² contrast
for that null at 99.9% power using the five-SE rule.
For the remaining nulls 131,072 covers the 0.1 contrasts.
The largest nonzero-target CV is sqrt(96)/3, giving a planned
RSE below 1% at this count and at least 99.9% power for a 10% contrast.

## W4 — deterministic shifted-symbol oracle

Use d=1,2, N=12, L=2π and h=1/16. Set c=1/8, half-rule cubic
mask (each integer |k|≤2), and ETDRK orders 1–4. Allen–Cahn uses
λ=0.65, ν=0.5 and taming off. The amplitude presets use μ=−0.5
and g=1.5. Real Ginzburg–Landau uses ν=0.5. Complex Ginzburg–Landau
uses ν=1, α=0.35 and β=0.4. Use direct Fourier-space fallback or
analytic phi functions in an independent NumPy complex-FFT ETDRK
step with the same cubic. Shift the constant symbol by +3λc for
Allen–Cahn, +2gc for real Ginzburg–Landau and +2gc(1+iβ) for
complex Ginzburg–Landau.

Start with s=Σ_j x_j. For Allen–Cahn use
0.2+0.12 cos(s)+0.04 sin(4x_1). The amplitude adds the imaginary
part 0.1+0.1 sin(s)−0.03 cos(4x_1). Supply the rFFT of the known
physical kick 0.01 cos(s) in the real channel and 0.02 sin(s) in
the imaginary channel if present. Compare the public supplied-step
output against the oracle plus this same kick. This fixes the
propagator split as well as the polynomial convention. Use
wick_variance=None defaults in the separate W5 checks.

## W5 and W6 — compatibility and exclusions

W5 checks exact equality of omitted and explicit wick_variance=None
for all three classes in d=1,2 and orders 1–4, using the W4 initial
data, σ=0.1 and key 980203 folded by dimension and order. Compare
default-path state fingerprints against an execution of the same
probe at the merge base. Retain all 102 locked existing fingerprints,
the 1,016-row prefix and every previous registered test file.

W6 checks non-None requests in d=3, the Newell–Whitehead–Segel
preset, and Allen–Cahn configurations with taming, Lie, Strang,
Taylor, multiplicative forcing, Wagner–Platen or ERKM stages. Verify
the reason class and scope link. Reject negative, nonfinite or
nonscalar wick_variance. Zero remains an opt-in request and uses
the same scope checks, with zero drift shift.

## Diagnostics

Use white forcing on the full square (or cubical) periodic cutoff,
L=2π, m=1, DC off. For 2-D take N=16,32,64,128,256 and
(ν,σ)=(1,1) and (1/2,0.3). Record c_N, differences per doubling
and the value after subtracting the specified log term. Also record
the one-dimensional c_N convergence on the same ladder and
c_N/N in d=3 at N=8,16,32,64,128 with (ν,σ)=(1,1).

For the nonlinear comparison use periodic 2-D Allen–Cahn at
N=16,32, L=2π, ν=1/2, σ=0.3, λ=1, ETDRK2, the half-rule cubic
mask and taming off. Use the same white reference with m=1 and DC
off for both the counterterm and the forcing. Run 128 paths from
constant 0.2 to T=1/2 with h=1/32, all in chunks of 32. Split
key 980204 by resolution, then fold in the path index. Pair the
plain and Wick runs with common Gaussian draws at each resolution.
Report endpoint spatial mean-square and the paired difference with
its SE. There is no acceptance band or claim of continuum
convergence.

## 2026-12-12 addendum — clarify the null contrast

The two different fractional contrasts stated for the real fourth
contraction should read 0.15 c² throughout. Its analytic SD is
sqrt(42)c², so ceil(((5+3.09)sqrt(42)/0.15)²) is below 131,072.
The real third and complex fourth contractions retain their 0.1
contrasts. No sample count, key, reference, tolerance or verdict changes.
This clarification precedes all sampling.

## Addendum, 2026-12-13

### W5 archive

The merge-base probe's 24 omitted-keyword states are stored at
`validation/baselines/issue-188-w5-defaults.json`
(SHA-256 `b000893699d025dd45973b75f7d80e7401bfe751fab194f77dbbeb07962a8752`).
The adjacent Markdown record gives the source tree
`4b57fdceee843484150a2f612a8220a97dd322f5` and probe command.
`test_locked_w5_default_path` checks all 24 digests in the locked float64
CPU environment. The existing omitted-versus-`None` exact comparison and
102 locked fingerprints remain required.

### Counterterm split

> D46: In lattice_counterterm, divergent_part is the profile's leading term: σ²q∞ log N/(4πν) in two dimensions, where q∞ is the spectrum's high-wavenumber limit (1 for white noise, 0 for decaying or finite-support spectra); zero in one dimension; and None in three dimensions, where finite_part is also None. finite_part is variance minus divergent_part whenever that is defined.

White Matérn has unit limiting power. Decaying Matérn, Band and Modes
have zero limiting power. The two-dimensional split rejects other
profiles. The variance calculation and the Wick drift are unchanged.
W1 keeps the original independent variance target and updates its record
field assertions under D46. Separate regression tests cover the split.

### Renormalised-square diagnostic

Keep the registered nonlinear fixture, horizon, 128 paths, chunks of 32
and the two subkeys of 980204 for N = 16 and 32. Add N = 64 with
independent key 990301. At each resolution the plain and Wick runs share
the same path. Across resolutions the samples are independent. Retain
the raw mean-square and paired-difference lines. Report each treatment's
mean square minus the exact deterministic counterterm c_N, with the
original mean-square standard error. For each adjacent resolution pair,
report the change and its standard error, the square root of the sum of
the two squared standard errors. The comparison remains diagnostic and
has no acceptance band or continuum convergence claim.

Re-collect W1–W6 on the final library tree under D42 using the registered
keys. All gate evidence must agree numerically byte for byte. Diagnostic
differences are limited to the D46 split fields and the extension above.
The 1,016-row prefix remains byte-identical.

The new regression test initially treated the installed dependency versions
as a complete description of the environment. The hosted CPython 3.12.16
slow run failed two digest assertions against the CPython 3.13.18 baseline.
The companion state record contains the original merge-base arrays, checked
against all 24 digests. The test retains the digest gate in the recorded
platform and Python environment. In another CPU environment with the
locked dependencies it uses the repository's existing normwise round-off
bound of 1e-12, with exact agreement for a zero reference. It reports the
maximum absolute and normwise differences. This corrects the new test's
environment qualification. The registered W5 omitted-versus-None gate
and the re-collected evidence are unchanged.
