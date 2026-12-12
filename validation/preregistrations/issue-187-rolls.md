# #187 verification pre-registration for two-dimensional rolls

Frozen on 2026-12-12 at base 333d592, before sampling. The public preset
uses two real channels on a square periodic grid, with rolls oriented
along the first axis. Defaults are μ=0, g=3, ETDRK2, the half-rule cubic
mask, σ=0.1, the common mean switch off and Matérn exponent 1. The
private block API stays private. A common spectrum (s_m) gives
(q_C=sigma^2s_m) and (q_R=q_C/2).

Run numerical gates in locked CPU float64. A gate miss is recorded as
FAIL, specification error. Stop without tuning. A changed specification
requires a dated addendum and fresh keys. The round-off bounds below
cover the float64 FFT and stage or matrix products at these grid sizes.
All normwise comparisons use max absolute reference magnitude. A zero
reference requires exact zero.

## R1 and R2 — realness and spectrum

Use N=7 and 8, L=2π, h=1/256, μ=−1, g=0, σ=0.5 and DC enabled.
Probe the public supplied-step map by applying it to each channel unit
vector at all stored modes with a zero increment. Check the two stored
conjugate planes in even N and the zero plane in odd N to 1e-13
normwise. The two off-diagonal entries at first-axis Nyquist must be
exactly zero across every transverse mode.

On each mode compare the ordered eigenvalues of the probed propagator to
exp(h[μ−4(q∓p²/2)²]) at 1e-13 relative to the larger magnitude in the
pair. On first-axis Nyquist the two expected eigenvalues are both
exp(h[μ−4q²−p⁴]), because the odd term vanishes there. This gates the
block spectrum via its exponential. h keeps even the most damped
reference eigenvalues representable.

Use key 970101 folded by N, then split it for a standard normal physical
field and noise. Check the sampled kick and the public stepped raw
rFFT on stored conjugate planes and on an independent NumPy irFFT/rFFT
round trip. Compare the public real step to NumPy's inverse transform
of the Fourier step on the same initial field and key. Use 1e-12
normwise and require a real, finite physical result.

## R3 and R4 — stationary and one-step covariance

Use N=7 and 8, L=2π, h=1/8, μ=−1, g=0, σ=0.5 and DC enabled.
Use unreflected Modes with unit power on these canonical directions:

- Both grids: (0,0), (1,0), (1,1), (−1,1).
- Even grid also: (2,4), (−4,1), (0,4), (−4,4).

Check every forced direction once, including powers and all distinct
covariances of its real and imaginary channel coordinates. Check exact
zero output at every unforced mode. At self-conjugate modes use only
the two real coordinates, and require exactly zero imaginary parts.
For other modes, use the four coordinates (Re u, Re v, Im u, Im v).
Fill the conjugates on the stored zero and Nyquist planes from the
same draw. The raw rFFT multiplies an orthonormal complex coordinate
by N²/L. The proper complex Gaussian with covariance S has real
covariance ½[[Re S,−Im S],[Im S,Re S]], while a self-conjugate
coefficient is a real Gaussian with covariance S.

Build each Hermitian B independently in NumPy from d=μ−4q²−p⁴ and
upper entry c=−4iqp², setting c=0 at first-axis Nyquist. For R3 draw
stationary initial coordinates with covariance S=−q_R(2B)⁻¹
using NumPy SeedSequence([970102,N]), then advance once with the public
Fourier step. For R4 start from zero and advance once. Its covariance
S is a 48-node Gauss–Legendre quadrature of
e^(sB)(q_R I)e^(sBᴴ) for s∈[0,h], using SciPy expm. JAX uses key
970103 for stationarity and 970104 from zero, folded by N and path
index. Use 65,536 independent paths per grid and initial condition in
chunks of 256. Accumulate products and product squares on the host.

The 184 comparisons share one family with
|z| ≤ min(5, Φ⁻¹(1−0.01/(2·184))). Use analytic Gaussian-product SE
sqrt((S_ii S_jj+S_ij²)/M) with S here the real-coordinate covariance,
and report it and the observed SE for each product. Observed
SE/|estimate| must be ≤4% for nonzero targets. Zero targets use an
absolute SE. Diagonal RSE is √(2/M)=0.552%. The weakest nonzero
cross-correlation comes from the one-step (±1,1) modes. Its magnitude
is greater than 0.36 from the covariance eigenvalues
q_R(1−e^(2hλ))/(-2λ) at λ=−2 and −10. Hence the largest nonzero
product CV is less than 3, with planned RSE below 1.18%. The chosen
count exceeds ceil(((5+3.09)·3/0.1)²) for 99.9% power against a
10%-of-target change. For zero covariances a contrast of 0.1 times
the geometric mean of the marginal variances has CV 10.

## R5 — independent complex-field drift

Use N=9 and 10, L=2π, h=1/16, μ=−0.3, g=3, σ=0, half-rule cubic
and orders 1–4. Key 970105 is folded by N and order. The initial
amplitude is 0.2+0.1i+0.12 exp(i(X+Y))+0.07i exp(i(−X+Y))
+0.04 exp(i(floor(N/2)X+Y))+0.03i exp(3iY). The half rule retains
|q|,|p|≤1 in the cubic input and output on these grids. Propagate
all modes in a full complex NumPy FFT with the scalar eigenvalue
μ−4(q+p²/2)². At first-axis Nyquist replace the odd cross-term with
zero. Evaluate ETDRK tableaux with scalar φ via the confluent
hypergeometric function. Compare to the public physical step with
a normwise 1e-12 bound.

## R6 — replay and coarsening

Use even-grid R3 parameters at h=1/8 for the coarse step and h/4 for
the fine steps. Initialise the two channels from the R5 amplitude
on N=8. Draw four fine kicks by splitting key 970106. Compare the
supplied coarse kick against the sum of SciPy matrix exponential
weights exp((3−j)(h/4)B) applied to each raw kick. Compare the coarse
supplied path with four fine supplied steps. Bound both at 1e-12
normwise. Repeat the same compiled supplied coarse step exactly.

## R7 — interface and compatibility

Use N=8, L=2π, h=1/16, default model and key 970107 for one jitted
float32 step at uniform (0.2,0.1). Check finite output of the same
shape and dtype as the input. Reject dimensions 1 and 3. Check that
a driven Matérn exponent of 1/4 raises the NoiseRegularityWarning,
while exponent 1/2 is inside the linear screen. The relevant
anisotropic weakly damped modes follow q≈−p²/2. Their Matérn weights
decay as |p|^(−4α), requiring α>1/4 for the stationary linear sum.
This screen gives no nonlinear continuum theorem. Check the new
signature, unchanged old defaults, all 102 locked fingerprints
and the 997-row evidence prefix.
