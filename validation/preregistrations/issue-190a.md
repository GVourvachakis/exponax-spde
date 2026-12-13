# #190a Oregonator pre-registration

Frozen on 2026-12-13 at main `1ff53bd734057d38ad9e6c6977e265d20e282616`,
before sampling. Run primary gates on the locked float64 CPU environment.
A failed gate is reported as a specification error. Changes require a dated
addendum and fresh keys if sampled. A normwise bound divides the maximum
absolute error by the maximum absolute reference value and requires exact
zero for an all-zero reference. Use 1e-13 for the small Jacobian comparison
and 1e-12 for Fourier and matrix-exponential comparisons.

> D41: In v0.6.1 the 2×2 block-linear capability stays internal: StochasticComplexGinzburgLandau uses it, and the kernel also supports complex per-mode blocks for a later 2-D Newell–Whitehead–Segel option. Any public block argument or 2-D roll option needs a separate decision after its gates pass.

> D47: #190 ships in v0.6.1 as two sequential PRs: (a) StochasticOregonator with its gates, and the pulse-speed and Oregonator → complex Ginzburg–Landau diagnostics; (b) the coupled 1-D Swift–Hohenberg → Ginzburg–Landau ladder with joint noise realisations and a registered check of the Blömker–Hairer–Pavliotis hypotheses.

> D48: StochasticOregonator implements the two-variable Tyson–Fife Oregonator with an optional constant photosensitive φ ≥ 0 and additive coloured forcing on both fields; the regularity screen warns for rough noise in d ≥ 2. It may use the internal block kernel linearised about the homogeneous fixed point. States reaching u ≤ −q become NaN rather than being clipped. Stochastic log-normal light is deferred to v0.7.0.

## Model and implementation

Physical channels are (u,v). Use ε=0.05, f=2.5, q=0.002, D_u=D_v=1
and φ=0 as the default kinetic and diffusion parameters. This is the
excitable fixture used in the time-dependent wave study of Kiss et al.
(2003), in the Tyson–Fife scaling as used for wave dynamics by Keener and
Tyson (1986). φ is the constant photosensitive term associated with Krug,
Pohlmann and Kuhnert (1990). Construct outside JAX transforms. Require
positive finite ε,f,q, nonnegative finite φ and diffusivities. For φ>0
select the largest positive real root if equilibria coexist. Represent
deviations from the homogeneous equilibrium internally and expose physical
states. Use J−diag(D_u,D_v)|k|² in the private block kernel and integrate the
remainder R(w)−J(w−w*) in the deterministic ETDRK stages. Use order 2 and
half-rule dealiasing by default. Check the physical input, reaction stages
and step output for the pole, including crossings from a supplied kick.
Invalid states produce NaN.

The default independent additive amplitudes are (1e-4,1e-4) with common
Matérn exponent 2 and DC disabled. A shared explicit spectrum may replace
Matérn; its modal power multiplies diag(σ_u²,σ_v²). The exact integrated
linear convolution, replay and coarsening use the internal block kernel.
The linear positive-regularity screen in d≥2 requires spectral decay
exponent >d−2 for a diffusing channel and >d for a nondiffusing channel.

## O1–O3 and O5–O7

- O1 uses ε=.1, f=3, q=.002 and φ=0,.002, with D=(1,.25). Compare the
  public equilibrium with the positive quadratic root at φ=0 and the
  zero of R_u(s,s) bracketed in (q,1) by SciPy at φ=.002. Differentiate
  the undiscretised public equations written in JAX and compare with the
  analytic J. The equilibrium remains constant under a noiseless step.
- O2 uses ε=.1, q=.002 and φ=0. Independently solve the trace-zero
  conditions on f intervals (.50,.65) and (2,2.4). Require |tr J|≤1e-12,
  det J>0 and transversality, checked on either side at f_H±1e-4. Compare
  √det J with the critical eigenfrequency. The lower Hopf is subcritical
  and the upper Hopf supercritical. Check the sign via both the projected
  B,C derivative formula and the independent planar formula in real
  rotation coordinates. Use unscaled unit-norm right eigenvectors and
  normalised adjoints. The prompted values are cross-checks, not bands.
- O3 uses both O1 equilibria, order 2, h=1/16, L=2π, N=16 and σ=0.
  Differentiate the public step on cosine directions in each channel
  with k=0,1,3,5 (including a mode outside the cubic mask). Check the
  entire tangent map against SciPy exp(h J_k) and its eigenvalues
  against exp(h eig(J_k)). Use key 101019001 for O1 and O3.
- O5 uses f=3, ε=.1, q=.002, φ=.002, D=(1,.25), N=12, L=2π,
  h=1/16, σ=(.001,.002), Matérn exponent 2 and DC on. Start at the
  equilibrium plus 0.0002(cos x,sin 2x). Generate four fine kicks at
  h/4 from key 101019002 and require exact repetition of a supplied
  step and a coarsening call. Compare keyed and supplied steps with
  the normwise bound. Independently form the coarsened kick with SciPy
  exp((3−j)(h/4)J_k) weights. Check the physical nonlinear step with this
  supplied coarsened kick against a NumPy FFT oracle using the half
  mask, direct rational remainder and SciPy augmented matrix functions
  for the two Cox–Matthews stages. Require 1e-12 relative.
- O6 uses the O1 dark equilibrium and n=8, h=1/16. Check a state at
  and below the pole, a safe state, and a crossing made by a supplied
  constant activator increment of −2(s+q) in physical units. Use
  key 101019003. Require all output coordinates NaN for invalid states.
- O7 uses defaults in d=1,2,3 at N=8, L=2π, h=1/16 and the equilibrium
  plus 0.0002 in both channels. Check dtype and a finite JIT step in
  float32 and float64 with key 101019004 folded by dimension. Check the
  rough-noise warning and its scope link. Preserve the 102 locked
  fingerprints, the W5 baseline and all 1,060 merged evidence rows.

## O4 covariance and small-noise check

Use the dark ε=.1, f=3, q=.002 equilibrium, D=(1,.25), N=8 on the
line of period 2π, ETDRK2, h=1/8 to T=4, and zero DC. Force only k=1
and its conjugate with unit spectrum. Two amplitudes (s,s) use
s=2e-5 and 4e-5. A cosine coefficient in the real orthonormal basis
is √(2L)/N times the real raw rFFT entry, and the other quadrature
has the same weight. Start all paths at the exact stationary Gaussian
law of J_1 about the equilibrium. Obtain its 2×2 covariance C from
SciPy's continuous Lyapunov solve with unit channel noise and form the
stationary linear controls with SciPy exp(h J_1) and the very same kicks.
Evolve Oregonator trajectories for 32 steps. The linear control is
stationary from the outset; the nonlinear runs are warmed from that
initial law. Their finite-amplitude bias is reported relative to the
linear reference.

Use 32,768 independent paths in chunks of 256. Seed initial coordinates
with JAX key 101019010, and kicks with 101019011, folded by path. For
both amplitudes gate all three second moments (u²,uv,v²) for the cosine
coordinate against C after dividing by s². Do this for the stationary
linear control and the nonlinear run. The latter uses the mean of the
antithetic pair's products. The k=1 mean is zero by spatial translation.
For products of centred Gaussian coordinates use analytic variance
C_ii C_jj+C_ij². Require |z|≤min(5,Φ⁻¹(1−.01/(2·12))) and observed
RSE≤4%. The worst analytic CV is <1.82. The count exceeds the size
ceil(((5+3.09)·1.82/.10)²) for a 10% contrast.

With antithetic paths the first bias in E[u₁²]/s² is of order s² by
expanding the smooth vector field about equilibrium and cancelling
odd powers. Subtract the coupled linear sample product before
averaging. Reuse the same standard normals and kicks across both
amplitudes. The ratio of the two activator biases should be 4 at
leading order. Register an equivalence interval [3.6,4.4] and require
a two-sided 99% paired delta-method interval to lie within it, with
observed RSE≤4% for each nonzero bias. Independently pilot 1,024 paths
with keys 101019012 and 101019013. Use 2,000 whole-path resamples with
NumPy seed 101019014 to bound each CV by its 95th percentile. Verify
that 32,768 covers the 2.5% RSE design and five-SE detection of a
50% contrast to the independently piloted bias, and record the
calculation. A failed sizing or precision check is reported without
changing the registered production size or keys.

## Diagnostics, without acceptance bands

- Pulse speed uses the dark default excitable fixture on the 1-D box
  of length 48. A periodic Gaussian bump of height .9 and width .8 at
  x=12 perturbs u, with v at equilibrium. Run noiselessly to T=8 with
  key 101019020. At N=512 use h=1/100,1/200,1/400. At h=1/400 use
  N=128,256,512. Measure first upward crossings of u=.2 at x=18 and
  x=24 with linear interpolation in time, then speed as 6 divided by
  the arrival delay. Report the speed and adjacent differences on
  each ladder, including a missing crossing if present.
- At the high-f O2 Hopf, report e and e† with e†ᴴe=1, and e†ᴴD e for
  D=diag(1,.25). With B,C the second and third derivatives, the cubic
  is one half of e†ᴴ[C(e,e,ē)−2B(e,J⁻¹B(e,ē))+
  B(ē,(2iωI−J)⁻¹B(e,e))]. Report Γ=e†ᴴQe† for unit independent
  channel power. A circular amplitude is a leading phase average.
  At growth distance μ, the local scaling uses amplitude √μ, length
  μ⁻¹/² and time μ⁻¹. A white space–time source then scales with
  σ=μ^(1−d/4)σ̃. This formal scaling does not change the preset's
  coloured forcing or assert a white-noise continuum limit.
- For ε=.1 on the high-f branch, report an operational canard bracket
  from homogeneous DOP853 cycles at f_H−δf with δf=.0005,.001,.002,
  .004,.008,.016,.032,.064,.128. Use the fixed point plus (.001,0),
  600 time units, sample the last 30 at spacing .025, and use relative
  tolerance 2e-9 and absolute 1e-11. Report the bracket from the last
  peak-to-peak u amplitude below .01 and the first above .2, or report
  it unresolved. This finite-ε bracket is a descriptive indicator of
  rapid growth, not a maximal-canard calculation. Report the formal
  Hopf scaling only on the small-cycle side of that bracket.

## Sources

[Tyson and Fife (1980)](https://doi.org/10.1063/1.440418),
[Keener and Tyson (1986)](https://doi.org/10.1016/0167-2789(86)90007-2),
[Krug, Pohlmann and Kuhnert (1990)](https://doi.org/10.1021/j100375a021),
[Kiss et al. (2003)](https://doi.org/10.1039/B308315B),
[Kuramoto (1984)](https://doi.org/10.1007/978-3-642-69689-3),
[Ipsen, Kramer and Sørensen (2000)](https://doi.org/10.1016/S0370-1573(00)00062-4),
[Krupa and Szmolyan (2001)](https://doi.org/10.1006/jdeq.2000.3929).

## Addendum, 2026-12-13 — independently powered O4 trial

The registered 1,024-path pilot gave 95% CV upper bounds 8.498964184915062
and 8.498156594688362 for the two antithetic activator contrasts.
The 2.5% precision sizes were 115,572 and 115,550 and the separately
estimated power sizes were 18,910 and 18,907. The original 32,768-path
plan failed its precision sizing condition. No production path from
that plan was drawn and its original keys remain unused.

For a separately registered O4 trial, use the completed independent
pilot to set the production count to 131,072 (chunks of 256). Use the
fresh production keys 101019015 for the initial coordinates and
101019016 for the kicks. Reproducing the original pilot records its
measurement and checks the sizing calculation. The covariance law,
fixture, powers and Bonferroni family, antithetic estimator, RSE ceiling
and 99% ratio interval band remain the same. No acceptance criterion
was fitted to a production sample.

## Addendum, 2026-12-13 — extend the diagnostic ranges

The original pulse ladder gave no sensor crossings. The N=512, h=1/400
run first returned NaN after 157 finite steps, before either sensor had
left the neighbourhood of equilibrium. Keep and report those outcomes.
Repeat the same deterministic initial-value diagnostic and arrival
criterion at higher resolution to distinguish a resolved wave from the
numerical pole excursions. Use T=10. At N=4096 test h=1/400,1/800,1/1600,
and at h=1/1600 test N=1024,2048,4096. Keep the whole original fixture,
including the pole policy, the half mask and key 101019020 (zero forcing).
Report missing crossings if they persist. No stochastic sampling or
acceptance band is introduced.

The original homogeneous canard scan reached peak-to-peak u=0.0318831405
at its final offset. The upper threshold of .2 was not reached. Retain the
original scan and append offsets .192,.256,.384 under the same solver,
thresholds and initial perturbation. Use the same operational bracket rule
and report the formal Hopf scaling solely for the small-cycle side.
