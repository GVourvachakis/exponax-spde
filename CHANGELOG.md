# Changelog

This file follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

<a id="unreleased"></a>

## [0.8.0rc1] - 2026-12-27

### Added

- Experimental preconditioned sampling of invariant measures for 1-D gradient
  SPDEs with globally Lipschitz drift. [#57](https://github.com/GVourvachakis/exponax-spde/issues/57)
- Experimental Oregonator Strang splitting with a pointwise production–loss
  solver, exact OU diffusion and one supplied increment. [#192](https://github.com/GVourvachakis/exponax-spde/issues/192)
- A warning at construction with concrete parameters when the dealiasing cutoff
  excludes a linearly growing mode. It names the smallest grid that keeps these modes.
  [#274](https://github.com/GVourvachakis/exponax-spde/issues/274)

### Changed

- `mlmc` and `MLMCResult` move to the core API after passing their registered gates.
  `mlmc` fits the weak rate of the last three corrections instead of assuming order
  one, and needs a finest level of at least three. The default number of pilot paths
  falls from 8,192 to 2,048. The same key can therefore give other levels, counts and
  estimates than in 0.7.0. The result gains an interval that includes the bias
  estimate, the fitted rates, a kurtosis, a consistency value and the work of the
  pilots.
  [#169](https://github.com/GVourvachakis/exponax-spde/issues/169)
- `mlmc` refuses a finest level whose mean corrections do not decrease. It names a
  coupling that changes the law of the stepper as the cause, and only warns about
  such a coupling if the corrections decrease. Each variance keeps a lower limit
  from the coarser levels, and paths are added if the pilots underestimated the
  variances. Events that no pilot path shows lead to an error or a warning. A
  [guide](https://github.com/GVourvachakis/exponax-spde/blob/main/docs/multilevel.md)
  explains the inputs, the result, the checks and the tested problems.
  [#298](https://github.com/GVourvachakis/exponax-spde/issues/298)

### Deprecated

- `experimental.mlmc` and `experimental.MLMCResult` warn and will be removed in
  0.9.0. Use the core names.
  [#169](https://github.com/GVourvachakis/exponax-spde/issues/169)

## [0.7.0] - 2026-12-24

### Added

- Water-wave helpers: Ursell number, limiting heights, individual waves and exact
  Korteweg–de Vries and Benjamin–Bona–Mahony waves, with a tutorial on choosing
  a wave theory. [#253](https://github.com/GVourvachakis/exponax-spde/issues/253)
- Periodic mean-free stochastic Ostrovsky with additive forcing and complex
  ETDRK orders 1–4. [#251](https://github.com/GVourvachakis/exponax-spde/issues/251)
- Free-slip Rayleigh–Bénard convection with fixed-temperature plates and
  additive body forcing on vorticity.
  [#191](https://github.com/GVourvachakis/exponax-spde/issues/191)
- Periodic stochastic Benjamin–Bona–Mahony with additive post-inversion
  forcing, exact linear covariance and complex ETDRK orders 1–4.
  [#252](https://github.com/GVourvachakis/exponax-spde/issues/252)
- Periodic β-plane quasi-geostrophic flow with Rossby-wave OU forcing and
  corrected ETDRK4 drift.
  [#133](https://github.com/GVourvachakis/exponax-spde/issues/133)
- Promote the stock linear additive wrapper and finite-lattice counterterm
  to the core API, with their result types.
  [#246](https://github.com/GVourvachakis/exponax-spde/issues/246)
- Exact finite-grid stochastic wave and Klein–Gordon stepping with jointly
  sampled velocity and displacement kicks.
  [#134](https://github.com/GVourvachakis/exponax-spde/issues/134)
- Experimental one-dimensional Oregonator with correlated log-normal light,
  supplied-light replay and an exact finite-grid light law.
  [#221](https://github.com/GVourvachakis/exponax-spde/issues/221)
- Periodic stochastic Korteweg–de Vries with exact linear additive kicks,
  phase-weighted coarsening and a Brownian mean option.
  [#132](https://github.com/GVourvachakis/exponax-spde/issues/132)

### Deprecated

- `experimental.wrap_additive` for linear steppers, `experimental.lattice_counterterm`
  and `experimental.StochasticGenericStepper` warn and will be removed in 0.9.0.
  Use the core names. [#246](https://github.com/GVourvachakis/exponax-spde/issues/246)

### Fixed

- Correct scalar ETDRK weights at complex Fourier modes, preserving the stock weights
  at real modes. Warn when the generic additive wrapper retains a complex-symbol
  polynomial drift with stock weights.
- Keep the conjugate symmetry of Fourier states in coupled Richardson
  extrapolation, `experimental.mlmc` and `experimental.adaptive_rollout`. Without it,
  long runs of linearly unstable equations in two or more dimensions returned
  wrong values. One-dimensional and bounded results are unchanged.

## [0.6.1] - 2026-12-14

### Added

- Experimental real Ginzburg–Landau amplitudes with exact diagonal additive
  kicks and a one-dimensional Swift–Hohenberg envelope diagnostic.
  [#215](https://github.com/GVourvachakis/exponax-spde/pull/215)
- Experimental complex Ginzburg–Landau amplitudes with circular forcing,
  exact block kicks and matrix-weighted coarsening.
  [#216](https://github.com/GVourvachakis/exponax-spde/pull/216)
- Experimental two-dimensional Newell–Whitehead–Segel rolls with circular
  forcing and complex Fourier blocks.
  [#217](https://github.com/GVourvachakis/exponax-spde/pull/217)
- Experimental lattice counterterms and opt-in Wick variance for Allen–Cahn
  and Ginzburg–Landau.
  [#218](https://github.com/GVourvachakis/exponax-spde/pull/218)
- Experimental Oregonator with constant photosensitivity and coloured forcing.
  [#220](https://github.com/GVourvachakis/exponax-spde/pull/220)
- Registered coupled Swift–Hohenberg and Ginzburg–Landau ladder with joint
  forcing and fixed-observation refinement controls.
  [#223](https://github.com/GVourvachakis/exponax-spde/pull/223)

### Changed

- Exempt the changelog from the page word budget and document Oregonator pulse
  resolution limits. [#222](https://github.com/GVourvachakis/exponax-spde/pull/222)

### Fixed

- Pin README repository-file links to the release commit in package metadata.

## [0.6.0] - 2026-12-12

### Added

#### Experimental steppers

- Added `StochasticReactionDiffusionSystem` for periodic multi-field drift
  with diagonal (per-channel) diffusion, a pointwise reaction, independent
  or correlated additive forcing, joint replay and coarsening.
- Added Gray–Scott and Fisher–KPP presets with stock exponax deterministic
  splits and a Brusselator preset with discrete linear-noise covariance
  verification. [#97](https://github.com/GVourvachakis/exponax-spde/issues/97)
- Added scalar additive Lie splitting with a user-supplied forward-global
  reaction flow. [#174](https://github.com/GVourvachakis/exponax-spde/issues/174)
- Added periodic scalar multiplicative Itô Euler–Maruyama and opt-in
  trace-class Milstein with ETDRK drift orders 1–4, supplied Wiener replay and
  coarsening. [#174](https://github.com/GVourvachakis/exponax-spde/issues/174)

### Verification

- Verified fixed-grid Cole–Hopf heat-chain moments and the smooth-noise
  heat refinement, with height and velocity comparisons kept diagnostic.
  [#178](https://github.com/GVourvachakis/exponax-spde/issues/178)

### Changed

- Error messages for rejected configurations now state the reason class and
  link to the scope register. The guards accept the same configurations as
  before. [#207](https://github.com/GVourvachakis/exponax-spde/pull/207)

### Documentation

- Added stable and development sites, four documentation sections and six
  explanation pages. Added a gallery of 16 runnable demonstrations and two
  planned cards, plus notebook sharding and capped pull-request probes.
  [#186](https://github.com/GVourvachakis/exponax-spde/issues/186)
- Spelled out Kuramoto–Sivashinsky and documented the finite-time blow-up
  caveat for negative Fisher–KPP excursions.
  [#186](https://github.com/GVourvachakis/exponax-spde/issues/186)
- Updated the README with the validated 0.6.0 showcase alongside the
  released examples. [#36](https://github.com/GVourvachakis/exponax-spde/issues/36)

## [0.5.0] - 2026-12-06

### Added

- Added directional Fourier forcing with `noise.Modes(..., reflect=False)` on
  unreflected periodic grids, without changing the default reflection policy.
- Added opt-in physical-L² norm taming to periodic additive Allen–Cahn ETDRK1.
  Pointwise taming remains the default and is preferred in the tested stiff
  cases. [#77](https://github.com/GVourvachakis/exponax-spde/issues/77)
- Added experimental `mlmc` (dyadic replay, pilot-based level selection and
  reproducible default costs) and `adaptive_rollout` (direct-draw dyadic ETDRK1
  for supported periodic Allen–Cahn configurations).
  [#137](https://github.com/GVourvachakis/exponax-spde/issues/137) ·
  [#33](https://github.com/GVourvachakis/exponax-spde/issues/33)
- Added experimental `wrap_additive` for stock scalar periodic linear and
  polynomial exponax steppers. The linear transition is exact. The polynomial
  path appends an exact linear convolution to the deterministic ETDRK step.
  [#78](https://github.com/GVourvachakis/exponax-spde/issues/78)
- Added experimental `StochasticReactionDiffusion` with additive ETDRK and
  two Wagner–Platen variants. Added experimental `scheme="etdrk_taylor"`
  at drift orders 2–4 for supported periodic additive steppers.
  [#14](https://github.com/GVourvachakis/exponax-spde/issues/14)
- Added experimental `scheme="ewp"` and `scheme="erkm15"` for untamed
  periodic Allen–Cahn with smooth multiplicative noise. EWP supports exact
  and increment trace options. ERKM order 1.5 applies to pointwise reaction
  or mean-only noise. `SchemeScopeWarning` flags masked spatial-noise cases.
  [#136](https://github.com/GVourvachakis/exponax-spde/issues/136)
- Added Python 3.14 support. [#104](https://github.com/GVourvachakis/exponax-spde/issues/104)

### Changed

- Generalised increment replay and coarsening to pytrees, including coupled
  Richardson extrapolation. Existing single-array streams are unchanged.
  [#126](https://github.com/GVourvachakis/exponax-spde/pull/126)
- Added verification for finite-grid Allen–Cahn Gibbs, linear
  Cahn–Hilliard–Cook and Gaussian absolute equilibria, and deterministic and
  mean-mode Cole–Hopf controls. Documented time-step bias for stationary laws
  separately from convergence on coupled paths.
  [#120](https://github.com/GVourvachakis/exponax-spde/issues/120) ·
  [#96](https://github.com/GVourvachakis/exponax-spde/issues/96)
- Recorded 64² and 256² Chen–StocBench work–precision, stability and
  stationary statistics. The benchmark distinguishes equal-accuracy
  comparisons from largest screened step sizes.
  [#131](https://github.com/GVourvachakis/exponax-spde/issues/131)
- Raised the test-extra minimum pytest to 9.0.3 and upgraded physverify to 0.10.
  Independent-level order tests complement the paired bootstrap.
  [#47](https://github.com/GVourvachakis/exponax-spde/issues/47)

### Removed

- Dropped Python 3.10 and 3.11. Python 3.10 is end-of-life and JAX 0.11.0
  and later require Python 3.12 or newer.

## [0.4.0] - 2026-11-30

### Added

- Added periodic 2-D and 3-D vector Burgers with additive potential noise.
  [#54](https://github.com/GVourvachakis/exponax-spde/issues/54)

- Added DCT-II and DST-II bounded steppers for diffusion, Allen–Cahn,
  Cahn–Hilliard and Swift–Hohenberg, with additive convolution increments,
  bounded energy quadrature and coupled Richardson extrapolation.
  [#83](https://github.com/GVourvachakis/exponax-spde/issues/83)

- Added a bounded Cahn–Hilliard nucleation example with a paper-scale default preset
  and a tested, generated capability matrix.

- Added spectral free-energy functionals and deterministic and Itô energy benchmarks.

- Added even and odd reflected additive noise, half-grid helpers and weighted Fourier modes.
  [#74](https://github.com/GVourvachakis/exponax-spde/issues/74)

- Added a stochastic Swift–Hohenberg stepper with additive spectral forcing.
  [#71](https://github.com/GVourvachakis/exponax-spde/issues/71)

- Added conservative noise spectra and the mass-conserving stochastic
  Cahn–Hilliard stepper with Cook forcing by default.
  [#56](https://github.com/GVourvachakis/exponax-spde/issues/56)

- Added periodic 2-D Navier–Stokes vorticity and Kolmogorov-flow steppers
  with unforced DC and configurable additive spectra.
  [#55](https://github.com/GVourvachakis/exponax-spde/issues/55)

- Added the `noise_spectrum` option, a physical length scale for Matérn, and
  inclusive shell bounds for Band. Default noise paths stayed bitwise
  identical to v0.3.0. [#65](https://github.com/GVourvachakis/exponax-spde/issues/65)

- Exposed the public type aliases `noise.Spectrum`, `symmetry.Parity`,
  `bounded.Boundary` and `bounded.NoiseBasis`.

- Added the [documentation site](https://gvourvachakis.github.io/exponax-spde/)
  with generated capability and validation pages.
  [#75](https://github.com/GVourvachakis/exponax-spde/issues/75)

- Added the 0.4 demo notebooks for the quickstart, Cahn–Hilliard nucleation,
  Swift–Hohenberg onset, two-dimensional turbulence and Kuramoto–Sivashinsky roughening.
  [#76](https://github.com/GVourvachakis/exponax-spde/issues/76)

### Changed

- Kept the existing FFT sampler and its noise stream. The lower-FFT concat
  candidate passed the law checks and was slower than the existing sampler.
  Median time reductions were −17.6% in float64 and −46.9% in float32,
  against a +10% gate. Kept bit-exact replay by leaving the white-noise Euler–Maruyama
  shortcut and physical-input reuse out of scope. The close-out concluded,
  “The #21 NamedSharding example covers device sharding.” The performance
  guide retained that example and documented buffer donation.
  [#22 close-out](https://github.com/GVourvachakis/exponax-spde/issues/22#issuecomment-7247415225)

- Clarified the continuum noise screen for vorticity steppers with zero
  diffusivity. The stochastic mean mode remained unforced.
  [#55](https://github.com/GVourvachakis/exponax-spde/issues/55)

### Removed

- **Breaking:** Removed the temporary 0.3 deterministic-name migration errors
  and the `exponax_spde.stepper.stochastic` import stub.
  [#63](https://github.com/GVourvachakis/exponax-spde/issues/63)

### Fixed

- Retained band-edge lattice modes and aligned dealiased drift energies with their Galerkin projection.
  [#74](https://github.com/GVourvachakis/exponax-spde/issues/74)

### Upgrading from 0.3

Imports through `exponax_spde.stepper.stochastic` moved to
`exponax_spde.stepper` or the package root. The
[0.3 migration guide](docs/migration-0.3.md) listed the replacements for the
removed deterministic names. Default stochastic paths stayed identical.

## [0.3.0] - 2026-11-28

### Added

- Added `StochasticAdvectionDiffusion` with phase-aware additive
  convolutions. On even grids, boundary modes with inconsistent
  Hermitian symbols are unforced. [#53](https://github.com/GVourvachakis/exponax-spde/issues/53)

- Added additive `StochasticKuramotoSivashinsky` and the 1-D
  `StochasticKuramotoSivashinskyConservative`. Both default to unforced DC. Diffusion and Burgers
  now also expose `mean_noise`. [#32](https://github.com/GVourvachakis/exponax-spde/issues/32)

- `StochasticAllenCahn` supports Lie and Strang splitting with the exact collocated reaction
  flow and additive heat convolution. `mean_noise=False` suppresses direct DC
  forcing. [#12](https://github.com/GVourvachakis/exponax-spde/issues/12)

- Added `StochasticDiffusion` and `StochasticBurgers` with additive
  Q-Wiener noise, available at the package root and in `exponax_spde.stepper`.
  Diffusion uses exact linear drift and Burgers supports 1-D.
  [#32](https://github.com/GVourvachakis/exponax-spde/issues/32)

- Added a CPU evidence collector for the frozen tests of the new steppers and
  split schemes. Its output accompanies the Allen–Cahn notebook results.
  [#59](https://github.com/GVourvachakis/exponax-spde/issues/59)

### Changed

- exponax-spde is a stochastic add-on built on `exponax>=0.2.1,<0.3`.
  Upstream 0.2.1 returns one channel for multidimensional discontinuities and
  accepts traced sine offsets. `TamedPolynomialNonlinearFun`,
  `NoiseRegularityWarning` and `TamingOrderWarning` remain available at the root.
  See the [migration guide](docs/migration-0.3.md).
  [#3](https://github.com/GVourvachakis/exponax-spde/issues/3),
  [exponax PR #110](https://github.com/Ceyron/exponax/pull/110),
  [exponax PR #109](https://github.com/Ceyron/exponax/pull/109)

### Removed

- **Breaking:** Removed the deterministic exponax copies and re-exports, including
  `HeatEquation`. Use `exponax.stepper.Diffusion`. The stochastic stepper
  subpackage moved to `exponax_spde.stepper`. Removed the `docs` and `vape4d`
  extras and upstream-only tests and notebooks.
  [#3](https://github.com/GVourvachakis/exponax-spde/issues/3)

### Fixed

- Completed the temporary 0.3 migration errors for the old stochastic
  namespace and deterministic nonlinear functions. The errors point to the
  replacement paths and are scheduled for removal in 0.4.0.

## [0.2.0] - 2026-11-28

### Changed

- Minimum supported versions are Python 3.10, JAX 0.6.2, Equinox 0.12.2,
  jaxtyping 0.2.33, exponax >=0.2.0,<0.3, and matplotlib 3.8.1. The test
  extra requires pytest 7.0.0 and pytest-cov 2.3.1 or later.

- **Breaking:** Additive noise uses the correctly normalised stochastic
  convolution. Multiplicative noise uses a correctly normalised Wiener increment
  and an unprojected pointwise product. A fixed `sigma` now has different
  variance. Use the [additive σ migration](docs/migration-0.3.md#additive-migration) and
  [multiplicative σ migration](docs/migration-0.3.md#multiplicative-migration)
  to preserve an intended noise scale. Reported by @rcgiri-physics.
  [#4](https://github.com/GVourvachakis/exponax-spde/issues/4),
  [PR #18](https://github.com/GVourvachakis/exponax-spde/pull/18),
  [PR #20](https://github.com/GVourvachakis/exponax-spde/pull/20).
- **Breaking:** Noise parameters must be non-negative. Milstein requires
  trace-class noise, with `noise_alpha > num_spatial_dims / 2`.
  [#8](https://github.com/GVourvachakis/exponax-spde/issues/8),
  [PR #25](https://github.com/GVourvachakis/exponax-spde/pull/25),
  [#4](https://github.com/GVourvachakis/exponax-spde/issues/4),
  [PR #20](https://github.com/GVourvachakis/exponax-spde/pull/20).
- Deterministic drift orders 1–4 run the complete ETDRK stages, with order 1 as
  the default. Construction warns when higher order is combined with taming.
  The stochastic order follows the noise treatment. Reported by @rcgiri-physics.
  [#5](https://github.com/GVourvachakis/exponax-spde/issues/5),
  [PR #15](https://github.com/GVourvachakis/exponax-spde/pull/15),
  [#31](https://github.com/GVourvachakis/exponax-spde/issues/31),
  [PR #35](https://github.com/GVourvachakis/exponax-spde/pull/35).
- Richardson weak extrapolation keeps only terminal states. Spectrum utilities
  use the public exponax spectral API.
  [#11](https://github.com/GVourvachakis/exponax-spde/issues/11),
  [PR #16](https://github.com/GVourvachakis/exponax-spde/pull/16).
- Development dependencies are locked. CI covers supported dependency floors
  and schedules slow tests.
  [PR #6](https://github.com/GVourvachakis/exponax-spde/pull/6),
  [#13](https://github.com/GVourvachakis/exponax-spde/issues/13),
  [PR #27](https://github.com/GVourvachakis/exponax-spde/pull/27),
  [PR #28](https://github.com/GVourvachakis/exponax-spde/pull/28),
  [PR #30](https://github.com/GVourvachakis/exponax-spde/pull/30).

### Added

- Ensemble rollouts accept `stride`. Higher-order drift with taming emits
  a public, selectively filterable `TamingOrderWarning`.
  [PR #38](https://github.com/GVourvachakis/exponax-spde/pull/38).
- Citation metadata in `CITATION.cff`.
- Release automation builds and smoke-tests distributions before deploying
  to TestPyPI and PyPI through Trusted Publishing.
- Experimental additive and multiplicative increment APIs support replay,
  coarsening and coupled paths.
  [#4](https://github.com/GVourvachakis/exponax-spde/issues/4),
  [PR #18](https://github.com/GVourvachakis/exponax-spde/pull/18),
  [PR #20](https://github.com/GVourvachakis/exponax-spde/pull/20).
- Richardson weak extrapolation accepts a weak order and a terminal observable,
  reports standard errors and offers opt-in paired paths.
  [#10](https://github.com/GVourvachakis/exponax-spde/issues/10),
  [PR #29](https://github.com/GVourvachakis/exponax-spde/pull/29).
- `stochastic_structure_factor` estimates the ensemble spectrum without storing
  trajectories.
  [#11](https://github.com/GVourvachakis/exponax-spde/issues/11),
  [PR #16](https://github.com/GVourvachakis/exponax-spde/pull/16).
- Ensemble utilities accept `batch_size` and stochastic rollouts accept a save
  `stride`. Added float32 CI coverage and accelerator guidance.
  [#21](https://github.com/GVourvachakis/exponax-spde/issues/21),
  [PR #24](https://github.com/GVourvachakis/exponax-spde/pull/24).
- `NoiseRegularityWarning` identifies continuum-unsafe noise for positive
  diffusivity at construction.
  [#8](https://github.com/GVourvachakis/exponax-spde/issues/8),
  [PR #25](https://github.com/GVourvachakis/exponax-spde/pull/25).
- The test extra includes physverify for host-side order checks.
  [#19](https://github.com/GVourvachakis/exponax-spde/issues/19),
  [PR #20](https://github.com/GVourvachakis/exponax-spde/pull/20).
- `StochasticAllenCahn` is available from the package root. Runnable
  documentation examples are tested in CI.
  [PR #34](https://github.com/GVourvachakis/exponax-spde/pull/34).

### Fixed

- Strongly damped additive modes stay finite under JIT when the deterministic
  propagator underflows. The multiplicative kick and scalar-centred Milstein
  correction use the same linear propagator. Reported by @rcgiri-physics.
  [#4](https://github.com/GVourvachakis/exponax-spde/issues/4),
  [PR #18](https://github.com/GVourvachakis/exponax-spde/pull/18),
  [PR #20](https://github.com/GVourvachakis/exponax-spde/pull/20).
- The hybrid Strang scaffold preserves conjugate low Fourier modes in
  1–3 dimensions and validates both SSA concentration increments.
  [#7](https://github.com/GVourvachakis/exponax-spde/issues/7),
  [PR #23](https://github.com/GVourvachakis/exponax-spde/pull/23).
- Corrected the hybrid SSA and SPDE Milstein citations.
  [#9](https://github.com/GVourvachakis/exponax-spde/issues/9),
  [PR #26](https://github.com/GVourvachakis/exponax-spde/pull/26).
- Corrected the README rollout, ensemble and gradient examples.
  [PR #34](https://github.com/GVourvachakis/exponax-spde/pull/34).
- Regenerated the notebook and four README figures with the corrected noise
  model and added a text-only validation summary. [#17](https://github.com/GVourvachakis/exponax-spde/issues/17),
  [PR #37](https://github.com/GVourvachakis/exponax-spde/pull/37).

### Deprecated

- The hybrid Strang scaffold’s `domain_extent` parameter is deprecated and has
  no effect.
  [#7](https://github.com/GVourvachakis/exponax-spde/issues/7),
  [PR #23](https://github.com/GVourvachakis/exponax-spde/pull/23).

[Unreleased]: https://github.com/GVourvachakis/exponax-spde/compare/v0.7.0...HEAD
[0.8.0rc1]: https://github.com/GVourvachakis/exponax-spde/compare/v0.7.0...v0.8.0rc1
[0.7.0]: https://github.com/GVourvachakis/exponax-spde/compare/v0.6.1...v0.7.0
[0.6.1]: https://github.com/GVourvachakis/exponax-spde/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/GVourvachakis/exponax-spde/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/GVourvachakis/exponax-spde/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/GVourvachakis/exponax-spde/releases/tag/v0.4.0
[0.3.0]: https://github.com/GVourvachakis/exponax-spde/releases/tag/v0.3.0
[0.2.0]: https://github.com/GVourvachakis/exponax-spde/releases/tag/v0.2.0
