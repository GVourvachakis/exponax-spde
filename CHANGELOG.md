# Changelog

All notable changes to this project are documented in this file. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- Extended the experimental additive wrapper to exponax's periodic scalar
  polynomial stepper. [#78](https://github.com/GVourvachakis/exponax-spde/issues/78)
- Added an experimental additive-noise wrapper for exponax's periodic scalar
  generic linear stepper. [#78](https://github.com/GVourvachakis/exponax-spde/issues/78)
- Added an experimental adaptive rollout for periodic Allen–Cahn.
  [#33](https://github.com/GVourvachakis/exponax-spde/issues/33)
- Added opt-in physical-L² norm taming for periodic additive Allen–Cahn ETDRK1,
  without changing the pointwise default. [#77](https://github.com/GVourvachakis/exponax-spde/issues/77)
- Verified cancellation-safe direct-draw dyadic adaptive stepping and
  its exact linear laws. [#164](https://github.com/GVourvachakis/exponax-spde/pull/164)
- Verified pilot-based selection of the coarsest nonlinear multilevel
  Monte Carlo level. [#165](https://github.com/GVourvachakis/exponax-spde/pull/165)

- Verified nonlinear Allen–Cahn multilevel variance rates on a finer
  ladder and checked repeated accuracy against an independent reference.
  [#137](https://github.com/GVourvachakis/exponax-spde/issues/137)

- Recorded the first nonlinear Allen–Cahn multilevel variance diagnostic
  and its predeclared stop before the work comparison.
  [#137](https://github.com/GVourvachakis/exponax-spde/issues/137)

- Added branch-free dyadic adaptive replay validation with coefficient
  and interval-noise gathers and a shared controller cubic.
  [#33](https://github.com/GVourvachakis/exponax-spde/issues/33)

- Added validation of state-based dyadic adaptive stepping for additive
  and multiplicative Allen–Cahn without a new public API.
  [#33](https://github.com/GVourvachakis/exponax-spde/issues/33)
- Added fixed-grid multilevel Monte Carlo verification for geometric and linear
  reaction–diffusion problems, with public increment replay and coarsening.
  [#137](https://github.com/GVourvachakis/exponax-spde/issues/137)

- Added the experimental `exponax_spde.experimental.mlmc` estimator with
  dyadic coupling, pilot-based level selection and reproducible default costs.
  [#137](https://github.com/GVourvachakis/exponax-spde/issues/137)

- Added finite-dimensional Allen–Cahn Gibbs verification with separate
  modal-power and translation-symmetry families.
  [#120](https://github.com/GVourvachakis/exponax-spde/issues/120)

- Added paired enstrophy bands and a CPU stationary comparator for the
  256² Chen–StocBench results.
  [#131](https://github.com/GVourvachakis/exponax-spde/issues/131)

- Added the 256² Chen–StocBench strong-error and stability results, and
  equal-accuracy stationary comparisons against Euler–Maruyama.
  [#131](https://github.com/GVourvachakis/exponax-spde/issues/131)

- Added finite-time Cahn–Hilliard–Cook and Gaussian absolute-equilibrium
  checks against their modal laws.

- Added the optional increment trace for multiplicative Wagner–Platen,
  with FFT-scale work and no extra random draw.

- Added experimental `scheme="erkm15"` for derivative-free stepping with
  smooth multiplicative noise on untamed periodic Allen–Cahn. Its order
  1.5 applies to pointwise reaction or mean-only noise. A scope warning
  flags the concrete masked-cubic, spatial-noise case at construction.
  [#136](https://github.com/GVourvachakis/exponax-spde/issues/136)

- Added experimental `scheme="ewp"` for untamed periodic Allen–Cahn with
  smooth multiplicative noise and joint Wiener increments.
  [#136](https://github.com/GVourvachakis/exponax-spde/issues/136)

- Extended additive stochastic Taylor correction to periodic vorticity,
  Cahn–Hilliard, Swift–Hohenberg, vector Burgers and height-form
  Kuramoto–Sivashinsky. [#14](https://github.com/GVourvachakis/exponax-spde/issues/14)

- Added experimental `scheme="etdrk_taylor"` at drift orders 2–4 for periodic
  additive reaction–diffusion, untamed Allen–Cahn, scalar Burgers and conservative
  Kuramoto–Sivashinsky. [#14](https://github.com/GVourvachakis/exponax-spde/issues/14)

- Added directional Fourier forcing via `noise.Modes(..., reflect=False)` on
  unreflected periodic grids, with independent sine and cosine forcing for
  the Chen–StocBench vorticity configuration.
- Added experimental `StochasticReactionDiffusion` with additive ETDRK,
  exponential Wagner–Platen and exact-convolution Wagner–Platen schemes.
  [#14](https://github.com/GVourvachakis/exponax-spde/issues/14)
- Added Python 3.14 support. [#104](https://github.com/GVourvachakis/exponax-spde/issues/104)

### Changed

- Compute the Allen–Cahn norm-taming factor from the projected spectrum.
- Documented when plain ETDRK had smaller coarse-step invariant-law bias
  than corrected ETDRK, and the contrasting few-mode Burgers–Hopf result.
  [#14](https://github.com/GVourvachakis/exponax-spde/issues/14)

- Renamed the experimental `StochasticReactionDiffusion` arguments to
  `reaction` and `first_order_coefficient`. The latter follows exponax’s
  sign convention and defaults to −1, preserving the default drift.
- Raised the minimum pytest version for the test extra to 9.0.3, which fixes
  [GHSA-6w46-j5rx-g56g](https://github.com/advisories/GHSA-6w46-j5rx-g56g).
- Updated the test extra to physverify 0.10 and added independent-level strong-order
  cross-checks alongside the paired bootstrap. [#47](https://github.com/GVourvachakis/exponax-spde/issues/47)

### Removed

- Raised the minimum Python version to 3.12. Python 3.10 reached end of life
  on 2026-10-01, and patched Pillow, filelock, tornado and soupsieve releases
  require Python 3.11 or newer. JAX 0.11.0 and later require Python 3.12 or
  newer, so this release also drops Python 3.11.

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
  Swift–Hohenberg onset, two-dimensional turbulence and KS roughening.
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

[Unreleased]: https://github.com/GVourvachakis/exponax-spde/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/GVourvachakis/exponax-spde/releases/tag/v0.4.0
[0.3.0]: https://github.com/GVourvachakis/exponax-spde/releases/tag/v0.3.0
[0.2.0]: https://github.com/GVourvachakis/exponax-spde/releases/tag/v0.2.0
