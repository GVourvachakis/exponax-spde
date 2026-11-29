# Changelog

All notable changes to this project are documented in this file. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Fixed

- Retain band-edge lattice modes and align dealiased drift energies with their Galerkin projection.
  [#74](https://github.com/GVourvachakis/exponax-spde/issues/74)

### Added

- Add periodic 2-D and 3-D vector Burgers with additive potential noise.
  [#54](https://github.com/GVourvachakis/exponax-spde/issues/54)

- Add DCT-II and DST-II bounded steppers for diffusion, Allen–Cahn,
  Cahn–Hilliard and Swift–Hohenberg, with additive convolution increments,
  bounded energy quadrature and coupled Richardson extrapolation.
  [#83](https://github.com/GVourvachakis/exponax-spde/issues/83)

- Add a bounded Cahn–Hilliard nucleation example with a paper-scale default preset
  and a tested, generated capability matrix.

- Add spectral free-energy functionals and deterministic and Itô energy benchmarks.

- Add even and odd reflected additive noise, half-grid helpers and weighted Fourier modes.
  [#74](https://github.com/GVourvachakis/exponax-spde/issues/74)

- Add a stochastic Swift–Hohenberg stepper with additive spectral forcing.
  [#71](https://github.com/GVourvachakis/exponax-spde/issues/71)

- Add conservative noise spectra and the mass-conserving stochastic
  Cahn–Hilliard stepper with Cook forcing by default.
  [#56](https://github.com/GVourvachakis/exponax-spde/issues/56)

- Added periodic 2-D Navier–Stokes vorticity and Kolmogorov-flow steppers
  with unforced DC and configurable additive spectra.
  [#55](https://github.com/GVourvachakis/exponax-spde/issues/55)

- Select a Fourier noise spectrum with `noise_spectrum`. Matérn adds a
  physical length scale and Band selects an inclusive shell. The default
  preserves the v0.3.0 noise paths. [#65](https://github.com/GVourvachakis/exponax-spde/issues/65)

### Removed (breaking)

- Removed the temporary 0.3 deterministic-name migration errors and the
  `exponax_spde.stepper.stochastic` import stub. Use the replacement paths in
  the [0.3 migration guide](docs/migration-0.3.md).
  [#63](https://github.com/GVourvachakis/exponax-spde/issues/63)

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

[Unreleased]: https://github.com/GVourvachakis/exponax-spde/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/GVourvachakis/exponax-spde/releases/tag/v0.3.0
[0.2.0]: https://github.com/GVourvachakis/exponax-spde/releases/tag/v0.2.0
