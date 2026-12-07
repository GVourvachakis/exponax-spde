---
tags:
  - Numerical methods
  - Transport
  - Fluid dynamics
  - Reaction–diffusion
  - Phase fields
  - Pattern formation
  - Interfaces
---

# Choosing an equation

Start with the quantity you want to measure and the physics you need to
retain. A demonstration of an observable is not evidence that the same
parameters model a different experiment.

| Discipline and observable | Equation and forcing | Assumptions and demonstration |
| --- | --- | --- |
| Fluids, energy and enstrophy | [Navier–Stokes vorticity](steppers/nonlinear.md#navierstokes-vorticity) with additive band forcing | Periodic two-dimensional incompressible flow. The [turbulence demonstration](examples/two_dimensional_turbulence.ipynb) compares injection and dissipation. It does not model buoyant heat transfer. |
| Phase fields, domain growth or mass | [Allen–Cahn](steppers/reaction.md#allencahn) with additive forcing for nonconserved order, or [Cahn–Hilliard–Cook](steppers/reaction.md#cahnhilliard) with conservative forcing for conserved order | Check [Allen–Cahn spectra](validation/validate_stochastic_allen_cahn.ipynb) or [Cahn–Hilliard–Cook nucleation](examples/cahn_hilliard_cook_nucleation.ipynb). The continuum limit depends on [noise regularity](regularity.md). |
| Pattern formation, a preferred wavenumber | [Swift–Hohenberg](steppers/reaction.md#swifthohenberg) with additive forcing | Use the [onset demonstration](examples/swift_hohenberg_onset.ipynb) for linear modal power, not a nonlinear transition threshold or heat flux. See the [convection model row](reductions.md#convection-model). |
| Interfaces, width around the spatial mean | [Kuramoto–Sivashinsky height form](steppers/nonlinear.md#ks-height) with additive forcing | The [roughening demonstration](examples/ks_roughening.ipynb) separates finite-resolution diagnostics from the [large-scale scaling conjecture](reductions.md#roughening-crossover). |
| Reaction–diffusion, channel covariances or onset modes | [Gray–Scott and Brusselator](steppers/reaction.md#multi-field-reactiondiffusion) with additive forcing | **New in 0.6.0 (unreleased)**. Start with the worked correlated-forcing example on the reaction page and the Brusselator's discrete linear-noise check. These are not intrinsic reaction-count models. |

Additive forcing does not preserve nonnegativity. The ordinary chemical
Langevin approximation is not generally positivity preserving either.
The concentration presets do not clip. Do not interpret a negative
concentration as a reaction count.
[Leite & Williams (2019)](https://doi.org/10.1214/18-AAP1421)

## Planned models

- **Stochastic complex Ginzburg–Landau** and the **Oregonator** are planned
  for [v0.6.1](https://github.com/GVourvachakis/exponax-spde/milestone/10),
  tracked in [#189](https://github.com/GVourvachakis/exponax-spde/issues/189)
  and [#190](https://github.com/GVourvachakis/exponax-spde/issues/190).
  See the [Hopf reduction row](reductions.md#oregonator-hopf).
- **Free-slip Rayleigh–Bénard** is planned for
  [v0.7.0](https://github.com/GVourvachakis/exponax-spde/milestone/8)
  in [#191](https://github.com/GVourvachakis/exponax-spde/issues/191).
  Its heat flux cannot be inferred from a scalar Swift–Hohenberg pattern.
  The Küppers–Lortz instability requires rotation and is outside the
  planned nonrotating solver.
  [Küppers & Lortz (1969)](https://doi.org/10.1017/S0022112069001327)

Browse the reference pages and gallery by discipline.

<!-- material/tags -->
