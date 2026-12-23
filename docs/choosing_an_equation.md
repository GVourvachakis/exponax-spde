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
| Convection, heat flux and rolls | [Free-slip Rayleigh–Bénard](steppers/nonlinear.md#rayleigh-benard) with body forcing | 2-D, nonrotating, fixed-temperature plates. |
| Rotating flow, zonal jets | [β-plane flow](steppers/nonlinear.md#beta-plane-quasi-geostrophic) with additive forcing | Jets are diagnostic. |
| Long water waves | [Korteweg–de Vries](steppers/nonlinear.md#kortewegde-vries), [Benjamin–Bona–Mahony](steppers/nonlinear.md#benjamin-bona-mahony) or, with rotation, [Ostrovsky](steppers/nonlinear.md#ostrovsky) | Small one-way waves. [Wave-theory tutorial](examples/water_wave_theories.ipynb). |
| Interfaces, width around the spatial mean | [Kuramoto–Sivashinsky height form](steppers/nonlinear.md#ks-height) with additive forcing | The [roughening demonstration](examples/ks_roughening.ipynb) separates finite-resolution diagnostics from the [large-scale scaling conjecture](reductions.md#roughening-crossover). |
| Reaction–diffusion, channel covariances or onset modes | [Gray–Scott and Brusselator](steppers/reaction.md#multi-field-reactiondiffusion) with additive forcing | Start with the worked correlated-forcing example on the reaction page and the Brusselator's discrete linear-noise check. These are not intrinsic reaction-count models. |

Additive forcing does not preserve nonnegativity. The ordinary chemical
Langevin approximation is not generally positivity preserving either.
The concentration presets do not clip. Do not interpret a negative
concentration as a reaction count.
[Leite & Williams (2019)](https://doi.org/10.1214/18-AAP1421)

For oscillations near Hopf onset, the experimental
[complex Ginzburg–Landau](steppers/reaction.md#complex-ginzburglandau-amplitude)
and [Oregonator](steppers/reaction.md#oregonator) presets ship in
[v0.6.1](https://github.com/GVourvachakis/exponax-spde/milestone/10).
Their [Hopf reduction](reductions.md#oregonator-hopf) is diagnostic.

[Planned models](spde_map.md#model-and-link-list){#planned-models}.

Browse by discipline.

<!-- material/tags -->
