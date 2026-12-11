# Stepper capabilities

[Download the full probe matrix (CSV)](capabilities.csv).

## Supported everywhere

- Periodic stepping with explicit JAX keys.
- Noise support: Additive, Matérn, Band, Conservative, Modes.
- Noise sampling, replay, coarsening, rollouts and ensembles.

## Exceptions and extensions

<div class="stepper-table"></div>

| Stepper | Drift | Domains beyond periodic | Extra noise options |
| --- | --- | --- | --- |
| StochasticAllenCahn | ETDRK 1–4, taming, Lie and Strang, experimental ETDRK Taylor 2–4 | Reflected (even/odd), Bounded Neumann, Bounded Dirichlet | Switchable mean, multiplicative Euler–Maruyama and Milstein |
| StochasticDiffusion | Exact linear | Reflected (even/odd), Bounded Neumann, Bounded Dirichlet | Switchable mean |
| StochasticAdvectionDiffusion | Exact linear, complex symbol | — | Switchable mean |
| StochasticBurgers | ETDRK 1–4, experimental ETDRK Taylor 2–4 | Reflected (odd) | Switchable mean |
| StochasticVectorBurgers | ETDRK 1–4, experimental ETDRK Taylor 2–4 | — | DC unforced, potential forcing |
| StochasticKuramotoSivashinsky | ETDRK 1–4, experimental ETDRK Taylor 2–4 | Reflected (even) | Switchable mean |
| StochasticKuramotoSivashinskyConservative | ETDRK 1–4, experimental ETDRK Taylor 2–4 | Reflected (odd) | Switchable mean |
| StochasticReactionDiffusion | ETDRK 1–4, experimental EWP and EWP OU, additive Lie (1-D and 2-D), experimental ETDRK Taylor 2–4 | — | Switchable mean, multiplicative Euler–Maruyama (order 1) |
| StochasticReactionDiffusionSystem | ETDRK 1–4 (experimental) | — | Switchable mean, independent or correlated channels |
| StochasticGrayScott | ETDRK 1–4 (experimental) | — | Switchable mean, independent or correlated channels |
| StochasticFisherKPP | ETDRK 1–4 (experimental) | — | Switchable mean |
| StochasticBrusselator | ETDRK 1–4 (experimental) | — | Switchable mean, independent or correlated channels |
| StochasticCahnHilliard | ETDRK 1–4, experimental ETDRK Taylor 2–4 | Reflected (even/odd), Bounded Neumann, Bounded Dirichlet | DC unforced |
| StochasticSwiftHohenberg | ETDRK 1–4, experimental ETDRK Taylor 2–4 | Reflected (even/odd), Bounded Neumann, Bounded Dirichlet | Switchable mean |
| StochasticNavierStokesVorticity | ETDRK 1–4, experimental ETDRK Taylor 2–4 | — | DC unforced |
| StochasticKolmogorovFlowVorticity | ETDRK 1–4, experimental ETDRK Taylor 2–4 | — | DC unforced |

**New in 0.6.0 (unreleased):** reaction system, Gray–Scott, Fisher–KPP, Brusselator, scalar Lie and multiplicative Euler–Maruyama.

Reflection and bounded grids use additive noise. Bounded grids are cell-centred.
Odd Swift–Hohenberg requires an odd polynomial. Allen–Cahn Lie and Strang
require additive noise, order 1 and taming off. The complex-symbol probe uses
nonzero advection velocity.
