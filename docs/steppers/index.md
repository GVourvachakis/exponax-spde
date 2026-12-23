# Steppers

Choose the equation and boundary conditions first. $W_Q$ denotes the Wiener process
with covariance $Q$. The table shows **P** periodic, **R** reflected on a periodic grid,
**B** bounded on a cell-centred Neumann or Dirichlet grid, and **F** periodic between
free-slip plates. Rows marked † are new in 0.7.0 (unreleased).
In the Kuramoto–Sivashinsky height row, the linear drift uses unmixed fourth derivatives
and the gradient-norm term is centred.

<div class="stepper-table"></div>

| Stepper | Equation | d {: .stepper-dimension } | Domains | Noise |
| --- | --- | --- | --- | --- |
| [Diffusion](linear.md#diffusion) | $du=\nu\Delta u\,dt+\sigma\,dW_Q$ | 1–3 {: .stepper-dimension } | P, R, B | Additive |
| [Advection–diffusion](linear.md#advectiondiffusion) | $du=(\nu\Delta u-v\cdot\nabla u)\,dt+\sigma\,dW_Q$ | 1–3 {: .stepper-dimension } | P | Additive |
| [Wave and Klein–Gordon](linear.md#stochastic-wave-and-kleingordon-equations) † | $dv=(c^2u_{xx}-m^2u)\,dt+\sigma\,dW_Q$, $du=v\,dt$ | 1 {: .stepper-dimension } | P | Additive |
| [Burgers](nonlinear.md#burgers) | $du=[\nu u_{xx}-b(u^2)_x/2]\,dt+\sigma\,dW_Q$ | 1 {: .stepper-dimension } | P, R | Additive |
| [Vector Burgers](nonlinear.md#vector-burgers) | $du=[\nu\Delta u-b(u\cdot\nabla)u]\,dt+\sigma\,\nabla dW_Q$ | 2–3 {: .stepper-dimension } | P | Potential |
| [Kuramoto–Sivashinsky height](nonlinear.md#ks-height) | $du=(L u - b\,\mathcal{G}(u)/2)\,dt+\sigma\,dW_Q$ | 1–3 {: .stepper-dimension } | P, R | Additive |
| [Kuramoto–Sivashinsky conservative](nonlinear.md#ks-conservative) | $du=[-\psi_1 u_{xx}-\psi_2 u_{xxxx}-b(u^2)_x/2]\,dt+\sigma\,dW_Q$ | 1 {: .stepper-dimension } | P, R | Additive |
| [Navier–Stokes vorticity](nonlinear.md#navierstokes-vorticity) | $d\omega=(\nu\Delta\omega-\mu\omega-bv\cdot\nabla\omega)\,dt+\sigma\,dW_Q$ | 2 {: .stepper-dimension } | P | Additive |
| [Kolmogorov flow vorticity](nonlinear.md#kolmogorov-flow-vorticity) | $d\omega=(\nu\Delta\omega-\mu\omega-bv\cdot\nabla\omega+f)\,dt+\sigma\,dW_Q$ | 2 {: .stepper-dimension } | P | Additive |
| [β-plane flow](nonlinear.md#beta-plane-quasi-geostrophic) † | $dq=[-bJ(\psi,q)-\beta\psi_x-rq+\nu\Delta q]\,dt+\sigma\,dW_Q$ | 2 {: .stepper-dimension } | P | Additive |
| [Rayleigh–Bénard](nonlinear.md#rayleigh-benard) † | Coupled vorticity and temperature | 2 {: .stepper-dimension } | F | Additive on vorticity |
| [Korteweg–de Vries](nonlinear.md#kortewegde-vries) † | $du=[-b_1(u^2)_x/2-a_3u_{xxx}]\,dt+\sigma\,dW_Q$ | 1 {: .stepper-dimension } | P | Additive |
| [Benjamin–Bona–Mahony](nonlinear.md#benjamin-bona-mahony) † | $du=(1-g\partial_x^2)^{-1}[-au_x-b(u^2)_x/2]\,dt+\sigma\,dW_Q$ | 1 {: .stepper-dimension } | P | Additive |
| [Ostrovsky](nonlinear.md#ostrovsky) † | $dA=[-\alpha(A^2)_x/2-\beta A_{xxx}+\gamma\partial_x^{-1}A]\,dt+\sigma\,dW_Q$ | 1 {: .stepper-dimension } | P | Additive |
| [Allen–Cahn](reaction.md#allencahn) | $du=[\nu\Delta u+\lambda(u-u^3)]\,dt+\sigma G(u)\,dW_Q$ | 1–3 {: .stepper-dimension } | P, R, B | Additive or multiplicative |
| [Reaction–diffusion](reaction.md#additive-reactiondiffusion) | $du=[\nu\Delta u-r u+f(u)]\,dt+\sigma\,dW_Q$ | 1–3 {: .stepper-dimension } | P | Additive |
| [Cahn–Hilliard](reaction.md#cahnhilliard) | $du=\nu\Delta(c_1 u+c_3 u^3-\gamma\Delta u)\,dt+\sigma\,dW_Q$ | 1–3 {: .stepper-dimension } | P, R, B | Additive |
| [Swift–Hohenberg](reaction.md#swifthohenberg) | $du=[r u-(k_c+\Delta)^2u+P(u)]\,dt+\sigma\,dW_Q$ | 1–3 {: .stepper-dimension } | P, R, B | Additive |
| [Multi-field reaction–diffusion](reaction.md#multi-field-reactiondiffusion) | Gray–Scott, Brusselator, Oregonator and amplitude equations, experimental | 1–3 {: .stepper-dimension } | P | Additive |

## Supported everywhere

- Explicit JAX keys, Gaussian additive increments and all noise spectra.
- Increment sampling, replay, coupled coarsening, rollouts and ensembles.

## Exceptions

- Linear steppers use exact propagation. Nonlinear drift supports ETDRK orders 1–4,
  or order 4 only for β-plane flow and Rayleigh–Bénard.
- Rayleigh–Bénard forcing uses `Modes`.
- Taming, multiplicative noise and exact-flow splitting belong to Allen–Cahn.
- Reflection is additive only and depends on the drift parity. The periodic
  structure-factor utilities require Fourier coefficients on a periodic grid.
- See the [feature exceptions and downloadable probe matrix](../capabilities.md).
