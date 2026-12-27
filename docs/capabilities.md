# Stepper capabilities

[Probe CSV](capabilities.csv).

## Supported everywhere

- Explicit JAX keys.
- Periodic noise: Additive, Matérn, Band, Conservative, Modes.
- Rayleigh–Bénard: additive Modes.
- Replay, coarsening, rollouts, ensembles.

## Extensions {#exceptions-and-extensions}

<div class="stepper-table"></div>

| Stepper | Drift | Special domains | Noise |
| --- | --- | --- | --- |
| StochasticAllenCahn | ETDRK 1–4, taming, Lie and Strang, experimental ETDRK Taylor 2–4, Wick drift (1-D and 2-D) | Reflected (even/odd), Bounded Neumann, Bounded Dirichlet | Switchable mean, multiplicative Euler–Maruyama and Milstein, Wagner–Platen, ERKM 1.5 |
| StochasticDiffusion | Exact linear | Reflected (even/odd), Bounded Neumann, Bounded Dirichlet | Switchable mean |
| StochasticWave | Exact linear (1-D) | — | Switchable mean, velocity forcing |
| StochasticAdvectionDiffusion | Exact linear, complex symbol | — | Switchable mean |
| StochasticKortewegDeVries | ETDRK 1–4, complex symbol | — | Switchable mean |
| StochasticBenjaminBonaMahony | ETDRK 1–4, complex symbol | — | Switchable mean |
| StochasticOstrovsky | ETDRK 1–4, complex symbol | — | DC unforced |
| StochasticBurgers | ETDRK 1–4, experimental ETDRK Taylor 2–4 | Reflected (odd) | Switchable mean |
| StochasticVectorBurgers | ETDRK 1–4, experimental ETDRK Taylor 2–4 | — | DC unforced, potential forcing |
| StochasticKuramotoSivashinsky | ETDRK 1–4, experimental ETDRK Taylor 2–4 | Reflected (even) | Switchable mean |
| StochasticKuramotoSivashinskyConservative | ETDRK 1–4, experimental ETDRK Taylor 2–4 | Reflected (odd) | Switchable mean |
| StochasticReactionDiffusion | ETDRK 1–4, experimental EWP and EWP OU, additive Lie (1-D and 2-D), experimental ETDRK Taylor 2–4 | — | Switchable mean, multiplicative Euler–Maruyama and Milstein (ETDRK drift orders 1–4) |
| StochasticReactionDiffusionSystem | ETDRK 1–4 (experimental) | — | Switchable mean, independent or correlated channels |
| StochasticGrayScott | ETDRK 1–4 (experimental) | — | Switchable mean, independent or correlated channels |
| StochasticFisherKPP | ETDRK 1–4 (experimental) | — | Switchable mean |
| StochasticBrusselator | ETDRK 1–4 (experimental) | — | Switchable mean, independent or correlated channels |
| StochasticRealGinzburgLandau | ETDRK 1–4 (experimental), Wick drift (1-D and 2-D) | — | Switchable mean, independent or correlated channels |
| StochasticComplexGinzburgLandau | ETDRK 1–4 (experimental), Wick drift (1-D and 2-D) | — | Switchable mean, circular forcing |
| StochasticNewellWhiteheadSegel | ETDRK 1–4 (experimental), complex symbol | — | Switchable mean, circular forcing |
| StochasticOregonator | ETDRK 1–4, [Strang](steppers/reaction.md#stiff-reaction-splitting) (experimental) | — | Switchable mean, independent channels |
| StochasticCahnHilliard | ETDRK 1–4, experimental ETDRK Taylor 2–4 | Reflected (even/odd), Bounded Neumann, Bounded Dirichlet | DC unforced |
| StochasticSwiftHohenberg | ETDRK 1–4, experimental ETDRK Taylor 2–4 | Reflected (even/odd), Bounded Neumann, Bounded Dirichlet | Switchable mean |
| StochasticNavierStokesVorticity | ETDRK 1–4, experimental ETDRK Taylor 2–4 | — | DC unforced |
| StochasticKolmogorovFlowVorticity | ETDRK 1–4, experimental ETDRK Taylor 2–4 | — | DC unforced |
| StochasticQuasiGeostrophic | ETDRK 4, complex symbol | — | DC unforced |
| StochasticRayleighBenard | ETDRK 4, complex symbol | Free-slip plates | Vorticity mode pairs |

??? info "Core utilities"

    | Utility | Accepted inputs | Result |
    | --- | --- | --- |
    | [wrap_additive](steppers/linear.md#wrap-additive) | Stock scalar `GeneralLinearStepper` | `StochasticGenericStepper`, exact OU kicks |
    | [lattice_counterterm](steppers/reaction.md#exponax_spde.lattice_counterterm) | Periodic unreflected additive Allen–Cahn or diffusion, or explicit stable reference | `LatticeCounterterm`, full-grid point variance |
    | [mlmc](multilevel.md) | Factory of steppers with the increment protocol, scalar payoff | `MLMCResult` with an interval, [tested problems](multilevel.md#what-has-been-tested) |

## Supported combinations and why {#supported-combinations-and-why}

??? info "Scope register"

    Signature exclusions use the usual unexpected-keyword error.

    | Stepper or function | Rejected combination | Kind | Reason | Evidence |
    | --- | --- | --- | --- | --- |
    | StochasticAllenCahn | A trace option outside Wagner–Platen | structural | Only Wagner–Platen uses this trace stage. | [#136](https://github.com/GVourvachakis/exponax-spde/issues/136) |
    | StochasticAllenCahn | Norm taming outside the validated scope | not yet validated | The norm-tamed cubic was validated only for unreflected additive ETDRK1 with taming enabled. | [#77](https://github.com/GVourvachakis/exponax-spde/issues/77) |
    | StochasticAllenCahn | Taylor with multiplicative noise, Milstein or taming | structural | The Taylor corrections use the additive convolution and derivatives of the untamed drift. | [#14](https://github.com/GVourvachakis/exponax-spde/issues/14) |
    | StochasticAllenCahn | Wagner–Platen or ERKM 1.5 with additive noise, taming or Milstein | reaction-specific | These stages use the untamed Allen–Cahn cubic and their own multiplicative noise terms. | [#136](https://github.com/GVourvachakis/exponax-spde/issues/136) |
    | StochasticAllenCahn | Reflected Wagner–Platen or ERKM 1.5 | not yet validated | The multiplicative higher-stage noise has only been validated without reflection. | [#136](https://github.com/GVourvachakis/exponax-spde/issues/136) |
    | StochasticAllenCahn | Changing the order of Wagner–Platen or ERKM 1.5 | structural | The number and form of the stages are part of the scheme. | [#136](https://github.com/GVourvachakis/exponax-spde/issues/136) |
    | StochasticAllenCahn | Lie or Strang with multiplicative noise or Milstein | structural | The split uses an exact additive convolution and has no exact multiplicative linear substep. | [#174](https://github.com/GVourvachakis/exponax-spde/issues/174) |
    | StochasticAllenCahn | Lie or Strang with order other than 1 | structural | These compositions have fixed substeps and no ETDRK stage order to select. | [#174](https://github.com/GVourvachakis/exponax-spde/issues/174) |
    | StochasticAllenCahn | Lie or Strang with taming | reaction-specific | The exact reaction flow is for the untamed Allen–Cahn cubic. | [#174](https://github.com/GVourvachakis/exponax-spde/issues/174) |
    | StochasticAllenCahn | Traced Milstein spectral decay | structural | The trace-class spectral condition must be checked at construction. | [#8](https://github.com/GVourvachakis/exponax-spde/issues/8) |
    | StochasticAllenCahn | Non-trace-class Milstein forcing | mathematical | The pointwise Milstein correction needs a finite continuum covariance trace. | [#8](https://github.com/GVourvachakis/exponax-spde/issues/8) |
    | StochasticReactionDiffusion | Multiplicative Lie, EWP, EWP OU or Taylor | structural | These stages use additive convolution and do not implement a multiplicative split or Taylor correction. | [#174](https://github.com/GVourvachakis/exponax-spde/issues/174) |
    | StochasticReactionDiffusion | Traced Milstein spectral decay | structural | The trace-class spectral condition must be checked at construction. | [#8](https://github.com/GVourvachakis/exponax-spde/issues/8) |
    | StochasticReactionDiffusion | Non-trace-class Milstein forcing | mathematical | The pointwise Milstein correction needs a finite continuum covariance trace. | [#8](https://github.com/GVourvachakis/exponax-spde/issues/8) |
    | StochasticReactionDiffusion | Additive Wagner–Platen with a different stage order | structural | The additive Wagner–Platen formulas have fixed stages. | [#174](https://github.com/GVourvachakis/exponax-spde/issues/174) |
    | StochasticReactionDiffusion | Bounded or reflected geometry | not yet validated | Generic scalar forcing has only been validated on unreflected periodic grids. | [#174](https://github.com/GVourvachakis/exponax-spde/issues/174) |
    | StochasticReactionDiffusion | Changing the ETDRK order for generic Lie | structural | Lie composes one reaction flow with one exact diffusion step. | [#174](https://github.com/GVourvachakis/exponax-spde/issues/174) |
    | StochasticReactionDiffusion | Generic Lie in three dimensions | not yet validated | Only one- and two-dimensional generic Lie parity fixtures are validated. | [#174](https://github.com/GVourvachakis/exponax-spde/issues/174) |
    | StochasticReactionDiffusion | Missing reaction flow or simultaneous drift and flow | reaction-specific | The supplied flow must advance the entire pointwise reaction without an additional reaction drift. | [#174](https://github.com/GVourvachakis/exponax-spde/issues/174) |
    | StochasticReactionDiffusion | A separate linear reaction in the Lie symbol | structural | The diffusion-only substep must not count any reaction twice. | [#174](https://github.com/GVourvachakis/exponax-spde/issues/174) |
    | StochasticReactionDiffusion | Dealiased generic Lie reaction | structural | The reaction substep is a collocation flow rather than a projected reaction integrator. | [#174](https://github.com/GVourvachakis/exponax-spde/issues/174) |
    | StochasticReactionDiffusion | Reaction flow passed to a non-Lie method | structural | ETDRK and Wagner–Platen use the reaction drift rather than its flow. | [#174](https://github.com/GVourvachakis/exponax-spde/issues/174) |
    | Periodic scalar noise | Multiplicative noise with noise_symmetry | not yet validated | No reflected multiplicative covariance and replay path has been validated. | [#174](https://github.com/GVourvachakis/exponax-spde/issues/174) |
    | Periodic scalar noise | Directional Modes with a reflected field | structural | A directional pair is not generally invariant under the independent axis reflections. | [#8](https://github.com/GVourvachakis/exponax-spde/issues/8) |
    | Periodic scalar noise | Reflection parity incompatible with the stepper | structural | The stepper only advertises parities its drift can preserve. | [#8](https://github.com/GVourvachakis/exponax-spde/issues/8) |
    | Periodic scalar noise | Complex-symbol multiplicative forcing | not yet validated | Complex-symbol Wiener products and temporal coupling have not been validated. | [#174](https://github.com/GVourvachakis/exponax-spde/issues/174) |
    | Periodic stochastic step | Calling the deterministic unkeyed step entry point | structural | A stochastic step requires a key or a supplied increment. | [#174](https://github.com/GVourvachakis/exponax-spde/issues/174) |
    | Additive stochastic Taylor | Taylor corrections on ETDRK1 | mathematical | A first-order deterministic drift would still limit the combined order. | [#14](https://github.com/GVourvachakis/exponax-spde/issues/14) |
    | Additive stochastic Taylor | Reflected Taylor corrections | not yet validated | The Taylor covariance and trace corrections are validated only without reflection. | [#14](https://github.com/GVourvachakis/exponax-spde/issues/14) |
    | StochasticBurgers | Conservative scalar Burgers in higher dimensions | structural | The conservative scalar form has one differentiated flux; use StochasticVectorBurgers for d ≥ 2. | [#120](https://github.com/GVourvachakis/exponax-spde/issues/120) |
    | StochasticKortewegDeVries | Scalar Korteweg–de Vries in higher dimensions | structural | The scalar dispersive flux uses one periodic direction. | [#132](https://github.com/GVourvachakis/exponax-spde/issues/132) |
    | StochasticVectorBurgers | Vector Burgers outside two or three dimensions | structural | The multidimensional potential-forcing implementation is for two or three components. | [#120](https://github.com/GVourvachakis/exponax-spde/issues/120) |
    | StochasticKuramotoSivashinsky | Height form outside dimensions 1–3 | not yet validated | The height dynamics were validated only for the supported periodic dimensions. | [#96](https://github.com/GVourvachakis/exponax-spde/issues/96) |
    | StochasticKuramotoSivashinskyConservative | Conservative scalar Kuramoto–Sivashinsky in higher dimensions | structural | The conservative scalar form has one differentiated flux; use the StochasticKuramotoSivashinsky height form for d ≥ 2. | [#96](https://github.com/GVourvachakis/exponax-spde/issues/96) |
    | StochasticCahnHilliard | Cahn–Hilliard outside dimensions 1–3 | not yet validated | The conservative fourth-order model was validated only on grids of dimension one through three. | [#120](https://github.com/GVourvachakis/exponax-spde/issues/120) |
    | StochasticSwiftHohenberg | Swift–Hohenberg outside dimensions 1–3 | not yet validated | The fourth-order Swift–Hohenberg model was validated only on grids of dimension one through three. | [#14](https://github.com/GVourvachakis/exponax-spde/issues/14) |
    | StochasticSwiftHohenberg | Odd parity with even reaction powers or unresolved coefficients | reaction-specific | Only an odd polynomial preserves the odd subspace and its coefficients must be known to verify this. | [#8](https://github.com/GVourvachakis/exponax-spde/issues/8) |
    | Vorticity steppers | Vorticity outside two dimensions | structural | The model evolves scalar vorticity and does not include 3-D vortex stretching. | [#14](https://github.com/GVourvachakis/exponax-spde/issues/14) |
    | Bounded steppers | Directional Fourier modes on cell-centred bounded grids | structural | Directional periodic pairs are not the sine or cosine eigenbasis of these boundaries. | [#8](https://github.com/GVourvachakis/exponax-spde/issues/8) |
    | Bounded steppers | Bounded grids outside dimensions 1–3 | not yet validated | The cell-centred sine and cosine models were validated only in one through three dimensions. | [#8](https://github.com/GVourvachakis/exponax-spde/issues/8) |
    | bounded.StochasticSwiftHohenberg | Non-odd or unresolved Dirichlet polynomial | reaction-specific | The odd extension representing Dirichlet conditions is preserved only by a concrete odd polynomial. | [#8](https://github.com/GVourvachakis/exponax-spde/issues/8) |
    | adaptive_rollout | Any stepper other than periodic scalar Allen–Cahn | not yet validated | Direct dyadic draws and the backstop were validated only for the scalar Allen–Cahn model. | [#33](https://github.com/GVourvachakis/exponax-spde/issues/33) |
    | adaptive_rollout | Outside 1-D/2-D half-rule ETDRK1 with Matérn, no reflection, no taming or Milstein | not yet validated | The controller, direct draws and backstop were validated only for this ETDRK1 combination. | [#33](https://github.com/GVourvachakis/exponax-spde/issues/33) |
    | adaptive_rollout | Dyadic levels outside the integer tick range | structural | Step sizes are represented on a 32-bit integer tick grid. | [#33](https://github.com/GVourvachakis/exponax-spde/issues/33) |
    | adaptive_rollout | Dynamically traced output times | structural | The output-time schedule is converted to static ticks before the compiled loop. | [#33](https://github.com/GVourvachakis/exponax-spde/issues/33) |
    | adaptive_rollout | Output times not aligned to the coarse dyadic step | structural | The solver must reach every requested output time using an integer tick schedule. | [#33](https://github.com/GVourvachakis/exponax-spde/issues/33) |
    | adaptive_rollout | Dyadic output schedule outside the representable range | structural | The finest width must remain nonzero and the final tick must fit in int32. | [#33](https://github.com/GVourvachakis/exponax-spde/issues/33) |
    | stochastic_structure_factor | Bounded stepper | structural | The structure factor uses a periodic Fourier basis rather than bounded eigenmodes. | [#120](https://github.com/GVourvachakis/exponax-spde/issues/120) |
    | richardson_weak_extrapolation | Missing increment protocol | structural | The fine increments must be sampled, applied and coarsened on the same path. | [#120](https://github.com/GVourvachakis/exponax-spde/issues/120) |
    | richardson_weak_extrapolation | Missing dt metadata | structural | Both step widths are needed to verify the two-to-one coupling. | [#120](https://github.com/GVourvachakis/exponax-spde/issues/120) |
    | richardson_weak_extrapolation | Step-width ratio other than two | structural | The extrapolator couples exactly two fine steps to each coarse step. | [#120](https://github.com/GVourvachakis/exponax-spde/issues/120) |
    | richardson_weak_extrapolation | Mismatched geometry, scheme or noise configuration | structural | A shared increment must describe the same grid, basis, scheme and forcing on both levels. | [#120](https://github.com/GVourvachakis/exponax-spde/issues/120) |
    | richardson_weak_extrapolation | Mismatched reflection | structural | The fine and coarse steps must represent the same reflected Wiener process. | [#120](https://github.com/GVourvachakis/exponax-spde/issues/120) |
    | richardson_weak_extrapolation | Mismatched spectra | structural | The fine and coarse steps must have the same forcing covariance. | [#120](https://github.com/GVourvachakis/exponax-spde/issues/120) |
    | wrap_additive | Non-Hermitian stored Fourier symbol | mathematical | The Fourier conjugacy constraints are required for a real-valued field. | [#78](https://github.com/GVourvachakis/exponax-spde/issues/78) |
    | experimental.wrap_additive | Unsupported upstream stepper class | not yet validated | The wrapper has only been validated with the stock linear and polynomial coefficient conventions. | [#78](https://github.com/GVourvachakis/exponax-spde/issues/78) |
    | wrap_additive | Polynomial or non-stock stepper | structural | The core wrapper is limited to exact linear transitions. | [#246](https://github.com/GVourvachakis/exponax-spde/issues/246) |
    | wrap_additive | Multichannel stock stepper | not yet validated | The generic wrapper implements scalar forcing rather than cross-channel covariance. | [#78](https://github.com/GVourvachakis/exponax-spde/issues/78) |
    | wrap_additive | Symbol incompatible with the stock drift | structural | The additive convolution must use the same generator as the deterministic stepper. | [#78](https://github.com/GVourvachakis/exponax-spde/issues/78) |
    | StochasticReactionDiffusionSystem | Explicit channel spectra together with per-channel Matérn exponents | structural | Each channel needs one unambiguous spectral specification. | [#97](https://github.com/GVourvachakis/exponax-spde/issues/97) |
    | StochasticReactionDiffusionSystem | Incomplete or mixed correlated and independent forcing | structural | A shared spectrum and mixing factor define covariance without a separate per-channel amplitude. | [#97](https://github.com/GVourvachakis/exponax-spde/issues/97) |
    | StochasticReactionDiffusionSystem | Non-supported dimensions or order | not yet validated | The reaction-system integrator covers dimensions one through three and ETDRK orders one through four. | [#97](https://github.com/GVourvachakis/exponax-spde/issues/97) |
    | StochasticRealGinzburgLandau | Negative cubic saturation coefficient | reaction-specific | The amplitude preset uses cubic saturation or its linear limit. | [#187](https://github.com/GVourvachakis/exponax-spde/issues/187) |
    | StochasticRealGinzburgLandau | Incomplete or mixed correlated and independent forcing | structural | A shared spectrum and mixing factor define covariance without a separate per-channel amplitude. | [#187](https://github.com/GVourvachakis/exponax-spde/issues/187) |
    | StochasticComplexGinzburgLandau | Negative cubic saturation coefficient | reaction-specific | The amplitude preset uses cubic saturation or its linear limit. | [#189](https://github.com/GVourvachakis/exponax-spde/issues/189) |
    | StochasticComplexGinzburgLandau | Non-supported dimensions or order | not yet validated | The block path covers periodic dimensions one through three and ETDRK orders one through four. | [#189](https://github.com/GVourvachakis/exponax-spde/issues/189) |
    | StochasticComplexGinzburgLandau | Rough additive noise in d ≥ 2 (warning) | mathematical | Rough forcing can require renormalisation of the cubic (Hoshino, Inahama and Naganuma, 2017). | [#189](https://github.com/GVourvachakis/exponax-spde/issues/189) |
    | StochasticNewellWhiteheadSegel | Dimensions other than two | structural | The roll operator uses distinct longitudinal and transverse axes. | [#187](https://github.com/GVourvachakis/exponax-spde/issues/187) |
    | StochasticNewellWhiteheadSegel | Negative cubic saturation coefficient | reaction-specific | The amplitude preset uses cubic saturation or its linear limit. | [#187](https://github.com/GVourvachakis/exponax-spde/issues/187) |
    | StochasticNewellWhiteheadSegel | Exponential Runge–Kutta order outside 1–4 | not yet validated | The block path covers periodic dimensions one through three and ETDRK orders one through four. | [#187](https://github.com/GVourvachakis/exponax-spde/issues/187) |
    | StochasticNewellWhiteheadSegel | Rough additive noise (warning) | mathematical | Weakly damped roll modes require spectral decay faster than power 1/2. | [#187](https://github.com/GVourvachakis/exponax-spde/issues/187) |
    | StochasticOregonator | Dimensions outside one through three | not yet validated | The block path covers periodic dimensions one through three and ETDRK orders one through four. | [#190](https://github.com/GVourvachakis/exponax-spde/issues/190) |
    | StochasticOregonator | Exponential Runge–Kutta order outside 1–4 | not yet validated | The block path covers periodic dimensions one through three and ETDRK orders one through four. | [#190](https://github.com/GVourvachakis/exponax-spde/issues/190) |
    | StochasticOregonator | Rough additive noise (warning) | mathematical | No renormalisation theory is established for this rational reaction. | [#190](https://github.com/GVourvachakis/exponax-spde/issues/190) |
    | StochasticOregonator | Log-normal light outside one dimension | not yet validated | The log-normal light basis and its validation are one-dimensional. | [#221](https://github.com/GVourvachakis/exponax-spde/issues/221) |
    | StochasticOregonator | Supplied light outside ETDRK2 | not yet validated | The left-point light rule is registered for the two ETDRK2 stages. | [#221](https://github.com/GVourvachakis/exponax-spde/issues/221) |
    | StochasticAllenCahn | Wick drift in three dimensions | mathematical | In three dimensions Wick ordering alone is insufficient. | [#188](https://github.com/GVourvachakis/exponax-spde/issues/188) |
    | StochasticRealGinzburgLandau | Wick drift in three dimensions | mathematical | In three dimensions Wick ordering alone is insufficient. | [#188](https://github.com/GVourvachakis/exponax-spde/issues/188) |
    | StochasticComplexGinzburgLandau | Wick drift in three dimensions | mathematical | In three dimensions Wick ordering alone is insufficient. | [#188](https://github.com/GVourvachakis/exponax-spde/issues/188) |
    | StochasticAllenCahn | Wick drift outside untamed additive ETDRK orders 1–4 | not yet validated | Wick drifts are validated for untamed additive ETDRK orders one through four. | [#188](https://github.com/GVourvachakis/exponax-spde/issues/188) |
    | StochasticNewellWhiteheadSegel | Wick drift for the degenerate roll symbol | mathematical | There is no established Wick renormalisation for the degenerate roll operator. | [#188](https://github.com/GVourvachakis/exponax-spde/issues/188) |
    | lattice_counterterm | Unsupported stepper input | not yet validated | Stepper inputs use the unreflected scalar additive forcing of periodic Allen–Cahn or diffusion. | [#188](https://github.com/GVourvachakis/exponax-spde/issues/188) |
    | lattice_counterterm | Stepper mixed with explicit geometry or forcing | structural | The grid and forcing must each have one source. | [#188](https://github.com/GVourvachakis/exponax-spde/issues/188) |
    | lattice_counterterm | Unrecognised two-dimensional asymptotic spectrum | not yet validated | The two-dimensional split requires an established high-wavenumber power limit. | [#188](https://github.com/GVourvachakis/exponax-spde/issues/188) |
    | Conservative | Conservative wrapper around a directional or nested spectrum | structural | The conservative spectrum is defined here by applying one gradient-power factor to Matérn or Band. | [#8](https://github.com/GVourvachakis/exponax-spde/issues/8) |
    | Modes | Distinct listed directions alias on the chosen grid | structural | Each stored Fourier mode must have exactly one unambiguous supplied power. | [#8](https://github.com/GVourvachakis/exponax-spde/issues/8) |
    | Explicit spectra | Nondefault noise_alpha and an explicit spectrum together | structural | Use one parameterisation so that covariance has a single source. | [#8](https://github.com/GVourvachakis/exponax-spde/issues/8) |
    | symmetry.restrict | Odd periodic grid in reflection restriction | structural | The reflected half grid includes endpoint pairs from an even periodic extension. | [#8](https://github.com/GVourvachakis/exponax-spde/issues/8) |
    | mlmc | Allocation above max_paths | structural | The requested tolerance exceeds the configured sampling budget. | [#137](https://github.com/GVourvachakis/exponax-spde/issues/137) |
    | mlmc | Level too fine for step-index representation | structural | The level would exceed the integer step-index range of the rollout. | [#137](https://github.com/GVourvachakis/exponax-spde/issues/137) |
    | mlmc | Insufficient weak-tail convergence at automatic level cap | not yet validated | The automatic pilot only validates the bias budget through level nine. | [#137](https://github.com/GVourvachakis/exponax-spde/issues/137) |
    | mlmc | Insufficient weak-tail convergence at finest_level | not yet validated | The measured weak tail does not validate the requested bias budget at the chosen finest level. | [#137](https://github.com/GVourvachakis/exponax-spde/issues/137) |
    | Bounded steppers | Multiplicative noise keyword | not yet validated | The bounded transforms have no validated pointwise multiplicative forcing or replay. | [#174](https://github.com/GVourvachakis/exponax-spde/issues/174) |
    | StochasticReactionDiffusion | Milstein with additive noise | structural | Milstein corrects state-dependent forcing only. | [#174](https://github.com/GVourvachakis/exponax-spde/issues/174) |
    | Non-Allen–Cahn steppers | Taming keyword | reaction-specific | Only taming of the Allen–Cahn cubic is validated. | [#77](https://github.com/GVourvachakis/exponax-spde/issues/77) |
    | Diffusion and advection–diffusion | Per-axis diffusivity | not yet validated | The stochastic convolution has been validated only for an isotropic symbol. | [#8](https://github.com/GVourvachakis/exponax-spde/issues/8) |
    | mlmc | Positive target RMSE whose variance budget is not representable | structural | The variance budget must be positive and representable in floating point. | [#137](https://github.com/GVourvachakis/exponax-spde/issues/137) |
    | StochasticRayleighBenard | Dimensions other than two | not yet validated | The mixed basis and vorticity–temperature system cover two dimensions. | [#191](https://github.com/GVourvachakis/exponax-spde/issues/191) |
    | StochasticRayleighBenard | Forcing outside sign-reflected Modes | not yet validated | Body forcing uses explicit real mode pairs in a mixed Fourier–sine basis. | [#191](https://github.com/GVourvachakis/exponax-spde/issues/191) |
    | StochasticRayleighBenard | Horizontal mean or Nyquist forcing or invalid sine index | structural | The forcing uses paired horizontal harmonics and vertical sine modes. | [#191](https://github.com/GVourvachakis/exponax-spde/issues/191) |
    | StochasticBenjaminBonaMahony | Dimensions other than one | structural | The regularised scalar flux uses one periodic direction. | [#252](https://github.com/GVourvachakis/exponax-spde/issues/252) |
    | StochasticOstrovsky | Dimensions other than one | structural | The scalar flux and inverse derivative use one periodic direction. | [#251](https://github.com/GVourvachakis/exponax-spde/issues/251) |
    | StochasticWave | Dimensions other than one | not yet validated | The displacement and velocity covariance was validated only in one dimension. | [#134](https://github.com/GVourvachakis/exponax-spde/issues/134) |

[Estimator compatibility](estimators.md#estimator-compatibility).
