---
tags:
  - Numerical methods
  - Transport
  - Phase fields
  - Fluid dynamics
  - Pattern formation
  - Interfaces
  - Reaction–diffusion
---

# Demonstration gallery

Each card identifies the version that provides its
stepper. The Cahn–Hilliard and water-wave pages also need SciPy, which JAX no
longer installs from 0.12.2. The runtime class describes the full preset's execution budget.

## Numerical methods

<div class="grid cards gallery-runnable" markdown>

-   ![Terminal diffusion fields and a curl-free vector Burgers field](images/gallery/quickstart.png)

    **[Quickstart](examples/quickstart.ipynb)**

    <span class="gallery-status">Implemented · v0.5.0</span> · Quick

    How does an ensemble represent one additive model? Observe the saved
    state shape and fixed-key replay. [Coupled replay test](../tests/test_stochastic/test_contracts.py).

    ??? note "Stated limits"
        **Derivation:** The zero-noise limit is the stock deterministic step.

        **Measurement:** Ensemble shape and replay are checked on fixed keys.

        **Diagnostic:** Example fields illustrate the interface, not a continuum limit.

-   ![Three diffusion-mode means and variances with ensemble error bars](images/gallery/exact_diffusion.png)

    **[Exact diffusion](examples/exact_diffusion.ipynb)**

    <span class="gallery-status">Implemented · v0.5.0</span> · Quick

    Which moments can be predicted mode by mode? Measure mean decay
    and modal variance. [Frozen convolution and coupled diffusion tests](../tests/test_stochastic/test_contracts.py).

    ??? note "Stated limits"
        **Derivation:** The exact convolution gives mean decay and finite-time and stationary variances.

        **Measurement:** Show small ensembles with two standard errors.

        **Diagnostic:** Error bars illustrate the laws, not a simultaneous gate.

-   ![Closed reaction flow, exact kick powers and deterministic splitting differences](images/gallery/reaction_ou_splitting.png)

    **[Exact reaction and Ornstein–Uhlenbeck substeps](examples/reaction_ou_splitting.ipynb)**

    <span class="gallery-status">Implemented · v0.5.0</span> · Quick

    What can each substep reproduce exactly? [Frozen exact reaction limits and split convolution-law tests](../tests/test_stochastic/test_exact_splitting.py).

    ??? note "Stated limits"
        **Derivation:** The reaction has a closed flow. The diffusion substep integrates the Gaussian convolution.

        **Measurement:** Compare both substeps against their separate exact laws.

        **Diagnostic:** Differences of combined steps under refinement illustrate splitting error.

-   ![Paired terminal errors for one-stage exponential time differencing and Wagner–Platen](images/gallery/additive_order_comparison.png)

    **[Higher-order additive schemes](examples/additive_order_comparison.ipynb)**

    <span class="gallery-status">Implemented · v0.5.0</span> · Standard

    When does joint noise improve a paired terminal error? [Frozen additive Wagner–Platen order test](../tests/test_stochastic/test_wagner_platen_order.py).

    ??? note "Stated limits"
        **Derivation:** Coarsen the same paths and measure spatial and ensemble root-mean-square error.

        **Measurement:** The registered slopes were 0.995 for the one-stage exponential step and 1.490 for exponential Wagner–Platen with an exact Ornstein–Uhlenbeck part.

        **Diagnostic:** The demo fits smaller samples without issuing a verdict or making a continuum claim.

</div>

## Transport

<div class="grid cards gallery-runnable" markdown>

-   ![Complex mode trajectory and finite-time power with and without advection](images/gallery/advection_diffusion_phase.png)

    **[Advection and diffusion in Fourier coordinates](examples/advection_diffusion_phase.ipynb)**

    <span class="gallery-status">Implemented · v0.5.0</span> · Quick

    Does transport rotate phase without changing modal power? [Frozen phase-aware coarsening and exact power tests](../tests/test_stochastic/test_complex_advection_diffusion.py).

    ??? note "Stated limits"
        **Derivation:** Only the real damping contributes to the convolution variance.

        **Measurement:** Compare a Fourier phase and sample finite-time power with two standard errors.

        **Diagnostic:** Small ensembles illustrate a linear law, not transport by a random velocity.

-   ![Mean and first-mode powers under Neumann and Dirichlet walls](images/gallery/wall_bounded_diffusion.png)

    **[Diffusion between walls](examples/wall_bounded_diffusion.ipynb)**

    <span class="gallery-status">Implemented · v0.5.0</span> · Quick

    How do Neumann and Dirichlet walls change the mean and first-mode power? [Frozen mirrored equivalence and bounded modal-law tests](../tests/test_stochastic/test_bounded.py).

    ??? note "Stated limits"
        **Derivation:** The orthonormal cosine and sine bases diagonalise the heat operator.

        **Measurement:** Compare the reflected deterministic path and ensemble powers with their references.

        **Diagnostic:** A Dirichlet field may have a nonzero spatial mean without a constant mode.

</div>

## Phase fields

<div class="grid cards gallery-runnable" markdown>

-   ![One-dimensional stationary spectrum and its exact reference](images/gallery/validate_stochastic_allen_cahn.png)

    **[Allen–Cahn validation](validation/validate_stochastic_allen_cahn.ipynb)**

    <span class="gallery-status">Implemented · v0.5.0</span> · Long

    Do temporal and invariant laws match independent predictions? Compare
    modal variance and paired strong root-mean-square error.
    [Frozen validation evidence](validation_evidence.csv).

    ??? note "Stated limits"
        **Derivation:** The linear convolution gives exact modal variances.

        **Measurement:** Registered comparisons give finite-grid confidence intervals.

        **Diagnostic:** Coarsening images are not continuum-rate estimates.

-   ![Four snapshots of white-noise nucleation on the square](images/gallery/cahn_hilliard_cook_nucleation.png)

    **[Cahn–Hilliard–Cook nucleation](examples/cahn_hilliard_cook_nucleation.ipynb)**

    <span class="gallery-status">Implemented · v0.5.0</span> · Long

    What changes while mass is conserved? Inspect the spatial mean and
    structure factor. [Pathwise mass test](../tests/test_stochastic/test_fourth_order_equations.py)
    and [finite-time Gaussian law](exact_results.md).

    ??? note "Stated limits"
        **Derivation:** The conserved mean is unforced. The linearised model has an exact modal law.

        **Measurement:** Track mean and modal power on the discretised box.

        **Diagnostic:** Nonlinear droplets do not establish a nucleation rate.

</div>

## Fluid dynamics

<div class="grid cards gallery-runnable" markdown>

-   ![Band-forced vorticity and its radial energy spectrum](images/gallery/two_dimensional_turbulence.png)

    **[Two-dimensional forced turbulence](examples/two_dimensional_turbulence.ipynb)**

    <span class="gallery-status">Implemented · v0.5.0</span> · Standard

    Does injection balance dissipation at the chosen width? Track energy,
    enstrophy and Itô budget residuals.
    [Budget diagnostic](../tests/test_stochastic/test_stochastic_vorticity.py).

    ??? note "Stated limits"
        **Derivation:** The forced spectrum determines the injection rates.

        **Measurement:** Report energy and enstrophy on the discrete grid.

        **Diagnostic:** Stationary bias is specific to the tested step and regime.

-   ![Gradient kick arrows and two-channel covariance including the cross term](images/gallery/vector_burgers_gradient.png)

    **[Curl-free vector Burgers forcing](examples/vector_burgers_gradient.ipynb)**

    <span class="gallery-status">Implemented · v0.5.0</span> · Standard

    Does a single potential driver keep the kick in the gradient subspace? [Frozen scalar-gradient and channel-covariance tests](../tests/test_stochastic/test_vector_burgers.py).

    ??? note "Stated limits"
        **Derivation:** Taking the gradient gives a rank-one covariance at the selected Fourier mode.

        **Measurement:** Report the numerical curl and estimate both channel powers and their cross term.

        **Diagnostic:** The arrows show one kick, not long-run curl statistics.

-   ![Chart of wave theories by relative depth and steepness, with Stokes, cnoidal and linear regions below the highest steady wave](images/gallery/water_wave_theories.png)

    **[Choosing a water-wave theory](examples/water_wave_theories.ipynb)**

    <span class="gallery-status">Implemented · v0.7.0</span> · Standard

    Which theory suits a wave, and how often does noise push it past a height limit? [Frozen wave helper checks](../tests/test_water_waves.py).

    ??? note "Stated limits"
        **Derivation:** The chart uses closed formulas. The starting wave is an exact solution.

        **Measurement:** Count paths with a wave above two named limits.

        **Diagnostic:** The counts describe the model equation, not breaking probabilities.

</div>

## Pattern formation

<div class="grid cards gallery-runnable" markdown>

-   ![Roll snapshots and mean square amplitude across the onset sweep](images/gallery/swift_hohenberg_onset.png)

    **[Swift–Hohenberg onset](examples/swift_hohenberg_onset.ipynb)**

    <span class="gallery-status">Implemented · v0.5.0</span> · Quick

    Which modes are preferentially excited near onset? Inspect the radial
    structure factor and critical shell.
    [Exact linear modal law](../tests/test_stochastic/test_fourth_order_equations.py).

    ??? note "Stated limits"
        **Derivation:** The stable linear equation has an exact stationary modal covariance.

        **Measurement:** Compare modal power with that covariance.

        **Diagnostic:** A roll image does not locate a nonlinear transition.

-   ![Gray–Scott kick covariance including its cross term and two species fields](images/gallery/gray_scott_covariance.png)

    **[Gray–Scott](examples/gray_scott_covariance.ipynb)**

    <span class="gallery-status">Implemented · v0.6.0</span> · Standard

    What does correlated forcing inject? Compare kick variances and the
    signed cross-covariance. [Frozen covariance test and refinement diagnostic](../tests/test_stochastic/test_reaction_diffusion_system.py).
    [Contributor install](contributing.md).

    ??? note "Stated limits"
        **Derivation:** Integrate each entry of the channel covariance with its own pair of decay rates.

        **Measurement:** The three small-ensemble estimates illustrate the modal law.

        **Diagnostic:** The fields illustrate one case. Additive forcing does not preserve nonnegativity and nothing is clipped.

-   ![Brusselator growth rates and sampled powers with the discrete target](images/gallery/brusselator_modes.png)

    **[Brusselator](examples/brusselator_modes.ipynb)**

    <span class="gallery-status">Implemented · v0.6.0</span> · Standard

    Which modes grow near onset? Compare linear growth and stationary
    powers. [Frozen modal and discrete Lyapunov tests](../tests/test_stochastic/test_brusselator.py).
    [Contributor install](contributing.md).

    ??? note "Stated limits"
        **Derivation:** Growth comes from the reaction–diffusion Jacobian. Stationary power uses the discrete Lyapunov equation.

        **Measurement:** A small linearised ensemble illustrates the scheme-exact covariance.

        **Diagnostic:** The nonlinear pattern and the small-noise ladder do not resolve a nonlinear correction.

</div>

## Interfaces

<div class="grid cards gallery-runnable" markdown>

-   ![Log-log Kuramoto–Sivashinsky interface-width growth and width versus domain size](images/gallery/ks_roughening.png)

    **[Kuramoto–Sivashinsky roughening](examples/ks_roughening.ipynb)**

    <span class="gallery-status">Implemented · v0.5.0</span> · Long

    How does forcing change the mean and height fluctuations? Compare
    mean paths and interface roughness.
    [Linear height and mean-mode tests](../tests/test_stochastic/test_kuramoto_sivashinsky.py).

    ??? note "Stated limits"
        **Derivation:** The linear height field has an Ornstein–Uhlenbeck modal law.

        **Measurement:** Check the linear modes and sample the height roughness.

        **Diagnostic:** A finite-grid roughening fit is not a universality claim.

-   ![Separated time and space refinement errors for centred height and velocity](images/gallery/cole_hopf_controls.png)

    **[Cole–Hopf controls](examples/cole_hopf_controls.ipynb)**

    <span class="gallery-status">Implemented · v0.5.0</span> · Standard

    How do positive heat, centred height and conservative Burgers velocity correspond? [Frozen exact heat and smooth-refinement tests](../tests/test_stochastic/test_cole_hopf.py).

    ??? note "Stated limits"
        **Derivation:** The log of a positive heat solution and its derivative give the two controls.

        **Measurement:** Refine time and space separately against the smooth closed form.

        **Diagnostic:** Stochastic checks 3–4 in [#178](https://github.com/GVourvachakis/exponax-spde/issues/178) passed for smooth noise at fixed grid. Three-way comparisons make no continuum or white-noise claim.

</div>

## Reaction–diffusion

<div class="grid cards gallery-runnable" markdown>

-   ![Initial and forced Fisher–Kolmogorov–Petrovsky–Piskunov front profiles](images/gallery/fisher_kpp_front.png)

    **[Fisher–Kolmogorov–Petrovsky–Piskunov](examples/fisher_kpp_front.ipynb)**

    <span class="gallery-status">Implemented · v0.6.0</span> · Quick

    Which deterministic limit does the preset reproduce? Compare the
    noise-free state and a replayed kick. [Frozen parity and supplied-increment tests](../tests/test_stochastic/test_reaction_diffusion_system.py).
    [Contributor install](contributing.md).

    ??? note "Stated limits"
        **Derivation:** Replay adds the supplied convolution to the stock step.

        **Measurement:** Show one bitwise zero-noise comparison and one replay discrepancy.

        **Diagnostic:** The deterministic minimal front speed is context, not a claim about the forced periodic fronts.
        Additive noise can seed negative excursions that blow up in finite time.

</div>

## Planned demonstrations

<div class="grid cards gallery-planned" markdown>

-   **Stochastic complex amplitude**

    <span class="gallery-status">Preset implemented · v0.6.1</span>

    The [complex amplitude preset](steppers/reaction.md#complex-ginzburglandau-amplitude) shipped in [#189](https://github.com/GVourvachakis/exponax-spde/issues/189).
    See the [Oregonator reduction](reductions.md#oregonator-hopf) and
    [amplitude-noise projection](reductions.md#amplitude-noise).
    [Nearby control: exact complex Ornstein–Uhlenbeck power](../tests/test_stochastic/test_complex_advection_diffusion.py)
    covers a scalar mode, not the amplitude solver.

-   **Free-slip Rayleigh–Bénard convection**

    <span class="gallery-status">Stepper implemented · v0.7.0</span>

    The [free-slip stepper](steppers/nonlinear.md#rayleigh-benard) shipped in
    [#191](https://github.com/GVourvachakis/exponax-spde/issues/191). A demonstration follows the
    heat-flux and shear diagnostics in [#262](https://github.com/GVourvachakis/exponax-spde/issues/262).
    See the [Rayleigh–Bénard reduction](reductions.md#rayleigh-benard-rolls).
    [Nearby control: bounded transforms against SciPy](../tests/test_stochastic/test_bounded.py)
    covers the basis, not convection or heat transport.

</div>
