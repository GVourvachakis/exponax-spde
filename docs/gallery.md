---
tags:
  - Numerical methods
  - Phase fields
  - Fluid dynamics
  - Pattern formation
  - Interfaces
  - Reaction–diffusion
---

# Demonstration gallery

New in 0.6.0 (unreleased). Each card identifies the version that provides its
stepper. The runtime class describes the full preset's execution budget.

<div class="grid cards" markdown>

-   ![Terminal diffusion fields and a curl-free vector Burgers field](images/gallery/quickstart.png)

    **[Quickstart](examples/quickstart.ipynb)**

    <span class="gallery-status">Implemented · v0.5.0</span> · Quick · Numerical methods

    How does an ensemble represent one additive model? Observe the saved
    state shape and fixed-key replay. [Coupled replay test](../tests/test_stochastic/test_contracts.py).

    ??? note "Stated limits"
        **Derivation:** The zero-noise limit is the stock deterministic step.

        **Measurement:** Ensemble shape and replay are checked on fixed keys.

        **Diagnostic:** Example fields illustrate the interface, not a continuum limit.

-   ![One-dimensional stationary spectrum and its exact reference](images/gallery/validate_stochastic_allen_cahn.png)

    **[Allen–Cahn validation](validation/validate_stochastic_allen_cahn.ipynb)**

    <span class="gallery-status">Implemented · v0.5.0</span> · Long · Phase fields

    Do temporal and invariant laws match independent predictions? Compare
    modal variance and paired strong root-mean-square error.
    [Frozen validation evidence](validation_evidence.csv).

    ??? note "Stated limits"
        **Derivation:** The linear convolution gives exact modal variances.

        **Measurement:** Registered comparisons give finite-grid confidence intervals.

        **Diagnostic:** Coarsening images are not continuum-rate estimates.

-   ![Four snapshots of white-noise nucleation on the square](images/gallery/cahn_hilliard_cook_nucleation.png)

    **[Cahn–Hilliard–Cook nucleation](examples/cahn_hilliard_cook_nucleation.ipynb)**

    <span class="gallery-status">Implemented · v0.5.0</span> · Long · Phase fields

    What changes while mass is conserved? Inspect the spatial mean and
    structure factor. [Pathwise mass test](../tests/test_stochastic/test_fourth_order_equations.py)
    and [finite-time Gaussian law](exact_results.md).

    ??? note "Stated limits"
        **Derivation:** The conserved mean is unforced. The linearised model has an exact modal law.

        **Measurement:** Track mean and modal power on the discretised box.

        **Diagnostic:** Nonlinear droplets do not establish a nucleation rate.

-   ![Band-forced vorticity and its radial energy spectrum](images/gallery/two_dimensional_turbulence.png)

    **[Two-dimensional forced turbulence](examples/two_dimensional_turbulence.ipynb)**

    <span class="gallery-status">Implemented · v0.5.0</span> · Standard · Fluid dynamics

    Does injection balance dissipation at the chosen width? Track energy,
    enstrophy and Itô budget residuals.
    [Budget diagnostic](../tests/test_stochastic/test_stochastic_vorticity.py).

    ??? note "Stated limits"
        **Derivation:** The forced spectrum determines the injection rates.

        **Measurement:** Report energy and enstrophy on the discrete grid.

        **Diagnostic:** Stationary bias is specific to the tested step and regime.

-   ![Roll snapshots and mean square amplitude across the onset sweep](images/gallery/swift_hohenberg_onset.png)

    **[Swift–Hohenberg onset](examples/swift_hohenberg_onset.ipynb)**

    <span class="gallery-status">Implemented · v0.5.0</span> · Quick · Pattern formation

    Which modes are preferentially excited near onset? Inspect the radial
    structure factor and critical shell.
    [Exact linear modal law](../tests/test_stochastic/test_fourth_order_equations.py).

    ??? note "Stated limits"
        **Derivation:** The stable linear equation has an exact stationary modal covariance.

        **Measurement:** Compare modal power with that covariance.

        **Diagnostic:** A roll image does not locate a nonlinear transition.

-   ![Log-log Kuramoto–Sivashinsky interface-width growth and width versus domain size](images/gallery/ks_roughening.png)

    **[Kuramoto–Sivashinsky roughening](examples/ks_roughening.ipynb)**

    <span class="gallery-status">Implemented · v0.5.0</span> · Long · Interfaces

    How does forcing change the mean and height fluctuations? Compare
    mean paths and interface roughness.
    [Linear height and mean-mode tests](../tests/test_stochastic/test_kuramoto_sivashinsky.py).

    ??? note "Stated limits"
        **Derivation:** The linear height field has an Ornstein–Uhlenbeck modal law.

        **Measurement:** Check the linear modes and sample the height roughness.

        **Diagnostic:** A finite-grid roughening fit is not a universality claim.

-   ![Three diffusion-mode means and variances with ensemble error bars](images/gallery/exact_diffusion.png)

    **[Exact diffusion](examples/exact_diffusion.ipynb)**

    <span class="gallery-status">Implemented · v0.5.0</span> · Quick · Numerical methods

    Which moments can be predicted mode by mode? Measure mean decay
    and modal variance. [Frozen convolution and coupled diffusion tests](../tests/test_stochastic/test_contracts.py).

    ??? note "Stated limits"
        **Derivation:** The exact convolution gives mean decay and finite-time and stationary variances.

        **Measurement:** Show small ensembles with two standard errors.

        **Diagnostic:** Error bars illustrate the laws, not a simultaneous gate.

-   ![Gray–Scott kick covariance including its cross term and two species fields](images/gallery/gray_scott_covariance.png)

    **[Gray–Scott](examples/gray_scott_covariance.ipynb)**

    <span class="gallery-status gallery-status-unreleased">New in 0.6.0 (unreleased)</span> · Standard · Pattern formation

    What does correlated forcing inject? Compare kick variances and the
    signed cross-covariance. [Frozen covariance test and refinement diagnostic](../tests/test_stochastic/test_reaction_diffusion_system.py).
    [Contributor install](contributing.md).

    ??? note "Stated limits"
        **Derivation:** Integrate each entry of the channel covariance with its own pair of decay rates.

        **Measurement:** The three small-ensemble estimates illustrate the modal law.

        **Diagnostic:** The fields illustrate one case. Additive forcing does not preserve nonnegativity and nothing is clipped.

-   ![Initial and forced Fisher–Kolmogorov–Petrovsky–Piskunov front profiles](images/gallery/fisher_kpp_front.png)

    **[Fisher–Kolmogorov–Petrovsky–Piskunov](examples/fisher_kpp_front.ipynb)**

    <span class="gallery-status gallery-status-unreleased">New in 0.6.0 (unreleased)</span> · Quick · Reaction–diffusion

    Which deterministic limit does the preset reproduce? Compare the
    noise-free state and a replayed kick. [Frozen parity and supplied-increment tests](../tests/test_stochastic/test_reaction_diffusion_system.py).
    [Contributor install](contributing.md).

    ??? note "Stated limits"
        **Derivation:** Replay adds the supplied convolution to the stock step.

        **Measurement:** Show one bitwise zero-noise comparison and one replay discrepancy.

        **Diagnostic:** The deterministic minimal front speed is context, not a claim about the forced periodic fronts.
        Additive noise can seed negative excursions that blow up in finite time.

-   ![Brusselator growth rates and sampled powers with the discrete target](images/gallery/brusselator_modes.png)

    **[Brusselator](examples/brusselator_modes.ipynb)**

    <span class="gallery-status gallery-status-unreleased">New in 0.6.0 (unreleased)</span> · Standard · Pattern formation

    Which modes grow near onset? Compare linear growth and stationary
    powers. [Frozen modal and discrete Lyapunov tests](../tests/test_stochastic/test_brusselator.py).
    [Contributor install](contributing.md).

    ??? note "Stated limits"
        **Derivation:** Growth comes from the reaction–diffusion Jacobian. Stationary power uses the discrete Lyapunov equation.

        **Measurement:** A small linearised ensemble illustrates the scheme-exact covariance.

        **Diagnostic:** The nonlinear pattern and the small-noise ladder do not resolve a nonlinear correction.

</div>
