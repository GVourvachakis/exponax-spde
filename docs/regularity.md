# Regularity and renormalisation

A stable linear mode can have a known Gaussian law even when the
nonlinear continuum equation is not defined by ordinary multiplication.
This distinction matters when increasing the spatial resolution.

## Stationary linear convolutions

Write the dissipative order as $2m$ and the real linear eigenvalue as
$\lambda_k\sim-c|k|^{2m}$ at high wavenumber, with $c>0$. Use the
[Matérn convention](noise_model.md#noise-spectra) of the package, in which
the variance weight $q_k$ decays like $|k|^{-2\alpha}$ and $\alpha=0$
means spatially white noise. For a stable mode driven with amplitude
$\sigma$, stationary power in the orthonormal basis is
$\sigma^2 q_k/(2|\lambda_k|)$. Treat an undamped mean separately
rather than assigning it a stationary variance.
[Da Prato & Zabczyk (2014), chapter 5](https://doi.org/10.1017/CBO9781107295513)

A dyadic shell at radius $2^j$ contains on the order of $2^{jd}$ modes.
Summing their variances gives shell power of order
$2^{j(d-2m-2\alpha)}$. Gaussian bounds on the shell supremum cost at most
a logarithmic factor and yield spatial Hölder–Besov regularity
$C^{m+\alpha-d/2-\kappa}$ for every $\kappa>0$, not the endpoint at
$\kappa=0$. Negative exponents describe distributions.

| Stable high-frequency operator | Spatially white additive forcing | Conservative derivative of white noise |
| --- | --- | --- |
| Second-order reaction–diffusion | $C^{1-d/2-\kappa}$ | $C^{-d/2-\kappa}$ |
| Swift–Hohenberg; Cahn–Hilliard–Cook for conservative forcing | $C^{2-d/2-\kappa}$ | $C^{1-d/2-\kappa}$ |

A derivative in the forcing multiplies power by $|k|^2$, costing one
degree of spatial regularity. Add $\alpha$ to the exponents for Matérn
forcing with that high-frequency decay. These are linear statements.

## Finite grids and continuum limits

**Finite lattice.** On a fixed periodic grid, the point variance $c_N$
of the retained stationary Gaussian field is the sum of its modal
powers divided by the domain volume, counting both directions of
conjugate pairs. A Gaussian cubic contraction would replace $u^3$ by
$u^3-3c_N\,u$. With white forcing and second-order dissipation in two
dimensions, the modal sum grows logarithmically in the cut-off.
The package currently implements no counterterms. A lattice diagnostic
and opt-in Wick drift are planned in
[#188](https://github.com/GVourvachakis/exponax-spde/issues/188)
for [v0.6.1](https://github.com/GVourvachakis/exponax-spde/milestone/10).

**Nonlinear continuum.** Da Prato and Debussche construct the
renormalised two-dimensional stochastic quantisation equation by
splitting off the Gaussian part and using Wick powers. Hairer's
regularity structures treat the singular three-dimensional
$\Phi^4$ equation with further renormalisation. The one-dimensional
Kardar–Parisi–Zhang equation with space–time white noise likewise
requires renormalisation. See the [Cole–Hopf row](reductions.md#cole-hopf).
An unrenormalised finite-grid run is not evidence for any of these
limits.
[Da Prato & Debussche (2003)](https://doi.org/10.1214/aop/1068646370) ·
[Hairer (2014)](https://doi.org/10.1007/s00222-014-0505-4) ·
[Hairer (2013)](https://doi.org/10.4007/annals.2013.178.2.4)

**[T]** Under diffusive power counting, stochastic Burgers with conservative noise is critical in $d=2$ and supercritical in $d\ge3$, while the proved weak-coupling Gaussian fluctuation limit does not give a classical solution of the unscaled equation. [Cannizzaro, Gubinelli & Toninelli (2024)](https://doi.org/10.1007/s00220-024-04966-z)
