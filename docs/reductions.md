# Reductions and model correspondences

A reduction specifies which scales and observables two models can share.
**[T]** means theorem, **[F]** formal approximation, **[S]** standard modelling
practice and **[R]** recommendation. A continuum theorem alone does not test a stepper.

## Near onset

| Reduction | Tag | Hypotheses and noise interpretation | Milestone | Verification link |
| --- | --- | --- | --- | --- |
| <span id="swift-hohenberg-1d"></span>Swift–Hohenberg → real Ginzburg–Landau amplitude | [T] | Periodic 1-D domain $[-L/\varepsilon,L/\varepsilon]$, admissible modulated data and $O(\varepsilon^2)$ growth. Assumptions 7.3–7.4 require a bounded, globally Lipschitz spatial spectrum and an $O(\varepsilon)$ approximation of the square roots of its modal powers. Space–time white noise qualifies. | [Coupled ladder results](steppers/reaction.md#one-dimensional-coupled-amplitude-study), [#190][190], [v0.6.1][061]. | [Blömker, Hairer & Pavliotis (2005)](https://doi.org/10.1007/s00220-005-1368-8). Revised Theorem 1.1, (1.5), Definition 3.4. ArXiv v1 uses 1.2, (1.3), 3.2. |
| <span id="swift-hohenberg-rolls"></span>Swift–Hohenberg → Newell–Whitehead–Segel rolls | [F] | Deterministic near-onset modulation along one roll direction, with distinct longitudinal and transverse scales. | [Roll preset](steppers/reaction.md#newellwhiteheadsegel-roll-amplitude) implemented in [v0.6.1][061] ([#187][187]). | [Newell & Whitehead (1969)](https://doi.org/10.1017/S0022112069000176), [Segel (1969)](https://doi.org/10.1017/S0022112069000127) and [Cross & Hohenberg (1993)](https://doi.org/10.1103/RevModPhys.65.851). |
| <span id="rayleigh-benard-rolls"></span>Rayleigh–Bénard → Newell–Whitehead–Segel rolls | [F] | Weak, near-onset rolls in a nonrotating heated layer. The deterministic coefficients depend on the velocity boundaries. Stochastic forcing requires a separate projection. | [Stepper](steppers/nonlinear.md#rayleigh-benard) in 0.7.0 (unreleased). | [Newell & Whitehead (1969)](https://doi.org/10.1017/S0022112069000176), [Segel (1969)](https://doi.org/10.1017/S0022112069000127) and [Cross (1980)](https://doi.org/10.1063/1.863198). |
| <span id="convection-model"></span>Swift–Hohenberg as a model of Rayleigh–Bénard | [S] | Finite-wavenumber instability and fluctuations near onset. A scalar pattern model does not resolve fluid velocity or measure heat flux. | Swift–Hohenberg available since v0.4.0. Fluid model in 0.7.0 (unreleased). | [Swift & Hohenberg (1977)](https://doi.org/10.1103/PhysRevA.15.319). |
| <span id="oregonator-hopf"></span>Oregonator → stochastic complex Ginzburg–Landau | [F] | Nondegenerate supercritical Hopf with one conjugate pair. Formal envelope and noise projection. [R] For rational kinetics in $d\ge2$, assume no white-noise renormalisation theorem. Use coloured forcing with positive spatial regularity. | Presets implemented, projection diagnostic [#190][190], [v0.6.1][061]. | [Ipsen, Hynne & Sørensen (1997)](https://doi.org/10.1142/S0218127497001217) ([free preprint](https://arxiv.org/abs/chao-dyn/9711004)), [Kuramoto (1984)](https://doi.org/10.1007/978-3-642-69689-3) and [Ipsen, Kramer & Sørensen (2000)](https://doi.org/10.1016/S0370-1573(00)00062-4). |
| <span id="brusselator-amplitudes"></span>Brusselator → Turing and Hopf amplitude equations | [F] | Weak modulation near stationary finite-wavenumber or oscillatory homogeneous onset. When both are critical, the amplitudes can couple. The deterministic expansion does not turn the additive linear-noise law into a nonlinear prediction. | Preset [#97][97], [v0.6.0][060]. No amplitude gate. | [De Wit, Lima, Dewel & Borckmans (1996)](https://doi.org/10.1103/PhysRevE.54.261) for coupled amplitudes, [Peña & Pérez-García (2001)](https://doi.org/10.1103/PhysRevE.64.056213) for Turing patterns, and [preset linear checks](steppers/reaction.md#brusselator). |

The slow envelope satisfies
$\partial_T a=4\partial_X^2a+\nu a-3|a|^2a+\sqrt{\hat q(1)}\,\eta$,
where $\eta$ is complex space–time white noise. The approximation is
$U(x,t)\approx2\varepsilon\operatorname{Re}(a(\varepsilon x,\varepsilon^2t)e^{ix})$.
The bound uses suitable joint realisations of the two noises. The
[ladder in #190][190] couples the corresponding Wiener modes.

The first theorem bounds the coupled $L^p$ norm of the space–time supremum
error in **the original field** by $C_{p,\kappa}\varepsilon^{3/2-\kappa}$
on $0\leq \varepsilon^2 t\leq T_0$, for $p\geq1$ and $\kappa>0$.
The carrier and envelope together must satisfy the periodic boundary
condition. This is not a temporal order in the numerical step size.

## Transformations and scaling

| Reduction | Tag | Hypotheses and noise interpretation | Milestone | Verification link |
| --- | --- | --- | --- | --- |
| <span id="cole-hopf"></span>Burgers, Kardar–Parisi–Zhang and multiplicative stochastic heat via Cole–Hopf | [T] | For a positive heat field with spatially smooth forcing, the logarithm and its spatial derivative give exact continuum identities with the Itô drift correction. In one dimension with space–time white noise, the height equation requires renormalisation. Nonlinear spatial projection need not commute with the transform. | Exact controls v0.5.0. In [v0.6.0][060], [#178][178] verified fixed-grid heat-chain moments and smooth-noise heat refinement. Height and velocity comparisons are diagnostic. | [Bertini & Giacomin (1997)](https://doi.org/10.1007/s002200050044), [Hairer (2013)](https://doi.org/10.4007/annals.2013.178.2.4) and [package controls](exact_results.md). |
| <span id="roughening-crossover"></span>Kuramoto–Sivashinsky → Kardar–Parisi–Zhang at large scales | [F] | Formal renormalisation-group argument, not a theorem. Numerical evidence concerns the deterministic equation in one dimension and the noisy equation in two dimensions. Crossover can mask asymptotics. Use only as a diagnostic. | Roughening demonstration v0.5.0. | [Yakhot (1981)](https://doi.org/10.1103/PhysRevA.24.642), [Sneppen et al. (1992)](https://doi.org/10.1103/PhysRevA.46.R7351), [Hayot, Jayaprakash & Josserand (1993)](https://doi.org/10.1103/PhysRevE.47.911), [Cuerno & Lauritsen (1995)](https://doi.org/10.1103/PhysRevE.52.4853), [Nicoli, Vivo & Cuerno (2010)](https://doi.org/10.1103/PhysRevE.82.045202) ([free copy](https://arxiv.org/abs/1203.2540)) and the [demonstration](examples/ks_roughening.ipynb). |
| <span id="amplitude-noise"></span>Noise scaling and intensity in an amplitude equation | [F] | For diffusive slow variables and white forcing, $\sigma=\mu^{1-d/4}\tilde\sigma$. If $e^\dagger$ is the adjoint critical vector normalised by $(e^\dagger)^\mathrm{H} e=1$, then $\Gamma=(e^\dagger)^\mathrm{H} Qe^\dagger$ for channel covariance $Q$. | Diagnostic [#190][190], [v0.6.1][061]. | [One-dimensional scaling in Blömker, Hairer & Pavliotis (2005)](https://doi.org/10.1007/s00220-005-1368-8). The slow-scale calculation and projection below are formal. |

For smooth spatial covariance $Q$ and positive heat field $Z$,
write $H=\log Z$. If the heat noise is $\gamma Z\,dW$, the height
noise is $\gamma\,dW$ and its Itô drift includes
$-\gamma^2 Q(x,x)/2$. The potential velocity is
$-2\nu\nabla H$. Spatially constant corrections disappear from that
velocity but not from the uncentred height.

For the last row, let the physical field scale as $\sqrt\mu$ with
$\mu>0$, and use
$X=\sqrt\mu\,x$ and $\tau=\mu t$. White forcing in the original coordinates
gains $\mu^{d/4+1/2}$ in the slow coordinates, while the time derivative
gains $\mu^{3/2}$. The projection identity follows by taking the variance
of $(e^\dagger)^\mathrm{H}\,dW$ with covariance $Q\,dt$. A real-noise
projection need not be circular before averaging the rapid Hopf phase.

## Waves and rotating flow

??? info "Wave and rotating-flow reductions"

    The published limits are deterministic. Their sources give no rule for transporting noise.
    The β-plane row also holds along noisy paths.

    | Reduction | Tag | Hypotheses | Milestone | Reference |
    | --- | --- | --- | --- | --- |
    | <span id="ostrovsky-kdv"></span>Ostrovsky → KdV | [T], exact special case | Set rotation to zero and fix the periodic mean in the integrated form. | Both implemented in [v0.7.0][070] (unreleased, [#251][251]). | [Grimshaw & Helfrich (2008), eq. 1](https://doi.org/10.1111/j.1467-9590.2008.00412.x). |
    | <span id="bkg-ostrovsky"></span>Boussinesq–Klein–Gordon → two Ostrovsky equations | [T] | Periodic $H^1$ displacement and velocity, zero mean initial velocity and global $H^s$ profiles, $s\ge10$. Theorem 2 gives the $H^1_{\rm per}$ estimate to $T_0/\varepsilon$, retaining the oscillating displacement mean and higher-order corrections. The sharper bound includes linearised Ostrovsky correctors. | Planned in [v0.9.0][090] ([#254][254]). | [Khusnutdinova, Moore & Pelinovsky (2014), Theorem 2](https://doi.org/10.1111/sapm.12034) and [numerical rates (2019)](https://doi.org/10.1111/sapm.12263). |
    | <span id="coupled-boussinesq-ostrovsky"></span>Coupled Boussinesq → Ostrovsky equations | [F] | Periodic weakly coupled strains. High contrast gives separate characteristic speeds, with four zero-mean directional profiles and evolving parent means. | Planned in [v0.9.0][090] ([#254][254]). | [Khusnutdinova & Tranter (2022)](https://doi.org/10.1063/5.0112982), multiple scales and numerical comparisons. |
    | <span id="rotating-two-layer-ostrovsky"></span>Rotating two-layer system → Ostrovsky | [F] | Weak, long unidirectional waves on an $f$-plane. The scalar equation describes mean-free deviations. | Weak parent planned in [v0.9.0][090] ([#255][255]); fully nonlinear parent reference only. | [Helfrich (2007), appendix](https://doi.org/10.1063/1.2472509) and [Nirunwiroj, Tseluiko & Khusnutdinova (2025), §3](https://doi.org/10.1017/jfm.2025.10811). |
    | <span id="kdv-bbm"></span>KdV ↔ Benjamin–Bona–Mahony | [T] | Common real-line data $\varepsilon g(\varepsilon^{1/2} x)$ with $g\in H^{k+5}$ and $k\ge0$. Deterministic estimates hold to $t=\varepsilon^{-3/2}$. | Both implemented in [v0.7.0][070] (unreleased). | [Bona, Pritchard & Scott (1983), Theorem 1](https://homepages.math.uic.edu/~bona/papers/1983-2.pdf); [Benjamin, Bona & Mahony (1972)](https://doi.org/10.1098/rsta.1972.0032). |
    | <span id="bkg-wave"></span>Boussinesq–Klein–Gordon → wave equation | [T], exact special case | Set $\varepsilon=0$. The limit has unit speed and zero mass. | Parent planned in [v0.9.0][090] ([#254][254]); wave stepper in [v0.7.0][070] (unreleased). | [Khusnutdinova, Moore & Pelinovsky (2014)](https://doi.org/10.1111/sapm.12034). |
    | <span id="beta-plane-navier-stokes"></span>β-plane flow → Navier–Stokes vorticity | [T], exact special case | Set $\beta=F=0$ and reverse the sign of the convection scale, since the steppers define the stream function with opposite signs. | Navier–Stokes since v0.4.0; β-plane in [v0.7.0][070] (unreleased). | [Path comparison](../tests/test_stochastic/test_quasi_geostrophic.py). |

    To explore the scalar comparisons in Nirunwiroj et al., supply their periodised,
    mean-adjusted initial data and coefficients to the deterministic KdV step for
    the nonrotating cases. The scalar Ostrovsky step addresses the
    rotating displacement deviations. Parent-system mean and shear reconstruction
    require the paper's separate formulas. The fully nonlinear parent is a
    reference because short-wave Kelvin–Helmholtz instability can dominate its
    high-resolution discretisation.

## Using a reduction as a check

Make a reduction a gate only if its hypotheses, independent reference,
resolution, normalisation and verdict are pre-registered. Otherwise call
it a diagnostic. Check the [verified block-linear gates in #189][189] and
[free-slip onset gate in #191][191] separately from envelope fits.
Use [dimensionless numbers](dimensionless_numbers.md) to record scales and
[regularity](regularity.md) to state which noise limit is being compared.

[97]: https://github.com/GVourvachakis/exponax-spde/issues/97
[178]: https://github.com/GVourvachakis/exponax-spde/issues/178
[187]: https://github.com/GVourvachakis/exponax-spde/issues/187
[189]: https://github.com/GVourvachakis/exponax-spde/issues/189
[190]: https://github.com/GVourvachakis/exponax-spde/issues/190
[191]: https://github.com/GVourvachakis/exponax-spde/issues/191
[060]: https://github.com/GVourvachakis/exponax-spde/milestone/6
[061]: https://github.com/GVourvachakis/exponax-spde/milestone/10
[070]: https://github.com/GVourvachakis/exponax-spde/milestone/8
[090]: https://github.com/GVourvachakis/exponax-spde/milestone/12
[251]: https://github.com/GVourvachakis/exponax-spde/issues/251
[252]: https://github.com/GVourvachakis/exponax-spde/issues/252
[254]: https://github.com/GVourvachakis/exponax-spde/issues/254
[255]: https://github.com/GVourvachakis/exponax-spde/issues/255
