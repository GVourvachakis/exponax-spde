# Reductions and model correspondences

A reduction specifies which scales and observables two models can share.
**[T]** means theorem, **[F]** formal approximation, **[S]** standard modelling
practice and **[R]** recommendation. A theorem about a continuum equation is
not itself a test of a time stepper.

## Near onset

| Reduction | Tag | Hypotheses and noise interpretation | Milestone | Verification link |
| --- | --- | --- | --- | --- |
| <span id="swift-hohenberg-1d"></span>Swift–Hohenberg → real Ginzburg–Landau amplitude | [T] | One-dimensional periodic domain of size $O(\varepsilon^{-1})$, admissible modulated data, growth of order $\varepsilon^2$ and real additive forcing of order $\varepsilon^{3/2}$. The envelope is complex with real coefficients and complex white forcing. The covariance has the paper’s short-range or white scaling. | Planned envelope preset [#187][187], [v0.6.0][060]. Planned coupled ladder [#190][190], [v0.6.1][061]. | [Blömker, Hairer & Pavliotis (2005)](https://doi.org/10.1007/s00220-005-1368-8), Theorem 1.1 and equation (1.5). |
| <span id="swift-hohenberg-rolls"></span>Swift–Hohenberg → Newell–Whitehead–Segel rolls | [F] | Two-dimensional, near onset and slowly modulated about one roll direction. The deterministic reduction has different longitudinal and transverse scales. No stochastic rate is implied. | Planned [#187][187], [v0.6.0][060]. | [Cross & Newell (1984)](https://doi.org/10.1016/0167-2789(84)90181-7). |
| <span id="rayleigh-benard-rolls"></span>Rayleigh–Bénard → Newell–Whitehead–Segel rolls | [F] | Weak, near-onset rolls in a nonrotating heated layer. The deterministic coefficients depend on the velocity boundaries. Stochastic forcing requires a separate projection. | Planned [#191][191], [v0.7.0][070]. | [Cross (1980)](https://doi.org/10.1063/1.863198). |
| <span id="convection-model"></span>Swift–Hohenberg as a model of Rayleigh–Bénard | [S] | Finite-wavenumber instability and fluctuations near onset. A scalar pattern model does not resolve fluid velocity or measure heat flux. | Swift–Hohenberg available in v0.5.0. Planned fluid model [#191][191], [v0.7.0][070]. | [Swift & Hohenberg (1977)](https://doi.org/10.1103/PhysRevA.15.319). |
| <span id="oregonator-hopf"></span>Oregonator → stochastic complex Ginzburg–Landau | [F] | Belousov–Zhabotinsky kinetics near a nondegenerate supercritical Hopf bifurcation, with one critical conjugate pair. The deterministic envelope is established by formal reduction. The noise projection is a separate formal step. | Planned [#189][189] and [#190][190], [v0.6.1][061]. | [Ipsen, Hynne & Sørensen (1997)](https://arxiv.org/abs/chao-dyn/9711004) for the deterministic reduction. |
| <span id="brusselator-amplitudes"></span>Brusselator → Turing and Hopf amplitude equations | [F] | Weak modulation near stationary finite-wavenumber or oscillatory homogeneous onset. When both are critical, the amplitudes can couple. The deterministic expansion does not turn the additive linear-noise law into a nonlinear prediction. | Preset [#97][97], [v0.6.0][060]. No amplitude gate. | [Diffusive Brusselator analysis](https://doi.org/10.1002/zamm.201900111) and [preset linear checks](steppers/reaction.md#brusselator). |

The first theorem bounds the coupled $L^p$ norm of the space–time supremum
error in **the original field** by $C_{p,\kappa}\varepsilon^{3/2-\kappa}$
on $0\leq \varepsilon^2 t\leq T_0$, for $p\geq1$ and $\kappa>0$.
The carrier and envelope together must satisfy the periodic boundary
condition. This is not a temporal order in the numerical step size.

## Transformations and scaling

| Reduction | Tag | Hypotheses and noise interpretation | Milestone | Verification link |
| --- | --- | --- | --- | --- |
| <span id="cole-hopf"></span>Burgers, Kardar–Parisi–Zhang and multiplicative stochastic heat via Cole–Hopf | [T] | For a positive heat field with spatially smooth forcing, the logarithm and its spatial derivative give exact continuum identities with the Itô drift correction. In one dimension with space–time white noise, the height equation requires renormalisation. Nonlinear spatial projection need not commute with the transform. | Exact controls v0.5.0. Planned smooth three-way test and small-grid oracle [#178][178], [v0.6.0][060]. | [Bertini & Giacomin (1997)](https://doi.org/10.1007/s002200050044), [Hairer (2013)](https://doi.org/10.4007/annals.2013.178.2.4) and [package controls](exact_results.md). |
| <span id="roughening-crossover"></span>Kuramoto–Sivashinsky → Kardar–Parisi–Zhang at large scales | [R] | Treat the universality-class claim as a conjecture for the regime under study. Crossover can mask asymptotics. A fit at one resolution is diagnostic. | Roughening demonstration v0.5.0. | [Cuerno & Lauritsen (1995)](https://doi.org/10.1103/PhysRevE.52.4853), [Nicoli, Vivo & Cuerno (2012)](https://arxiv.org/abs/1203.2540) and the [demonstration](examples/ks_roughening.ipynb). |
| <span id="amplitude-noise"></span>Noise scaling and intensity in an amplitude equation | [F] | For diffusive slow variables and white forcing, $\sigma=\mu^{1-d/4}\tilde\sigma$. If $e^\dagger$ is the adjoint critical vector, $\Gamma=(e^\dagger)^\mathrm{H} Qe^\dagger$ for channel covariance $Q$. | Planned [#190][190], [v0.6.1][061]. | [One-dimensional scaling in Blömker, Hairer & Pavliotis (2005)](https://doi.org/10.1007/s00220-005-1368-8). The slow-scale calculation and projection below are formal. |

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

## Using a reduction as a check

Make a reduction a gate only if its hypotheses, independent reference,
resolution, normalisation and verdict are pre-registered. Otherwise call
it a diagnostic. Check the [planned block-linear gates in #189][189] and
[planned free-slip onset gate in #191][191] separately from envelope fits.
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
