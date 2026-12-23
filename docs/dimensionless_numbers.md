# Dimensionless numbers

Choose reference scales before comparing runs. Report the physical
parameters, domain and boundary conditions as well as the ratios.

## Fluids and heat transport

Take length $H$ and speed $U$ (give the convention used to measure it).
Use $H$ equal to the full layer depth for convection. Let $\nu$ be
kinematic viscosity, $\chi$ thermal diffusivity, $\rho$ density, $\beta$
thermal expansion, $g$ gravity and $\Delta T>0$ the lower-minus-upper
temperature difference.

| Number | Definition | Geometry or convention |
| --- | --- | --- |
| Reynolds | $\mathrm{Re}=UH/\nu$ | In a periodic forced flow, give the length used for $H$ instead of assuming it is the box width. |
| Péclet | $\mathrm{Pe}=UH/\chi$ | For heat, $\mathrm{Pe}=\mathrm{Re}\,\mathrm{Pr}$. Use the transported scalar's diffusivity for other tracers. |
| Prandtl | $\mathrm{Pr}=\nu/\chi$ | Ratio of momentum to thermal diffusivity. |
| Rayleigh | $\mathrm{Ra}=g\beta\Delta T H^3/(\nu\chi)$ | Horizontal Boussinesq layer heated from below, with the wall conditions stated. |
| Nusselt | $\text{Nu}=\langle wT-\chi\partial_zT\rangle/(\chi\Delta T/H)$ | Upward heat flux relative to conduction, with vertical velocity $w$ and horizontal and steady-time averaging specified. |
| Marangoni | $\mathrm{Ma}=-\gamma_T\Delta T H/(\rho\nu\chi)$ | For a flat liquid free surface with surface-tension derivative $\gamma_T=d\gamma/dT$. Heat transfer and surface conditions also matter. |

Bénard–Marangoni flow is planned for [Later](https://github.com/GVourvachakis/exponax-spde/milestone/3),
tracked in [#193](https://github.com/GVourvachakis/exponax-spde/issues/193).
[Pearson (1958)](https://doi.org/10.1017/S0022112058000616)

## Rotating flow

Let $\beta$ be the meridional vorticity gradient and $\varepsilon$ the
energy input per unit area. Use RMS speed $U$.

| Quantity | Definition | Convention |
| --- | --- | --- |
| Zonostrophy index | $R_\beta=\beta^{1/10}U^{1/2}/(\sqrt{2}\,\varepsilon^{1/5})$ | Drag estimate $U=(\varepsilon/r)^{1/2}$. |
| Rhines wavenumber | $k_R=(\beta/(2U))^{1/2}$ | Angular wavenumber. |
| Deformation parameter | $FL^2$ | $F$ is inverse squared Rossby deformation radius, with $L$ the box side. |

[β-plane convention](steppers/nonlinear.md#jet-diagnostic).

## Reaction–diffusion

On a domain with reference length $L_0$, state which species sets the
reference diffusivity $D$. With reaction time $\tau_R$, the diffusive
Damköhler number is $L_0^2/(D\tau_R)$. For two species report the
diffusivity ratio in a named order, for example $D_u/D_v$.

In the periodic [Brusselator preset](steppers/reaction.md#brusselator),
the homogeneous equilibrium is $(a,b/a)$ and loses temporal stability
at the Hopf value $b_H=1+a^2$. For positive diffusivities $D_u,D_v$
an isolated Turing onset has $b_T=(1+a\sqrt{D_u/D_v})^2$ and
$k_T^2=a/\sqrt{D_uD_v}$, provided $b_T<b_H$. These are continuous-wavenumber
thresholds. A finite periodic box only admits its own Fourier modes.
[Prigogine & Lefever (1968)](https://doi.org/10.1063/1.1668896)

## Pattern formation

For a control parameter $p$ increasing through a nonzero critical
value $p_c$, use $\varepsilon=(p-p_c)/p_c$. For Rayleigh–Bénard flow,
$p$ is $\mathrm{Ra}$. In the laterally unbounded, nonrotating layer
with fixed-temperature plates, wavenumbers below are in units of
inverse depth.

| Velocity boundaries | Critical Rayleigh number | Critical wavenumber |
| --- | ---: | ---: |
| Two free-slip plates | $27\pi^4/4$ | $\pi/\sqrt{2}$ |
| Two rigid no-slip plates | Approximately 1707.76 | Approximately 3.116 |

For the rigid-plate values, see [Reid & Harris (1958)](https://doi.org/10.1063/1.1705871).

[StochasticRayleighBenard](steppers/nonlinear.md#rayleigh-benard)
uses two free-slip, fixed-temperature plates. Its finite-box neutral
curve is $\mathrm{Ra}_c=(k_x^2+n^2\pi^2)^3/k_x^2$ for the discrete
positive resolved horizontal wavenumbers below Nyquist and vertical
sine indices $n\ge1$.
[Pellew & Southwell (1940)](https://doi.org/10.1098/rspa.1940.0092) ·
[Rayleigh–Bénard reduction](reductions.md#rayleigh-benard-rolls)

## Noise strength

For a periodic volume $V$, divide the undamped one-mode kick size over
reference time $t_0$ by the reference coefficient $U\sqrt V$ of a field
of size $U$. In the orthonormal convention this gives
$\sigma\sqrt{q_k t_0}/(U\sqrt V)$. Name the reference mode and spectrum.
Do not compare raw Fourier kicks across grids without converting their
[normalisation](noise_model.md). Near onset, use the
[amplitude-noise scaling](reductions.md#amplitude-noise) only under its
stated assumptions.
