# Stochastic partial differential equation map

This map groups stochastic partial differential equations (SPDEs) by the
questions their reductions help answer. Point at a block for its equation
and status. Click it to open its page. Click an arrow for the assumptions
in the [reduction register](reductions.md). An arrow does not add a claim.

**Legend.** Gold marks implemented steppers and verified controls,
blue marks reference material and green marks planned models.
Dashed outlines mark models without a stepper. Solid arrows are theorems
or exact identities. Dashed arrows are formal approximations or modelling
practice.

## Pattern formation and convection

```mermaid
flowchart TD
    accTitle: Pattern formation and convection
    accDescr: The model and link tables below give the same links.

    rb["Rayleigh–Bénard"]:::implemented
    swift["Swift–Hohenberg"]:::implemented
    rolls["Newell–Whitehead–Segel"]:::implemented
    gl["Real Ginzburg–Landau"]:::implemented
    swift sh1d@-->|1| gl
    swift shrolls@-.->|2| rolls
    rb rbrolls@-.->|3| rolls
    rb convection@-.->|4| swift
```

## Reaction–diffusion

```mermaid
flowchart TD
    accTitle: Reaction–diffusion
    accDescr: The model and link tables below give the same links.

    oregonator["Oregonator"]:::implemented
    cgl["Complex Ginzburg–Landau"]:::implemented
    brusselator["Brusselator"]:::implemented
    amplitudes["Brusselator amplitude equations"]:::reference
    oregonator hopf@-.->|5| cgl
    brusselator bramp@-.->|6| amplitudes
    oregonator covariance@-.->|9| cgl
```

## Heat, interfaces and velocity

```mermaid
flowchart TD
    accTitle: Heat, interfaces and velocity
    accDescr: The model and link tables below give the same links.

    heat["Multiplicative stochastic heat"]:::implemented
    kpz["Kardar–Parisi–Zhang"]:::implemented
    burgers["Burgers"]:::implemented
    ks["Kuramoto–Sivashinsky"]:::implemented
    heat coleheat@-->|7| kpz
    kpz coleburgers@-->|7| burgers
    ks crossover@-.->|8| kpz
```

## Waves and rotating flow

```mermaid
flowchart TD
    accTitle: Waves and rotating flow
    accDescr: The model and link tables below give the same links.

    bkg["Boussinesq–<br/>Klein–Gordon"]:::planned
    cb["Coupled<br/>Boussinesq"]:::planned
    weak["Weakly nonlinear<br/>two-layer system"]:::planned
    full["Fully nonlinear<br/>two-layer system"]:::reference
    ost["Ostrovsky"]:::implemented
    kdv["Korteweg–de Vries"]:::implemented
    bbm["Benjamin–Bona–Mahony"]:::implemented
    wave["Wave equation"]:::implemented
    qg["β-plane flow"]:::implemented
    ns["Navier–Stokes<br/>vorticity"]:::implemented
    ost ostkdv@-->|10| kdv
    bkg bkgost@-->|11| ost
    cb cbost@-.->|12| ost
    weak rotateost@-.->|13| ost
    kdv kdvbbm@<-->|14| bbm
    bkg bkgwave@-->|15| wave
    qg qgns@-->|16| ns
    wave ~~~ qg
```

## Model and link list

Equations show the drift. The stepper pages give the noise.

| Model | Drift equation | Status |
| --- | --- | --- |
| [Rayleigh–Bénard](steppers/nonlinear.md#rayleigh-benard){data-model="rb"} | $\partial_t\omega=\Pr\Delta\omega+\Pr\mathrm{Ra}\,\theta_x-J(\psi,\omega)$<br>$\partial_t\theta=\Delta\theta+\psi_x-J(\psi,\theta)$ | Since v0.7.0 (unreleased) |
| [Swift–Hohenberg](steppers/reaction.md#swifthohenberg){data-model="swift"} | $\partial_tu=ru-(k_c+\Delta)^2u+P(u)$ | Since v0.4.0 |
| [Newell–Whitehead–Segel](steppers/reaction.md#newellwhiteheadsegel-roll-amplitude){data-model="rolls"} | $\partial_tA=\mu A+4\bigl(\partial_X-\tfrac i2\partial_Y^2\bigr)^2A-g\lvert A\rvert^2A$ | Since v0.6.1 |
| [Real Ginzburg–Landau](steppers/reaction.md#real-ginzburglandau-amplitude){data-model="gl"} | $\partial_tA=\mu A+D\Delta A-g\lvert A\rvert^2A$ | Since v0.6.1 |
| [Oregonator](steppers/reaction.md#oregonator){data-model="oregonator"} | $\partial_tu=D_u\Delta u+\epsilon^{-1}\bigl[u-u^2-(fv+\phi)\tfrac{u-q}{u+q}\bigr]$<br>$\partial_tv=D_v\Delta v+u-v$ | Since v0.6.1 |
| [Complex Ginzburg–Landau](steppers/reaction.md#complex-ginzburglandau-amplitude){data-model="cgl"} | $\partial_tA=\mu A+(1+i\alpha)\Delta A-g(1+i\beta)\lvert A\rvert^2A$ | Since v0.6.1 |
| [Brusselator](steppers/reaction.md#brusselator){data-model="brusselator"} | $\partial_tu=D_u\Delta u+a-(b+1)u+u^2v$<br>$\partial_tv=D_v\Delta v+bu-u^2v$ | Since v0.6.0 |
| [Brusselator amplitude equations](reductions.md#brusselator-amplitudes){data-model="amplitudes"} | In the cited papers | Reference only |
| [Multiplicative stochastic heat](exact_results.md#multiplicative-heat-flow-with-a-spatially-constant-factor){data-model="heat"} | $dZ=\nu\Delta Z\,dt+\gamma Z\,dW$ | Verified control since v0.5.0 |
| [Kardar–Parisi–Zhang](steppers/nonlinear.md#ks-height){data-model="kpz"} | $\partial_tH=\nu\Delta H+\nu\bigl(\lvert\nabla H\rvert^2-\overline{\lvert\nabla H\rvert^2}\bigr)$ | Verified control since v0.5.0 |
| [Burgers](steppers/nonlinear.md#burgers){data-model="burgers"} | $\partial_tu=\nu u_{xx}-\tfrac b2(u^2)_x$ | Since v0.3.0 |
| [Kuramoto–Sivashinsky](steppers/nonlinear.md#ks-height){data-model="ks"} | $\partial_tu=-\psi_1\Delta u-\psi_2\sum_j\partial_j^4u-\tfrac b2\bigl(\lvert\nabla u\rvert^2-\overline{\lvert\nabla u\rvert^2}\bigr)$ | Since v0.2.0 |
| [Boussinesq–Klein–Gordon](https://github.com/GVourvachakis/exponax-spde/issues/254){data-model="bkg"} | $(1-\varepsilon\partial_x^2)\,\partial_t^2u-u_{xx}=\varepsilon\bigl[\tfrac12(u^2)_{xx}-\gamma u\bigr]$ | Planned for v0.9.0 |
| [Coupled Boussinesq](https://github.com/GVourvachakis/exponax-spde/issues/254){data-model="cb"} | In the issue | Planned for v0.9.0 |
| [Weakly nonlinear rotating two-layer system](https://github.com/GVourvachakis/exponax-spde/issues/255){data-model="weak"} | In the issue | Planned for v0.9.0 |
| [Ostrovsky](steppers/nonlinear.md#ostrovsky){data-model="ost"} | $\partial_tA=-\tfrac\alpha2(A^2)_x-\beta A_{xxx}+\gamma\partial_x^{-1}A$ | Since v0.7.0 (unreleased) |
| [Korteweg–de Vries](steppers/nonlinear.md#kortewegde-vries){data-model="kdv"} | $\partial_tu=-\tfrac{b_1}2(u^2)_x-a_3u_{xxx}$ | Since v0.7.0 (unreleased) |
| [Benjamin–Bona–Mahony](steppers/nonlinear.md#benjamin-bona-mahony){data-model="bbm"} | $(1-g\partial_x^2)\,\partial_tu=-au_x-\tfrac b2(u^2)_x$ | Since v0.7.0 (unreleased) |
| [Wave equation](steppers/linear.md#stochastic-wave-and-kleingordon-equations){data-model="wave"} | $\partial_t^2u=c^2u_{xx}-m^2u$ | Since v0.7.0 (unreleased) |
| [β-plane flow](steppers/nonlinear.md#beta-plane-quasi-geostrophic){data-model="qg"} | $\partial_tq=-bJ(\psi,q)-\beta\psi_x-rq+\nu\Delta q$ | Since v0.7.0 (unreleased) |
| [Navier–Stokes vorticity](steppers/nonlinear.md#navierstokes-vorticity){data-model="ns"} | $\partial_t\omega=\nu\Delta\omega-\mu\omega-b\,v\cdot\nabla\omega$ | Since v0.4.0 |
| [Fully nonlinear rotating two-layer system](reductions.md#rotating-two-layer-ostrovsky){data-model="full"} | In the cited papers | Reference only |

| Arrow | Reduction | Kind | Assumptions |
| --- | --- | --- | --- |
| 1 | Swift–Hohenberg → real Ginzburg–Landau | Theorem | [One-dimensional theorem](reductions.md#swift-hohenberg-1d){data-reduction-edge="sh1d"} |
| 2 | Swift–Hohenberg → Newell–Whitehead–Segel | Formal | [Two-dimensional rolls](reductions.md#swift-hohenberg-rolls){data-reduction-edge="shrolls"} |
| 3 | Rayleigh–Bénard → Newell–Whitehead–Segel | Formal | [Convection rolls](reductions.md#rayleigh-benard-rolls){data-reduction-edge="rbrolls"} |
| 4 | Rayleigh–Bénard → Swift–Hohenberg | Modelling practice | [Convection model](reductions.md#convection-model){data-reduction-edge="convection"} |
| 5 | Oregonator → complex Ginzburg–Landau | Formal | [Hopf reduction](reductions.md#oregonator-hopf){data-reduction-edge="hopf"} |
| 6 | Brusselator → amplitude equations | Formal | [Turing and Hopf amplitudes](reductions.md#brusselator-amplitudes){data-reduction-edge="bramp"} |
| 7 | Multiplicative heat → Kardar–Parisi–Zhang | Exact | [Heat to height](reductions.md#cole-hopf){data-reduction-edge="coleheat"} |
| 7 | Kardar–Parisi–Zhang → Burgers | Exact | [Height to velocity](reductions.md#cole-hopf){data-reduction-edge="coleburgers"} |
| 8 | Kuramoto–Sivashinsky → Kardar–Parisi–Zhang | Formal | [Large-scale conjecture](reductions.md#roughening-crossover){data-reduction-edge="crossover"} |
| 9 | Oregonator noise → complex Ginzburg–Landau noise | Formal | [Scaling and projection](reductions.md#amplitude-noise){data-reduction-edge="covariance"} |
| 10 | Ostrovsky → Korteweg–de Vries | Exact | [Zero rotation](reductions.md#ostrovsky-kdv){data-reduction-edge="ostkdv"} |
| 11 | Boussinesq–Klein–Gordon → two Ostrovsky equations | Theorem | [Counterpropagating waves](reductions.md#bkg-ostrovsky){data-reduction-edge="bkgost"} |
| 12 | Coupled Boussinesq → Ostrovsky | Formal | [Multiple scales](reductions.md#coupled-boussinesq-ostrovsky){data-reduction-edge="cbost"} |
| 13 | Weakly nonlinear two-layer → Ostrovsky | Formal | [Long one-way waves](reductions.md#rotating-two-layer-ostrovsky){data-reduction-edge="rotateost"} |
| 14 | Korteweg–de Vries ↔ Benjamin–Bona–Mahony | Theorem | [Long-wave estimate](reductions.md#kdv-bbm){data-reduction-edge="kdvbbm"} |
| 15 | Boussinesq–Klein–Gordon → wave equation | Exact | [Zero amplitude](reductions.md#bkg-wave){data-reduction-edge="bkgwave"} |
| 16 | β-plane flow → Navier–Stokes vorticity | Exact | [Zero β](reductions.md#beta-plane-navier-stokes){data-reduction-edge="qgns"} |
