# Stochastic partial differential equation map

This map groups stochastic partial differential equations (SPDEs) by the
questions their reductions help answer. Every numbered edge points to
the [reduction register](reductions.md) for its assumptions, status and
verification. An arrow does not add a claim.

**Legend.** Gold marks implemented steppers and verified controls,
blue marks reference material and green marks planned models. The words **implemented**, **planned** and **reference only**
distinguish software from mathematical descriptions.

## Pattern formation and convection

```mermaid
flowchart TD
    accTitle: Pattern formation and convection
    accDescr: Every edge is numbered. The model and link list gives the same references.

    swift["Swift–Hohenberg<br/>v0.5.0 implemented"]:::stable
    gl["Real Ginzburg–Landau<br/>v0.6.1 implemented"]:::stable
    rolls["Newell–Whitehead–Segel<br/>v0.6.1 implemented"]:::stable
    rb["Free-slip Rayleigh–Bénard<br/>v0.7.0 implemented<br/>(unreleased)"]:::stable
    swift sh1d@-->|1| gl
    swift shrolls@-->|2| rolls
    rb rbrolls@-->|3| rolls
    rb convection@-.->|4| swift

    classDef stable fill:#f9e3a9,color:#171a1f,stroke:#795400
    classDef six fill:#c9e6f4,color:#171a1f,stroke:#1e587a
    classDef seven fill:#cce9d5,color:#171a1f,stroke:#2c6543
```

## Reaction–diffusion

```mermaid
flowchart TD
    accTitle: Reaction–diffusion
    accDescr: Every edge is numbered. The model and link list gives the same references.

    oregonator["Oregonator<br/>v0.6.1 implemented"]:::stable
    cgl["Stochastic complex Ginzburg–Landau<br/>v0.6.1 implemented"]:::stable
    brusselator["Brusselator<br/>implemented in v0.6.0"]:::stable
    brusselator_amp["Brusselator amplitude equations<br/>v0.6.0 reference only"]:::six
    oregonator hopf@-->|5| cgl
    brusselator bramp@-->|6| brusselator_amp
    oregonator covariance@-.->|9| cgl

    classDef stable fill:#f9e3a9,color:#171a1f,stroke:#795400
    classDef six fill:#c9e6f4,color:#171a1f,stroke:#1e587a
    classDef seven fill:#cce9d5,color:#171a1f,stroke:#2c6543
```

## Heat, interfaces and velocity

```mermaid
flowchart TD
    accTitle: Heat, interfaces and velocity
    accDescr: Every edge is numbered. The model and link list gives the same references.

    heat["Multiplicative heat, mean mode control<br/>v0.5.0 verified reference"]:::stable
    height["Kardar–Parisi–Zhang height configuration<br/>v0.5.0 implemented"]:::stable
    burgers["Conservative Burgers<br/>v0.5.0 implemented"]:::stable
    ks["Kuramoto–Sivashinsky<br/>v0.5.0 implemented"]:::stable
    heat coleheat@-->|7| height
    height coleburgers@-->|7| burgers
    ks crossover@-.->|8| height

    classDef stable fill:#f9e3a9,color:#171a1f,stroke:#795400
    classDef six fill:#c9e6f4,color:#171a1f,stroke:#1e587a
    classDef seven fill:#cce9d5,color:#171a1f,stroke:#2c6543
```

## Waves and rotating flow

```mermaid
---
config:
  flowchart:
    nodeSpacing: 24
---
flowchart TD
    accTitle: Waves and rotating flow
    accDescr: Every edge is numbered. The model and link list gives the same references.

    kdv["Korteweg–de Vries<br/>v0.7.0 implemented<br/>(unreleased)"]:::stable
    linearwave["Linear wave equation<br/>v0.7.0 implemented<br/>(unreleased)"]:::stable
    qgbeta["β-plane flow<br/>v0.7.0 implemented<br/>(unreleased)"]:::stable
    ost["Ostrovsky<br/>v0.7.0 planned"]:::seven
    bbm["Benjamin–Bona–Mahony<br/>v0.7.0 implemented<br/>(unreleased)"]:::stable
    bkg["Boussinesq–<br/>Klein–Gordon<br/>v0.9.0 planned"]:::seven
    cb["Coupled Boussinesq<br/>v0.9.0 planned"]:::seven
    wl["Weakly nonlinear<br/>rotating two-layer system<br/>v0.9.0 planned"]:::seven
    fl["Fully nonlinear<br/>rotating two-layer system<br/>reference only"]:::six
    ost ostkdv@-->|10| kdv
    bkg bkgost@-->|11| ost
    cb cbost@-.->|12| ost
    wl rotateost@-.->|13| ost
    kdv kdvbbm@-->|14| bbm
    linearwave ~~~ qgbeta ~~~ fl

    classDef stable fill:#f9e3a9,color:#171a1f,stroke:#795400
    classDef six fill:#c9e6f4,color:#171a1f,stroke:#1e587a
    classDef seven fill:#cce9d5,color:#171a1f,stroke:#2c6543
```

## Model and link list

1. Swift–Hohenberg (implemented v0.5.0) links to the real Ginzburg–Landau
   envelope (implemented in [v0.6.1][061], [#187][187]).
   [One-dimensional theorem](reductions.md#swift-hohenberg-1d){data-reduction-edge="sh1d"}
2. Swift–Hohenberg also links to the Newell–Whitehead–Segel roll envelope
   (implemented in [v0.6.1][061], [#187][187]).
   [Two-dimensional roll reduction](reductions.md#swift-hohenberg-rolls){data-reduction-edge="shrolls"}
3. Free-slip Rayleigh–Bénard ([planned #191][191], [v0.7.0][070]) links to
   the same roll equation.
   [Convection roll reduction](reductions.md#rayleigh-benard-rolls){data-reduction-edge="rbrolls"}
4. Rayleigh–Bénard and Swift–Hohenberg also share a modelling correspondence.
   [Convection approximation](reductions.md#convection-model){data-reduction-edge="convection"}
5. Oregonator (implemented in [v0.6.1][061], [#190][190]) links to the
   stochastic complex Ginzburg–Landau equation ([#189][189]).
   [Hopf reduction](reductions.md#oregonator-hopf){data-reduction-edge="hopf"}
6. The Brusselator is implemented in [v0.6.0][060].
   Its amplitude equations are reference only.
   [Brusselator amplitude equations](reductions.md#brusselator-amplitudes){data-reduction-edge="bramp"}
7. The v0.5.0 mean-mode multiplicative heat control, configured
   Kardar–Parisi–Zhang height and conservative Burgers are linked by
   [the heat-to-height identity](reductions.md#cole-hopf){data-reduction-edge="coleheat"}
   and [the height-to-velocity identity](reductions.md#cole-hopf){data-reduction-edge="coleburgers"}.
   [#178][178] verified fixed-grid heat-chain moments and smooth-noise
   heat refinement in [v0.6.0][060]. Height and velocity comparisons
   are diagnostic.
8. Kuramoto–Sivashinsky (implemented v0.5.0) links to the height model
   through the [large-scale conjecture](reductions.md#roughening-crossover){data-reduction-edge="crossover"}.
9. The [#190][190] Oregonator diagnostic also illustrates
   the [formal scaling and covariance projection](reductions.md#amplitude-noise){data-reduction-edge="covariance"}.

10. Planned [Ostrovsky][251] reduces to [KdV](steppers/nonlinear.md#kortewegde-vries)
    at zero rotation. KdV, the [linear wave equation](steppers/linear.md#stochastic-wave-and-kleingordon-equations)
    and [β-plane flow](steppers/nonlinear.md#beta-plane-quasi-geostrophic)
    are implemented in v0.7.0 (unreleased).
    [Zero-rotation identity](reductions.md#ostrovsky-kdv){data-reduction-edge="ostkdv"}
11. Planned [Boussinesq–Klein–Gordon][254] gives two counterpropagating
    [Ostrovsky waves](reductions.md#bkg-ostrovsky){data-reduction-edge="bkgost"}.
12. The planned [coupled Boussinesq][254] system has
    [Ostrovsky-type models](reductions.md#coupled-boussinesq-ostrovsky){data-reduction-edge="cbost"}.
13. The planned [weakly nonlinear two-layer system][255] has an
    [Ostrovsky expansion](reductions.md#rotating-two-layer-ostrovsky){data-reduction-edge="rotateost"}.
    The fully nonlinear parent is reference only.
14. [KdV and Benjamin–Bona–Mahony](reductions.md#kdv-bbm){data-reduction-edge="kdvbbm"}
    agree under a deterministic long-wave estimate. [BBM][252] is implemented in v0.7.0 (unreleased).

[178]: https://github.com/GVourvachakis/exponax-spde/issues/178
[187]: https://github.com/GVourvachakis/exponax-spde/issues/187
[189]: https://github.com/GVourvachakis/exponax-spde/issues/189
[190]: https://github.com/GVourvachakis/exponax-spde/issues/190
[191]: https://github.com/GVourvachakis/exponax-spde/issues/191
[060]: https://github.com/GVourvachakis/exponax-spde/milestone/6
[061]: https://github.com/GVourvachakis/exponax-spde/milestone/10
[070]: https://github.com/GVourvachakis/exponax-spde/milestone/8
[251]: https://github.com/GVourvachakis/exponax-spde/issues/251
[252]: https://github.com/GVourvachakis/exponax-spde/issues/252
[254]: https://github.com/GVourvachakis/exponax-spde/issues/254
[255]: https://github.com/GVourvachakis/exponax-spde/issues/255
