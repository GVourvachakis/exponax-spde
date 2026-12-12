# Stochastic partial differential equation map

This map groups stochastic partial differential equations (SPDEs) by the
questions their reductions help answer. Every numbered edge points to
the [reduction register](reductions.md) for its assumptions, status and
verification. An arrow does not add a claim.

**Legend.** Gold marks released implementations and verified controls,
blue marks v0.6.0 reference material, violet marks v0.6.1 and green marks
v0.7.0. The words **implemented**, **planned** and **reference only**
distinguish software from mathematical descriptions.

```mermaid
flowchart TD
    accTitle: Model families and their reduction references
    accDescr: Every edge is numbered. The following text list gives the same links and version statuses.

    subgraph pattern["Pattern formation and convection"]
        swift["Swift–Hohenberg<br/>v0.5.0 implemented"]:::stable
        gl["Real Ginzburg–Landau<br/>v0.6.1 implemented"]:::sixone
        rolls["Newell–Whitehead–Segel<br/>v0.6.1 implemented"]:::sixone
        rb["Free-slip Rayleigh–Bénard<br/>v0.7.0 planned"]:::seven
        swift sh1d@-->|1| gl
        swift shrolls@-->|2| rolls
        rb rbrolls@-->|3| rolls
        rb convection@-.->|4| swift
    end

    subgraph chemistry["Reaction–diffusion"]
        oregonator["Oregonator<br/>v0.6.1 planned"]:::sixone
        cgl["Stochastic complex Ginzburg–Landau<br/>v0.6.1 implemented"]:::sixone
        brusselator["Brusselator<br/>implemented in v0.6.0"]:::stable
        brusselator_amp["Brusselator amplitude equations<br/>v0.6.0 reference only"]:::six
        oregonator hopf@-->|5| cgl
        brusselator bramp@-->|6| brusselator_amp
        oregonator covariance@-.->|9| cgl
    end

    subgraph interfaces["Heat, interfaces and velocity"]
        heat["Multiplicative heat, mean mode control<br/>v0.5.0 verified reference"]:::stable
        height["Kardar–Parisi–Zhang height configuration<br/>v0.5.0 implemented"]:::stable
        burgers["Conservative Burgers<br/>v0.5.0 implemented"]:::stable
        ks["Kuramoto–Sivashinsky<br/>v0.5.0 implemented"]:::stable
        heat coleheat@-->|7| height
        height coleburgers@-->|7| burgers
        ks crossover@-.->|8| height
    end

    classDef stable fill:#f9e3a9,color:#171a1f,stroke:#795400
    classDef six fill:#c9e6f4,color:#171a1f,stroke:#1e587a
    classDef sixone fill:#eadcf4,color:#171a1f,stroke:#653780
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
5. Oregonator ([planned #190][190]) links to the stochastic complex
   Ginzburg–Landau equation (implemented in [v0.6.1][061], [#189][189]).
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
9. The Oregonator ladder ([planned #190][190], [v0.6.1][061]) also tests
   the [formal scaling and covariance projection](reductions.md#amplitude-noise){data-reduction-edge="covariance"}.

[178]: https://github.com/GVourvachakis/exponax-spde/issues/178
[187]: https://github.com/GVourvachakis/exponax-spde/issues/187
[189]: https://github.com/GVourvachakis/exponax-spde/issues/189
[190]: https://github.com/GVourvachakis/exponax-spde/issues/190
[191]: https://github.com/GVourvachakis/exponax-spde/issues/191
[060]: https://github.com/GVourvachakis/exponax-spde/milestone/6
[061]: https://github.com/GVourvachakis/exponax-spde/milestone/10
[070]: https://github.com/GVourvachakis/exponax-spde/milestone/8
