# Getting started

![exponax-spde logo](imgs/logo_exponax_spde.svg){ width="440" }

Build and verify stochastic PDE simulations with JAX. exponax-spde adds Gaussian forcing to [exponax](https://fkoehler.site/exponax/) spectral steppers and supplies keyed rollouts, coupled paths and diagnostics for periodic and bounded domains.

<div class="grid cards" markdown>

- **[Tutorials](gallery.md)**

    Run the demonstrations in the gallery.

- **[How-to](jit_steppers.md)**

    Compile a stepper and use it in a rollout.

- **[Reference](steppers/index.md)**

    Find stepper parameters and supported noise.

- **[Explanation](spde_map.md)**

    Compare equations, reductions and their limits.

</div>

## New in 0.8.0 (unreleased)

[Multilevel Monte Carlo](multilevel.md) moves to the core API, with a fitted bias estimate, an interval that includes it, and checks that refuse unreliable levels. Experimental: [split steps](steppers/reaction.md#stiff-reaction-splitting) for the stiff Oregonator and a [sampler](experimental.md#preconditioned-invariant-measure-sampler) for invariant measures.

## Install

Install the 0.7.0 release from PyPI. It supports Python 3.12–3.14.

```bash
pip install exponax-spde
```

## Quickstart

```python
import jax
import jax.numpy as jnp
import exponax_spde as spde

step = spde.StochasticDiffusion(1, 1.0, 64, 0.01, sigma=0.1)
initial = jnp.zeros((1, 64))
run = jax.jit(spde.stochastic_rollout(step, 100, include_init=True))
trajectory = run(initial, jax.random.key(0))
```

The [quickstart notebook](examples/quickstart.ipynb) adds ensembles, spectra and coupled increments.

## Explore the examples

<div class="grid cards notebook-gallery" markdown>

- [![Four snapshots of white-noise nucleation](imgs/nucleation_white.webp)](examples/cahn_hilliard_cook_nucleation.ipynb)

    [White-noise nucleation](examples/cahn_hilliard_cook_nucleation.ipynb)

    512 × 512 paper grid, h = 5 × 10⁻⁷ (`PAPER_STEP=True`), σ = 0.05.

- [![Three droplet patterns and their cosine nodal lines](imgs/nucleation_single_modes.webp)](examples/cahn_hilliard_cook_nucleation.ipynb#single-mode-forcing-and-nodal-domains)

    [Single-mode forcing](examples/cahn_hilliard_cook_nucleation.ipynb#single-mode-forcing-and-nodal-domains)

    Modes (10, 10), (15, 15) and (18, 17) on the paper grid, h = 2 × 10⁻⁶, σ = 5.

- [![Vorticity field and radial kinetic-energy spectrum](imgs/turbulence_spectrum.webp)](examples/two_dimensional_turbulence.ipynb)

    [Band-forced turbulence](examples/two_dimensional_turbulence.ipynb)

    64 × 64 grid, forcing shells 7–9, h = 0.005, T = 20. The spectrum averages eight terminal fields.

</div>

## Choose a model

| Family | Models | Domains | Noise |
| --- | --- | --- | --- |
| [Linear](steppers/linear.md) | Diffusion, advection–diffusion, waves | Periodic, reflected or bounded | Additive |
| [Nonlinear](steppers/nonlinear.md) | Burgers, Kuramoto–Sivashinsky, vorticity | Periodic or reflected | Additive |
| [Long waves, rotation and convection](steppers/nonlinear.md#kortewegde-vries) (0.7.0) | Korteweg–de Vries, Benjamin–Bona–Mahony, Ostrovsky, β-plane flow, Rayleigh–Bénard | Periodic, or free-slip plates for convection | Additive |
| [Reaction](steppers/reaction.md) | Allen–Cahn, Cahn–Hilliard, Swift–Hohenberg | Periodic, reflected or bounded | Additive, plus periodic multiplicative Allen–Cahn |
| [Multi-field reaction–diffusion](steppers/reaction.md#multi-field-reactiondiffusion) | Coupled fields, Gray–Scott and Brusselator | Periodic | Independent or correlated additive |

See the [capabilities](capabilities.md) for model-specific limits and the
[validation summary](validation_summary.md) for independently checked laws.

!!! note "Cite"
    <!-- citation-from-cff -->

    [Citation metadata](../CITATION.cff)
