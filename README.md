<p align="center"><img src="docs/imgs/logo_exponax_spde.svg" alt="exponax-spde logo" width="240"></p>

# exponax-spde

Stochastic PDE steppers, ensembles and diagnostics for [exponax](https://fkoehler.site/exponax/).
Steppers accept JAX keys and compose with `jit`, `vmap` and `grad`.

[Documentation](https://gvourvachakis.github.io/exponax-spde/) · [Capability matrix](https://gvourvachakis.github.io/exponax-spde/capabilities/) · [Validation evidence](https://gvourvachakis.github.io/exponax-spde/validation_summary/)

## Install

```bash
pip install exponax-spde
```

To try unreleased changes, install from GitHub:

```bash
pip install --force-reinstall 'exponax-spde @ git+https://github.com/GVourvachakis/exponax-spde'
```

## Quickstart

```python
import jax
import exponax as ex
import exponax_spde as spde

step = spde.StochasticAllenCahn(1, 1.0, 64, 5e-4, sigma=0.1, noise_alpha=1.5)
initial = ex.ic.GaussianRandomField(1, powerlaw_exponent=3.0)(64, key=jax.random.key(0))
rollout = jax.jit(spde.stochastic_rollout(step, 200, include_init=True))
trajectory = rollout(initial, jax.random.key(1))  # shape (201, 1, 64)

spectrum = jax.jit(spde.stochastic_structure_factor(step, 200, 16))
power = spectrum(initial, jax.random.key(2))
```

| Equation | Domains | Noise |
| --- | --- | --- |
| Diffusion, Cahn–Hilliard, Swift–Hohenberg | Periodic, reflected, bounded | Additive |
| Allen–Cahn | Periodic, reflected, bounded | Additive and periodic multiplicative |
| Advection–diffusion | Periodic | Additive with complex propagation |
| Scalar Burgers, KS height and conservative KS | Periodic, reflected | Additive |
| Vector Burgers | Periodic | Additive potential forcing |
| Navier–Stokes vorticity and Kolmogorov flow | Periodic | Additive with no mean forcing |

Bounded steppers support Neumann and Dirichlet grids. See the
[capability matrix](https://gvourvachakis.github.io/exponax-spde/capabilities/) for dimensional, parity and scheme limits.

## Notebooks

- [Quickstart](examples/quickstart.ipynb) covers four stepper families with keyed rollouts.
- [Cahn–Hilliard nucleation](examples/cahn_hilliard_cook_nucleation.ipynb) compares white and mode-selective forcing.
- [Two-dimensional turbulence](examples/two_dimensional_turbulence.ipynb) checks stationary balances and plots the vorticity spectrum.
- [Swift–Hohenberg onset](examples/swift_hohenberg_onset.ipynb) shows noise-rounded onset.
- [KS roughening](examples/ks_roughening.ipynb) estimates growth and late-time roughness exponents.
- [Allen–Cahn validation](validation/validate_stochastic_allen_cahn.ipynb) compares paths, moments and convergence with analytical predictions.

![Four Cahn–Hilliard concentration snapshots under white noise](docs/imgs/nucleation_white.webp)

Cahn–Hilliard nucleation with white noise on the paper preset at h = 5 × 10⁻⁷.

![Cahn–Hilliard concentration under three single-mode forces with nodal lines](docs/imgs/nucleation_single_modes.webp)

Single-mode forcing on the paper grid at h = 2 × 10⁻⁶. The dashed lines show each forcing mode’s nodes.

![A vorticity field beside its radial kinetic energy spectrum](docs/imgs/turbulence_spectrum.webp)

Band-forced vorticity and its shell-energy spectrum after nonlinear redistribution.

See the [bibliographic references](https://gvourvachakis.github.io/exponax-spde/references/),
[software concept DOI](https://doi.org/10.5281/zenodo.24628654), and [MIT licence](LICENSE.txt).
