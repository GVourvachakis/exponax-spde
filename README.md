<p align="center"><img src="docs/imgs/logo_exponax_spde.svg" alt="exponax-spde logo" width="300"></p>

<h4 align="center">Stochastic PDE steppers, ensembles and diagnostics built on top of <a href="https://github.com/Ceyron/exponax">Exponax</a>.</h4>

<p align="center">
  <a href="https://pypi.org/project/exponax-spde/"><img src="https://img.shields.io/pypi/v/exponax-spde" alt="PyPI"></a>
  <a href="https://pypi.org/project/exponax-spde/"><img src="https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2FGVourvachakis%2Fexponax-spde%2Fmain%2Fpyproject.toml" alt="Python"></a>
  <a href="https://github.com/GVourvachakis/exponax-spde/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/GVourvachakis/exponax-spde/ci.yml?branch=main&amp;label=tests" alt="Tests"></a>
  <a href="https://app.codecov.io/gh/GVourvachakis/exponax-spde"><img src="https://img.shields.io/codecov/c/github/GVourvachakis/exponax-spde/main?label=coverage" alt="Coverage"></a>
  <a href="https://gvourvachakis.github.io/exponax-spde/"><img src="https://img.shields.io/github/actions/workflow/status/GVourvachakis/exponax-spde/docs.yml?branch=main&amp;label=docs" alt="Docs"></a>
  <a href="https://www.bestpractices.dev/projects/17335"><img src="https://img.shields.io/cii/level/17335?label=best%20practices" alt="OpenSSF Best Practices"></a>
  <a href="https://doi.org/10.5281/zenodo.24628654"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24628654-blue" alt="DOI"></a>
</p>

<p align="center">
  <a href="#installation">Installation</a> • <a href="#quickstart">Quickstart</a> • <a href="#equations">Equations</a> • <a href="#notebooks">Notebooks</a> • <a href="#documentation">Documentation</a> • <a href="CHANGELOG.md">Changelog</a> • <a href="#citation">Citation</a>
</p>

<p align="center"><img src="docs/imgs/nucleation_white.webp" alt="Four Cahn–Hilliard concentration snapshots under white noise" width="660"></p>

<p align="center">White-noise Cahn–Hilliard nucleation on the 512 × 512 paper grid, at h = 5 × 10⁻⁷ and σ = 0.05.</p>

## Installation

Install the 0.5.0 release from PyPI. It supports Python 3.12–3.14.

```bash
pip install exponax-spde
```

To try unreleased changes, install from GitHub:

```bash
pip install 'exponax-spde @ git+https://github.com/GVourvachakis/exponax-spde'
```

Add `--force-reinstall --no-deps` only to refresh an earlier install of the same development version.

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

## What's new in 0.5.0

- Directional Fourier forcing on unreflected periodic grids, and opt-in
  physical-L² norm taming for periodic additive Allen–Cahn ETDRK1.
- Experimental higher-order schemes for selected smooth-noise problems.
  The [scheme guide](https://gvourvachakis.github.io/exponax-spde/schemes/)
  distinguishes verified limits from fixed-grid diagnostics.
- Experimental [multilevel Monte Carlo, dyadic Allen–Cahn rollouts and
  additive wrapping](https://gvourvachakis.github.io/exponax-spde/experimental/)
  of stock periodic scalar linear and polynomial steppers.

## Equations

| Equation | Domains | Noise |
| --- | --- | --- |
| Diffusion, Cahn–Hilliard, Swift–Hohenberg | Periodic, reflected, bounded | Additive |
| Allen–Cahn | Periodic, reflected, bounded | Additive and periodic multiplicative |
| Advection–diffusion | Periodic | Additive with complex propagation |
| Scalar Burgers, Kuramoto–Sivashinsky height and conservative Kuramoto–Sivashinsky | Periodic, reflected | Additive |
| Vector Burgers | Periodic | Additive potential forcing |
| Navier–Stokes vorticity and Kolmogorov flow | Periodic | Additive with no mean forcing |

Bounded steppers support Neumann and Dirichlet grids. See the
[capability matrix](https://gvourvachakis.github.io/exponax-spde/capabilities/) for dimensional, parity and scheme limits.

## Notebooks

- [Quickstart](examples/quickstart.ipynb) covers four stepper families with keyed rollouts.
- [Cahn–Hilliard nucleation](examples/cahn_hilliard_cook_nucleation.ipynb) compares white and mode-selective forcing.
- [Two-dimensional turbulence](examples/two_dimensional_turbulence.ipynb) checks stationary balances and plots the vorticity spectrum.
- [Swift–Hohenberg onset](examples/swift_hohenberg_onset.ipynb) shows noise-rounded onset.
- [Kuramoto–Sivashinsky roughening](examples/ks_roughening.ipynb) estimates growth and late-time roughness exponents.
- [Allen–Cahn validation](validation/validate_stochastic_allen_cahn.ipynb) compares paths, moments and convergence with analytical predictions.

![Cahn–Hilliard concentration under three single-mode forces with nodal lines](docs/imgs/nucleation_single_modes.webp)

Single-mode Cahn–Hilliard forcing on the 512 × 512 paper grid at h = 2 × 10⁻⁶ and σ = 5. The dashed lines show the nodes of modes (10, 10), (15, 15) and (18, 17).

![A vorticity field beside its radial kinetic energy spectrum](docs/imgs/turbulence_spectrum.webp)

Band-forced vorticity on a 64 × 64 grid at T = 20, with h = 0.005 and forcing in shells 7–9. The shell-energy spectrum averages eight terminal fields.

## Documentation

- [Documentation site](https://gvourvachakis.github.io/exponax-spde/) and [steppers](https://gvourvachakis.github.io/exponax-spde/steppers/)
- [Noise model](https://gvourvachakis.github.io/exponax-spde/noise_model/) and [capability matrix](https://gvourvachakis.github.io/exponax-spde/capabilities/)
- [Validation summary](https://gvourvachakis.github.io/exponax-spde/validation_summary/) and [migration guide](https://gvourvachakis.github.io/exponax-spde/migration-0.3/)
- [CHANGELOG](CHANGELOG.md)

## Contributing and support

Report bugs and request features in [GitHub Issues](https://github.com/GVourvachakis/exponax-spde/issues).
See the [contribution guide](CONTRIBUTING.md) to submit changes and the
[security policy](SECURITY.md) to report vulnerabilities privately.

## Citation

```bibtex
@misc{vourvachakis2026exponaxspde,
author = {Vourvachakis, Georgios},
doi = {10.5281/zenodo.24628654},
month = {11},
title = {exponax-spde},
url = {https://github.com/GVourvachakis/exponax-spde},
year = {2026}
}
```

Please also cite exponax.

```bibtex
@article{koehler2024apebench,
  title={Apebench: A benchmark for autoregressive neural emulators of pdes},
  author={Koehler, Felix and Niedermayr, Simon and Westermann, R{\"u}diger and Thuerey, Nils},
  journal={Advances in Neural Information Processing Systems},
  volume={37},
  pages={120252--120310},
  year={2024}
}
```

## License

[MIT](LICENSE.txt).
