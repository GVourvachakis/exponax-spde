<p align="center"><img src="https://raw.githubusercontent.com/GVourvachakis/exponax-spde/v0.5.0/docs/imgs/logo_exponax_spde.svg" alt="exponax-spde logo" width="300"></p>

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

<p align="center"><img src="https://raw.githubusercontent.com/GVourvachakis/exponax-spde/v0.5.0/docs/imgs/nucleation_white.webp" alt="Four Cahn–Hilliard concentration snapshots under white noise" width="660"></p>

<p align="center">White-noise Cahn–Hilliard nucleation on the 512 × 512 paper grid, at h = 5 × 10⁻⁷ and σ = 0.05.</p>

## Installation

Install the 0.7.0 release from PyPI. It supports Python 3.12–3.14.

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

## New in 0.7.0

- [Korteweg–de Vries](https://gvourvachakis.github.io/exponax-spde/steppers/nonlinear/#kortewegde-vries),
  [Benjamin–Bona–Mahony](https://gvourvachakis.github.io/exponax-spde/steppers/nonlinear/#benjamin-bona-mahony) and
  [Ostrovsky](https://gvourvachakis.github.io/exponax-spde/steppers/nonlinear/#ostrovsky) equations for long waves, and the
  [wave and Klein–Gordon](https://gvourvachakis.github.io/exponax-spde/steppers/linear/#stochastic-wave-and-kleingordon-equations) equations.
- [β-plane flow](https://gvourvachakis.github.io/exponax-spde/steppers/nonlinear/#beta-plane-quasi-geostrophic) and
  [Rayleigh–Bénard convection](https://gvourvachakis.github.io/exponax-spde/steppers/nonlinear/#rayleigh-benard) between free-slip plates.
- [Water-wave helpers](https://gvourvachakis.github.io/exponax-spde/water_waves/) with limiting heights and exact cnoidal waves,
  and a [tutorial on choosing a wave theory](https://gvourvachakis.github.io/exponax-spde/examples/water_wave_theories/).
- Corrected exponential Runge–Kutta weights for [dispersive modes](https://gvourvachakis.github.io/exponax-spde/deviations_from_exponax/).
- [Additive noise for stock linear steppers](https://gvourvachakis.github.io/exponax-spde/steppers/linear/#wrap-additive) and the
  [lattice counterterm](https://gvourvachakis.github.io/exponax-spde/steppers/reaction/#finite-lattice-wick-drifts) move to the
  core API. Their experimental names warn.
- Experimental [log-normal light](https://gvourvachakis.github.io/exponax-spde/steppers/reaction/#log-normal-illumination) for the Oregonator.

## New in 0.6.1

- Experimental [real Ginzburg–Landau](https://gvourvachakis.github.io/exponax-spde/steppers/reaction/#real-ginzburglandau-amplitude)
  and [complex Ginzburg–Landau](https://gvourvachakis.github.io/exponax-spde/steppers/reaction/#complex-ginzburglandau-amplitude)
  amplitude steppers with exact additive Fourier kicks.
- Experimental [Newell–Whitehead–Segel](https://gvourvachakis.github.io/exponax-spde/steppers/reaction/#newellwhiteheadsegel-roll-amplitude)
  dynamics for two-dimensional rolls and the [Oregonator](https://gvourvachakis.github.io/exponax-spde/steppers/reaction/#oregonator)
  with constant photosensitivity and coloured forcing.
- Experimental [finite-lattice counterterm and opt-in Wick variance](https://gvourvachakis.github.io/exponax-spde/steppers/reaction/#finite-lattice-wick-drifts)
  for supported Allen–Cahn and Ginzburg–Landau configurations.
- A [coupled one-dimensional amplitude ladder](https://gvourvachakis.github.io/exponax-spde/steppers/reaction/#one-dimensional-coupled-amplitude-study)
  with joint Swift–Hohenberg and Ginzburg–Landau forcing and fixed-observation
  refinement controls.

Earlier releases are described in the [changelog](CHANGELOG.md).

## Equations

| Equation | Domains | Noise |
| --- | --- | --- |
| Diffusion, Cahn–Hilliard, Swift–Hohenberg | Periodic, reflected, bounded | Additive |
| Allen–Cahn | Periodic, reflected, bounded | Additive and periodic multiplicative |
| Advection–diffusion | Periodic | Additive with complex propagation |
| Wave and Klein–Gordon (0.7.0) | Periodic, 1-D | Additive on velocity |
| Korteweg–de Vries, Benjamin–Bona–Mahony, Ostrovsky (0.7.0) | Periodic, 1-D | Additive |
| Scalar Burgers; Kuramoto–Sivashinsky (height and conservative forms) | Periodic, reflected | Additive |
| Vector Burgers | Periodic | Additive potential forcing |
| Navier–Stokes vorticity and Kolmogorov flow; β-plane flow (0.7.0) | Periodic, 2-D | Additive with no mean forcing |
| Rayleigh–Bénard convection (0.7.0) | Periodic between free-slip plates, 2-D | Additive on vorticity |
| Gray–Scott, Brusselator, Fisher–KPP, Oregonator and Ginzburg–Landau amplitudes (experimental) | Periodic | Additive |

Bounded steppers support Neumann and Dirichlet grids. See the
[capability matrix](https://gvourvachakis.github.io/exponax-spde/capabilities/) for dimensional, parity and scheme limits.

## Notebooks

### Released in 0.5.0

- [Quickstart](https://gvourvachakis.github.io/exponax-spde/examples/quickstart/) covers four stepper families with keyed rollouts.
- [Cahn–Hilliard nucleation](https://gvourvachakis.github.io/exponax-spde/examples/cahn_hilliard_cook_nucleation/) compares white and mode-selective forcing.
- [Two-dimensional turbulence](https://gvourvachakis.github.io/exponax-spde/examples/two_dimensional_turbulence/) checks stationary balances and plots the vorticity spectrum.
- [Swift–Hohenberg onset](https://gvourvachakis.github.io/exponax-spde/examples/swift_hohenberg_onset/) shows noise-rounded onset.
- [Kuramoto–Sivashinsky roughening](https://gvourvachakis.github.io/exponax-spde/examples/ks_roughening/) estimates growth and late-time roughness exponents.
- [Allen–Cahn validation](https://gvourvachakis.github.io/exponax-spde/validation/validate_stochastic_allen_cahn/) compares paths, moments and convergence with analytical predictions.

![Cahn–Hilliard concentration under three single-mode forces with nodal lines](https://raw.githubusercontent.com/GVourvachakis/exponax-spde/v0.5.0/docs/imgs/nucleation_single_modes.webp)

Single-mode Cahn–Hilliard forcing on the 512 × 512 paper grid at h = 2 × 10⁻⁶ and σ = 5. The dashed lines show the nodes of modes (10, 10), (15, 15) and (18, 17).

![A vorticity field beside its radial kinetic energy spectrum](https://raw.githubusercontent.com/GVourvachakis/exponax-spde/v0.5.0/docs/imgs/turbulence_spectrum.webp)

Band-forced vorticity on a 64 × 64 grid at T = 20, with h = 0.005 and forcing in shells 7–9. The shell-energy spectrum averages eight terminal fields.

### Gallery

The [demonstration gallery](https://gvourvachakis.github.io/exponax-spde/gallery/)
links runnable examples to their validation checks and identifies planned
items.

<p align="center">
  <a href="https://gvourvachakis.github.io/exponax-spde/examples/exact_diffusion/"><img src="https://gvourvachakis.github.io/exponax-spde/images/gallery/exact_diffusion.png" alt="Exact diffusion notebook: modal means and variances" width="200"></a>
  <a href="https://gvourvachakis.github.io/exponax-spde/examples/gray_scott_covariance/"><img src="https://gvourvachakis.github.io/exponax-spde/images/gallery/gray_scott_covariance.png" alt="Gray–Scott notebook: correlated kick covariance" width="200"></a>
  <a href="https://gvourvachakis.github.io/exponax-spde/examples/brusselator_modes/"><img src="https://gvourvachakis.github.io/exponax-spde/images/gallery/brusselator_modes.png" alt="Brusselator notebook: linear growth and modal power" width="200"></a>
</p>

- [Exact diffusion](https://gvourvachakis.github.io/exponax-spde/examples/exact_diffusion/)
  compares modal moments with the exact convolution. It uses the 0.5.0 API.
- [Gray–Scott](https://gvourvachakis.github.io/exponax-spde/examples/gray_scott_covariance/)
  and [Brusselator](https://gvourvachakis.github.io/exponax-spde/examples/brusselator_modes/)
  compare the signed cross-covariance of the Gray–Scott increment and the
  discrete linear-noise covariance of the Brusselator with analytic references.

## Validation highlights

The [validation summary](https://gvourvachakis.github.io/exponax-spde/validation_summary/)
separates fixed-grid acceptance checks from diagnostics. It records
noise-free parity and modal covariance for the multi-field steppers, the exact
Gaussian law of the Lie chain in the linear control, and paired strong-order
checks for the diagonal Euler–Maruyama and Milstein controls.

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
