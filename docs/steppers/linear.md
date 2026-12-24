---
tags:
  - Transport
  - Numerical methods
---

# Linear steppers

The deterministic coefficients below follow the exponax conventions. Noise strengths and spectra are set separately.

## Diffusion

Exact heat drift and an exact Gaussian increment.

$$
du=\nu\Delta u\,dt+\sigma\,dW_Q
$$

```python
import exponax_spde as spde

step = spde.StochasticDiffusion(1, 1.0, 32, 0.01)
```

**Validated by** [automated tests](../../tests/test_stochastic/test_equation_physics.py) and the [notebook](../examples/quickstart.ipynb).

::: exponax_spde.StochasticDiffusion

## Advection–diffusion

Constant-velocity transport with exact linear propagation.

$$
du=(\nu\Delta u-v\cdot\nabla u)\,dt+\sigma\,dW_Q
$$

```python
import exponax_spde as spde

step = spde.StochasticAdvectionDiffusion(1, 1.0, 33, 0.01, velocity=0.5)
```

**Validated by** [automated tests](../../tests/test_stochastic/test_complex_advection_diffusion.py).

::: exponax_spde.StochasticAdvectionDiffusion

## Stochastic wave and Klein–Gordon equations

**New in 0.7.0.** `StochasticWave` advances displacement
and velocity on a one-dimensional periodic grid. Set `mass=0` for the
wave equation or a positive mass for the Klein–Gordon equation.
Additive Wiener forcing enters velocity.

$$
du=v\,dt,\qquad dv=(c^2\partial_x^2u-m^2u)\,dt+dW_Q .
$$

This update samples the exact finite-grid linear law. Massless
propagation uses Exponax Wave, including its zero-frequency shear.
Positive mass makes the zero mode an oscillator. The kick integrates
the sine and cosine responses against the same Wiener path, producing
a nonzero displacement–velocity covariance. At zero frequency the
per-mode covariance has entries $q h^3/3$, $q h^2/2$ and $q h$.
Cohen, Larsson and Sigg's stochastic trigonometric scheme freezes the
stochastic integrand and is related work.
[Cohen, Larsson and Sigg (2013)](https://doi.org/10.1137/12087030X).

`sample_increment` and `step_with_increment` use the raw Fourier
convention. When coarsening increments, propagate each earlier kick
over the remaining fine steps. Independent Gaussian covariance tests
cover the joint kick, and an energy test checks growth at half the
trace of the velocity noise power. See the
[validation evidence](../validation_summary.md). The validation
concerns a finite grid and does not cover damping or nonlinear forces.

In float32, round-off in the displacement becomes velocity error at a rate
equal to the wave frequency, so it grows with the grid size. With $c=1$ and
256 points on $[0,2\pi]$, 100 steps of 0.01 in float32 and in float64 with the
same kicks differed by up to 1.1e-4. This is a relative Euclidean norm over
displacement and velocity together. Use float64 when the small scales of the
velocity matter. See
[the comparison](../accelerator_results.md#wave-equation-in-float32).

::: exponax_spde.StochasticWave


## Additive noise for stock linear steppers {#wrap-additive}

**New in 0.7.0.** `wrap_additive(stepper, sigma=..., mean_noise=...)` wraps
a stock scalar, periodic `exponax.stepper.generic.GeneralLinearStepper`.
It combines the exact deterministic update with an exact finite-grid
Ornstein–Uhlenbeck convolution. The mean switch controls DC. Spectral
power weights default to Matérn with exponent 1.
For a stationary pointwise continuum field, the stable symbol and the
spectrum must give a summable modal covariance. Exactness here is on
the finite grid.

With step width $h$ and drift symbol $A_k$, the variance in a real
orthonormal Fourier coordinate is
$\sigma^2 q_k h \varphi_1(2h\operatorname{Re} A_k)$. In the raw rFFT,
$\mathbb{E}|\widehat{\xi}_k|^2$ is this variance multiplied by
$N^d/\Delta x^d$. Self-conjugate bins are real. In $d$ dimensions the
stock step counts the constant coefficient $d$ times.
An explicit symbol must match the stock stepper's coefficients, grid
and dtype and be Hermitian on the stored DC and Nyquist planes.
Odd derivatives generally require an odd grid.

The result supports keyed physical and Fourier steps, raw rFFT replay
and propagation-weighted coarsening. At zero intensity the keyed steps
use the original deterministic step directly. For a stock polynomial
drift, use [experimental.wrap_additive](../experimental.md#generic-additive-wrapper).

::: exponax_spde.wrap_additive

::: exponax_spde.StochasticGenericStepper
