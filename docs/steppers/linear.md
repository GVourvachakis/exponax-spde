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
