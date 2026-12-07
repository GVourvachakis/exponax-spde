---
tags:
  - Transport
  - Phase fields
  - Pattern formation
---

# Bounded-domain steppers

These steppers use cell-centred grids. See the [bounded noise conventions](../noise_model.md#bounded-domains).

## Diffusion

Exact heat drift and an exact Gaussian increment.

$$
du=\nu\Delta u\,dt+\sigma\,dW_Q
$$

```python
import exponax_spde as spde

step = spde.bounded.StochasticDiffusion(1, 1.0, 32, 0.01, boundary="neumann")
```

**Validated by** [automated tests](../../tests/test_stochastic/test_bounded.py) and the [notebook](../examples/quickstart.ipynb).

::: exponax_spde.bounded.StochasticDiffusion

## Allen–Cahn

Double-well reaction on a cell-centred grid with additive forcing.

$$
du=[\nu\Delta u+\lambda(u-u^3)]\,dt+\sigma \,dW_Q
$$

```python
import exponax_spde as spde

step = spde.bounded.StochasticAllenCahn(
    1, 1.0, 64, 0.001, sigma=0.05, boundary="neumann"
)
```

**Validated by** [automated tests](../../tests/test_stochastic/test_bounded.py) and the [notebook](../validation/validate_stochastic_allen_cahn.ipynb).

::: exponax_spde.bounded.StochasticAllenCahn

## Cahn–Hilliard

Additive, mean-unforced dynamics. Neumann boundaries conserve mass.

$$
du=\nu\Delta(c_1 u+c_3 u^3-\gamma\Delta u)\,dt+\sigma\,dW_Q
$$

```python
import exponax_spde as spde

step = spde.bounded.StochasticCahnHilliard(2, 1.0, 32, 0.0001, boundary="neumann")
```

**Validated by** [automated tests](../../tests/test_stochastic/test_bounded.py) and the [notebook](../examples/cahn_hilliard_cook_nucleation.ipynb).

::: exponax_spde.bounded.StochasticCahnHilliard

## Swift–Hohenberg

Pattern formation with a polynomial reaction and a preferred wavenumber.

$$
du=[r u-(k_c+\Delta)^2u+P(u)]\,dt+\sigma\,dW_Q
$$

```python
import exponax_spde as spde

step = spde.bounded.StochasticSwiftHohenberg(
    2, 12.56, 32, 0.01, reactivity=0.3, boundary="neumann"
)
```

**Validated by** [automated tests](../../tests/test_stochastic/test_bounded.py) and the [notebook](../examples/swift_hohenberg_onset.ipynb).

::: exponax_spde.bounded.StochasticSwiftHohenberg

## Basis transforms

::: exponax_spde.bounded.to_coefficients

::: exponax_spde.bounded.to_physical

## Types

::: exponax_spde.bounded.Boundary

::: exponax_spde.bounded.NoiseBasis
