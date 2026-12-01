# Reaction steppers

The deterministic coefficients below follow the exponax conventions. Noise strengths and spectra are set separately.

## Allen–Cahn

Double-well reaction with additive or pointwise multiplicative forcing. Here $G(u)=1$ or $G(u)=u$.

$$
du=[\nu\Delta u+\lambda(u-u^3)]\,dt+\sigma G(u)\,dW_Q
$$

```python
import exponax_spde as spde

step = spde.StochasticAllenCahn(1, 1.0, 64, 0.001, sigma=0.05)
```

**Validated by** [automated tests](../../tests/test_stochastic/test_allen_cahn.py) and the [notebook](../validation/validate_stochastic_allen_cahn.ipynb).

::: exponax_spde.StochasticAllenCahn

## Cahn–Hilliard

Mass-conserving periodic drift with Cook forcing by default.

$$
du=\nu\Delta(c_1 u+c_3 u^3-\gamma\Delta u)\,dt+\sigma\,dW_Q
$$

```python
import exponax_spde as spde

step = spde.StochasticCahnHilliard(2, 1.0, 32, 0.0001)
```

**Validated by** [automated tests](../../tests/test_stochastic/test_fourth_order_equations.py) and the [notebook](../examples/cahn_hilliard_cook_nucleation.ipynb).

::: exponax_spde.StochasticCahnHilliard

## Swift–Hohenberg

Pattern formation with a polynomial reaction and a preferred wavenumber.

$$
du=[r u-(k_c+\Delta)^2u+P(u)]\,dt+\sigma\,dW_Q
$$

```python
import exponax_spde as spde

step = spde.StochasticSwiftHohenberg(2, 12.56, 32, 0.01, reactivity=0.3)
```

**Validated by** [automated tests](../../tests/test_stochastic/test_fourth_order_equations.py) and the [notebook](../examples/swift_hohenberg_onset.ipynb).

::: exponax_spde.StochasticSwiftHohenberg

## Additive reaction–diffusion

Experimental periodic reaction with a user-supplied elementwise function.

$$
du=[\nu\Delta u+c u+f(u)]\,dt+\sigma\,dW_Q
$$

[Scheme details and tests](../higher_order_additive.md).

::: exponax_spde.StochasticReactionDiffusion
