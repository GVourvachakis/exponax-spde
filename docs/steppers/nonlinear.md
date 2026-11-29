# Nonlinear steppers

The deterministic coefficients below follow the exponax conventions. Noise strengths and spectra are set separately.

## Burgers

Scalar conservation law with viscous smoothing.

$$
du=[\nu u_{xx}-b(u^2)_x/2]\,dt+\sigma\,dW_Q
$$

```python
import exponax_spde as spde

step = spde.StochasticBurgers(1, 6.28, 32, 0.01)
```

**Validated by** [automated tests](../../tests/test_stochastic/test_equation_physics.py).

::: exponax_spde.StochasticBurgers

## Vector Burgers

Velocity form with gradient forcing in every channel.

$$
du=[\nu\Delta u-b(u\cdot\nabla)u]\,dt+\sigma\,\nabla dW_Q
$$

```python
import exponax_spde as spde

step = spde.StochasticVectorBurgers(2, 6.28, 16, 0.01)
```

**Validated by** [automated tests](../../tests/test_stochastic/test_vector_burgers.py) and the [notebook](../examples/quickstart.ipynb).

::: exponax_spde.StochasticVectorBurgers

## KS height

Height equation with unmixed fourth derivatives and a zero-mean gradient-norm drift.

$$
du=[-\psi_1\Delta u-\psi_2\sum_j\partial_j^4u-b(\|\nabla u\|^2-\overline{\|\nabla u\|^2})/2]\,dt+\sigma\,dW_Q
$$

```python
import exponax_spde as spde

step = spde.StochasticKuramotoSivashinsky(1, 22.0, 64, 0.025, order=4)
```

**Validated by** [automated tests](../../tests/test_stochastic/test_kuramoto_sivashinsky.py) and the [notebook](../examples/ks_roughening.ipynb).

::: exponax_spde.StochasticKuramotoSivashinsky

## KS conservative

Scalar flux form, with the mean unforced by default.

$$
du=[-\psi_1 u_{xx}-\psi_2 u_{xxxx}-b(u^2)_x/2]\,dt+\sigma\,dW_Q
$$

```python
import exponax_spde as spde

step = spde.StochasticKuramotoSivashinskyConservative(1, 22.0, 64, 0.025, order=4)
```

**Validated by** [automated tests](../../tests/test_stochastic/test_kuramoto_sivashinsky.py).

::: exponax_spde.StochasticKuramotoSivashinskyConservative

## Navier–Stokes vorticity

Periodic vorticity with diffusive dissipation, optional drag and no stochastic mean forcing. The velocity $v$ is recovered from vorticity and the drag argument is $-\mu$.

$$
d\omega=(\nu\Delta\omega-\mu\omega-bv\cdot\nabla\omega)\,dt+\sigma\,dW_Q
$$

```python
import exponax_spde as spde

step = spde.StochasticNavierStokesVorticity(2, 6.28, 32, 0.01, drag=-0.2, order=4)
```

**Validated by** [automated tests](../../tests/test_stochastic/test_stochastic_vorticity.py) and the [notebook](../examples/two_dimensional_turbulence.ipynb).

::: exponax_spde.StochasticNavierStokesVorticity

## Kolmogorov flow vorticity

Vorticity with a deterministic single-mode sinusoidal drive in addition to the noise. The velocity $v$ is recovered from vorticity and the drag argument is $-\mu$.

$$
d\omega=(\nu\Delta\omega-\mu\omega-bv\cdot\nabla\omega+f)\,dt+\sigma\,dW_Q
$$

```python
import exponax_spde as spde

step = spde.StochasticKolmogorovFlowVorticity(
    2, 6.28, 32, 0.01, injection_mode=4, order=4
)
```

**Validated by** [automated tests](../../tests/test_stochastic/test_stochastic_vorticity.py).

::: exponax_spde.StochasticKolmogorovFlowVorticity
