---
tags:
  - Fluid dynamics
  - Interfaces
  - Transport
---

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

## Kuramoto–Sivashinsky, height form {#ks-height}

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

## Kuramoto–Sivashinsky, conservative form {#ks-conservative}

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

### Chen et al. / StocBench forcing

Chen et al. (2024), Appendix C.2, Eq. (106), and StocBench (2026), §3.1,
use independent sine and cosine Wiener processes for each of the
directions $(6,0)$, $(7,0)$, $(5,5)$ and $(8,8)$ on $[0,2\pi]^2$.
The squared $L^2$ norm of each real basis function is $\ell^2/2$ for a
square of side $\ell$. Thus `Modes` needs weight $q_k=\ell^2/2$ on
each signed pair at $\sigma=\epsilon$. The pointwise variance rate is
$\epsilon^2$ per pair. Its contributions to the energy and enstrophy
injection rates per unit area are $\epsilon^2/(2|k|^2)$ and
$\epsilon^2/2$, respectively.

```python
from math import pi

from exponax_spde import StochasticNavierStokesVorticity
from exponax_spde.noise import Modes

length = 2 * pi
directions = [(6, 0), (7, 0), (5, 5), (8, 8)]
spectrum = Modes(directions, [length**2 / 2] * len(directions), reflect=False)
step = StochasticNavierStokesVorticity(
    2,
    length,
    256,
    1e-4,
    diffusivity=1e-3,
    drag=-0.1,
    sigma=1.0,
    dealiasing_fraction=2 / 3,
    noise_spectrum=spectrum,
)
```

StocBench uses a fully explicit Euler–Maruyama update with $h=10^{-4}$.
The example uses ETDRK and exact linear OU forcing with the same physical
spectrum. Its deterministic forcing is zero, so the vorticity stepper
above represents the model they call stochastic Kolmogorov flow.

The support meets Hairer and Mattingly's two geometric conditions.
The lengths are distinct, and the nonzero pairwise determinants
30, 35, 48 and 56 have greatest common divisor 1, so the directions span
the integer lattice. Their theorem treats the equation without drag.
[Chen et al. (2024)](https://proceedings.mlr.press/v235/chen24n.html) ·
[StocBench (2026)](https://arxiv.org/abs/2608.22309) ·
[Hairer and Mattingly (2006), Corollary 4.5](https://doi.org/10.4007/annals.2006.164.993)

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

## Korteweg–de Vries

**New in 0.7.0 (unreleased).** `StochasticKortewegDeVries` uses the public
Exponax conservative scalar step on a periodic interval. With flux
coefficient $b_1$, dispersivity $a_3$, diffusion $\nu$ and hyperdiffusion
$\zeta$, the finite-grid linear symbol is
$A_k=-\nu k^2-\zeta k^4+i a_3k^3$. Both damping coefficients default to
zero. The linear additive convolution is exact, with variance
$q_k h\varphi_1(2h\operatorname{Re}A_k)$ per unit real coordinate when
$q_k$ includes the squared noise amplitude. The nonlinear method adds
the kick after the selected deterministic step.

Supplied raw real Fourier transform increments coarsen with the full
complex phase. With `mean_noise=True`, the mean follows a Brownian motion
at the intensity selected by the spectrum. Set `mean_noise=False` for
a fixed mean. Use an odd grid for a dispersion law on every resolved
mode and band-limited data and forcing when comparing with an alias-free
Galerkin reference. The stochastic increment excludes an unpaired
dispersive Nyquist mode on even grids.

The proposed uniform-noise control uses Wadati's Galilean shift and the
same integrated Brownian path. The registered deterministic prerequisite
failed on Exponax 0.2.1 before sampling. The terminal reference differences
were about $2.16\times10^{-5}$ against the $2\times10^{-10}$ bound. The
upstream fourth-order integrator takes the real parts of its nonlinear
weights, which removes the imaginary terms for this dispersive symbol.
The Airy and Galilean sampling gates and time-refinement and trace studies
remain pending. Dispersion alone leaves the spectral point variance
unsmoothed in the undamped problem. Use a summable covariance spectrum for
finite continuum point variance.
[Wadati (1983)](https://doi.org/10.1143/JPSJ.52.2642),
[Exponax 0.2.1 integrator](https://github.com/Ceyron/exponax/blob/v0.2.1/exponax/etdrk/_etdrk_4.py#L175-L186),
[reference failure and gate tests](../../tests/test_stochastic/test_korteweg_de_vries.py),
[evidence summary](../validation_summary.md).

::: exponax_spde.StochasticKortewegDeVries
