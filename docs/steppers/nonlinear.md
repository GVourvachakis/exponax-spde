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

With `second_order_scale=-nu`, `fourth_order_scale=0` and
`gradient_norm_scale=-2*nu` the same stepper advances the centred
Kardar–Parisi–Zhang equation
$dH=\nu[\Delta H+\|\nabla H\|^2-\overline{\|\nabla H\|^2}]\,dt+\sigma\,dW_Q$
on a fixed grid. Space–time white noise needs
[renormalisation](../regularity.md#finite-grids-and-continuum-limits).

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

**New in 0.7.0 (unreleased).** `StochasticKortewegDeVries` uses Exponax's
conservative scalar flux on a periodic interval, with
[complex ETDRK weights](../deviations_from_exponax.md) at dispersive modes. With flux
coefficient $b_1$, dispersivity $a_3$, diffusion $\nu$ and hyperdiffusion
$\zeta$, the finite-grid linear symbol is
$A_k=-\nu k^2-\zeta k^4+i a_3k^3$. Both damping coefficients default to
zero. The default two-thirds mask keeps quadratic products alias-free on the
retained modes. The linear additive convolution is exact, with variance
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

The registered Airy and uniform-noise checks passed. The latter uses
Wadati's Galilean shift and the same integrated Brownian path. The
fixed-grid refinement had RMS slope 1.020 (99% paired interval
[0.987, 1.052]). The undamped trace comparison is diagnostic because the
nonlinear time step does not exactly preserve the Galerkin invariant.
Dispersion alone leaves the spectral point variance
unsmoothed in the undamped problem. Use a summable covariance spectrum for
finite continuum point variance.
[Wadati (1983)](https://doi.org/10.1143/JPSJ.52.2642),
[registered gate tests](../../tests/test_stochastic/test_korteweg_de_vries.py),
[evidence summary](../validation_summary.md).

::: exponax_spde.StochasticKortewegDeVries

## β-plane quasi-geostrophic flow {#beta-plane-quasi-geostrophic}

**New in 0.7.0 (unreleased).** `StochasticQuasiGeostrophic` evolves the
potential-vorticity anomaly $q=(\Delta-F)\psi$ on a two-dimensional periodic
square. $F=0$ gives the barotropic model. Positive $F$ sets the inverse squared
deformation radius.

$$
dq=[-bJ(\psi,q)-\beta\psi_x-rq+\nu\Delta q]\,dt+\sigma\,dW_Q,
\qquad J(\psi,q)=\psi_xq_y-\psi_yq_x.
$$

The state and forcing have zero mean. The linear Rossby frequency is
$\omega=-\beta k_x/(|k|^2+F)$, with the odd term set to zero on the first-axis
Nyquist plane of an even grid. The scheme uses corrected ETDRK4 for drift
and the exact finite-grid linear convolution for the additive kick. The
quadratic Jacobian uses the two-thirds dealiasing mask by default.

The [registered checks](../validation_summary.md) cover westward phase,
linear covariance, energy and enstrophy injection, and deterministic order.
Zonal-jet emergence is **DIAGNOSTIC**. The quasi-linear and kinetic studies
supply physical context. The registered finite-grid references set every
tolerance. [Srinivasan and Young (2012)](https://doi.org/10.1175/JAS-D-11-0200.1),
[Constantinou, Farrell and Ioannou (2014)](https://doi.org/10.1175/JAS-D-13-076.1),
[Bouchet, Nardini and Tangarife (2013)](https://doi.org/10.1007/s10955-013-0828-3).

### Jet diagnostic

The zonostrophy index is $R_\beta=\beta^{1/10}U^{1/2}/(\sqrt{2}\,\varepsilon^{1/5})$,
with the drag-balance estimate $U=(\varepsilon/r)^{1/2}$.
Divide the three registered injection rates by the box area $(2\pi)^2$
before applying the drag balance. The indices are 1.06, 1.14 and 1.22. The forcing band injects 7.33% of
its energy directly into zonal modes. The measured zonal energy fractions
of 7.5%, 8.0% and 9.5% are consistent with little nonlinear redistribution
into zonal flow. No path reached the diagnostic threshold of 50% zonal
energy, as expected in this friction-dominated fixture.

On a sphere, the two-dimensional simulations place friction dominance
below about $R_\beta=1.5$ and the zonostrophic regime above about 2.5,
with sufficient separation between the forcing and Rhines scales.
On the periodic plane, Scott and Dritschel use a length ratio
$\sqrt{2}R_\beta$ at the same $U$ and $\varepsilon$. Their jets strengthen
with this ratio, with strong potential-vorticity staircases near 10.
[Galperin, Sukoriansky and Dikovskaya (2010)](https://doi.org/10.1007/s10236-010-0278-2) ·
[Scott and Dritschel (2012)](https://doi.org/10.1017/jfm.2012.410).

At fixed $\beta$ and injection per unit area, the index scales as
$r^{-1/4}$. At the highest registered rate, $R_\beta=2.5$ would
require $r\approx0.0056$.
A corresponding study would need longer spin-up and a larger grid.
The present [diagnostic](../validation_summary.md) uses the registered
grid, drag and integration time.

::: exponax_spde.StochasticQuasiGeostrophic

## Benjamin–Bona–Mahony {#benjamin-bona-mahony}

**New in 0.7.0 (unreleased).** For a periodic one-dimensional
field the deterministic drift is
$(1-g\partial_{xx})^{-1}[-a u_x-b\partial_x(u^2)/2]$, with $g>0$.
Its Fourier symbol is $-iak/(1+gk^2)$ and the conservative quadratic
flux multiplier is $-ibk/(2(1+gk^2))$. On an even grid the odd
multipliers vanish at Nyquist.

Additive noise enters **after** inverting $1-g\partial_{xx}$.
The [additive pseudo-parabolic preprint](https://arxiv.org/abs/2509.08453)
and the [multiplicative BBM preprint](https://arxiv.org/abs/2603.08496)
put the force on the right-hand side of $(1-\Delta)\,du$. To use that
pre-inversion convention with additive forcing, divide the input powers
by $(1+gk^2)^2$. For example, with `numpy as np` and
`exponax_spde as spde`:

```python
j = np.arange(N // 2 + 1)
k2 = (2 * np.pi * j / L) ** 2
power = np.asarray(spde.noise.Matern(1.0)(k2)) / (1 + g * k2) ** 2
spectrum = spde.noise.Modes([(int(i),) for i in j], power.tolist())
```

With post-inversion powers $q_k$, each orthonormal real coordinate
has kick variance $h\sigma^2q_k$, including the optional Brownian
mean. The injection rate in the conserved energy $\int(u^2+g u_x^2)\,dx$
is $\sigma^2\sum_k(1+gk^2)q_k$, counting real coordinates. For
power-law decay this sum grows with grid size unless the spectrum
decays faster than $k^{-3}$. With the default $k^{-2}$ tail, $g=1$
and $L=2\pi$, the trace over the nonzero modes is 64, 256 and 1,024
on 65, 257 and 1,025 points. The default has finite point variance
while the energy trace grows.

The [registered finite-grid checks](https://github.com/GVourvachakis/exponax-spde/blob/main/validation/preregistrations/issue-252.md)
cover the exact cnoidal wave, deterministic ETDRK orders 1–4,
the supplied-path $\int (u^2+g u_x^2)\,dx$ balance and the exact
linear covariance. The order tests use deterministic drift. For
rough forcing the finite-grid model remains available with a
regularity warning. [Benjamin, Bona and Mahony (1972)](https://doi.org/10.1098/rsta.1972.0032)

::: exponax_spde.StochasticBenjaminBonaMahony

## Ostrovsky {#ostrovsky}

**New in 0.7.0 (unreleased).** The Ostrovsky equation adds weak
background rotation to Korteweg–de Vries and models long internal waves.
[Grimshaw and Helfrich (2008)](https://doi.org/10.1111/j.1467-9590.2008.00412.x)
write it as $(A_t+\alpha AA_x+\beta A_{xxx})_x=\gamma A$. The periodic
one-dimensional stepper advances the integrated form

$$
dA=[-\alpha(A^2)_x/2-\beta A_{xxx}+\gamma\,\partial_x^{-1}A]\,dt+\sigma\,dW_Q
$$

for fields of zero mean. Its linear symbol is $i(\beta k^3-\gamma/k)$
for nonzero $k$. The DC state and its forcing are zero. Odd symbols vanish at even-grid Nyquist.
At zero rotation the drift agrees with Korteweg–de Vries on
zero-mean data.

Each forced orthonormal real coordinate has kick variance
$h\sigma^2q_k$ under the unitary linear propagation.
The [registered finite-grid gates](https://github.com/GVourvachakis/exponax-spde/blob/main/validation/preregistrations/issue-251.md)
cover the linear phase, independently computed travelling waves, the
deterministic ETDRK orders, the supplied-path energy balance and the
exact covariance.

::: exponax_spde.StochasticOstrovsky

## Rayleigh–Bénard convection {#rayleigh-benard}

**New in 0.7.0 (unreleased).** The two channels are vorticity
$\omega=\Delta\psi$ and temperature deviation $\theta=T-(1-z)$ on
$[0,L_x)\times[0,1]$. Units are layer depth, thermal-diffusion time
and plate temperature difference. With $(u,w)=(-\psi_z,\psi_x)$ and
$J(\psi,f)=\psi_x f_z-\psi_z f_x$, the drift is

$$
\begin{aligned}
\partial_t\omega&=\Pr\Delta\omega+\Pr\mathrm{Ra}\,\theta_x-J(\psi,\omega),\\
\partial_t\theta&=\Delta\theta+\psi_x-J(\psi,\theta).
\end{aligned}
$$

The horizontal basis is periodic Fourier. The vertical sine basis
uses cell centres and gives impermeable, free-slip plates with fixed
temperatures. The horizontal velocity uses a vertical cosine basis.
The horizontally averaged vorticity remains in the state so convection
can drive depth-dependent shear. Equal wall streamfunction values
fix the bulk horizontal momentum to zero.

With `noise_spectrum=spde.noise.Modes([(j, n)])`, the body force drives
the horizontal sine and cosine vorticity harmonics at positive index
$j$ and vertical sine index $n\ge1$. With modal weight $q$, each
orthonormal real harmonic has vorticity variance rate $\sigma^2q$.
The temperature channel has no direct forcing. The exact linear
convolution carries the coupled kick into both channels. The modes
exclude the horizontal mean and the even-grid horizontal Nyquist.
Finite support gives spatially smooth forcing.

The coupled linear block is exact. ETDRK4 advances the dealiased
quadratic Jacobians. `step_with_increment` and `coarsen_increments`
use orthonormal Fourier–sine coordinates, with the complex horizontal
half spectrum stored along the first spatial axis. See the [registered
linear and Lorenz comparisons](https://github.com/GVourvachakis/exponax-spde/blob/main/validation/preregistrations/issue-191.md)
and the [free-slip threshold](../dimensionless_numbers.md#pattern-formation).
The Lorenz comparison applies to the isolated three-mode Galerkin
truncation. Nusselt, mean shear and envelope studies are diagnostic.
[Saltzman (1962)](https://doi.org/10.1175/1520-0469%281962%29019%3C0329%3AFAFCAA%3E2.0.CO%3B2) ·
[Lorenz (1963)](https://doi.org/10.1175/1520-0469%281963%29020%3C0130%3ADNF%3E2.0.CO%3B2) ·
[Goluskin et al. (2014)](https://doi.org/10.1017/jfm.2014.577).

::: exponax_spde.StochasticRayleighBenard
