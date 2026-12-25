---
tags:
  - Reaction–diffusion
  - Phase fields
  - Pattern formation
---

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

### Lie splitting

**New in 0.6.0.** For scalar additive forcing on a periodic 1-D or 2-D grid,
pass `scheme="lie", reaction_flow=phi, first_order_coefficient=0, dealiasing_fraction=None`.
The pure, elementwise callable `phi(u, h)` must give the flow of the **whole** reaction
for every real initial value and every forward time. Do not supply a separate `reaction`.
ETDRK remains the default.

The update is $e^{h\nu\Delta}\Phi_h(u)+\xi_{\nu\Delta,h}$, with the exact diffusion-only
kick. The reaction is evaluated on the grid, with no dealiasing, clipping or taming.
This tests the collocation scheme, not a dealiased Galerkin system. Additive noise can
take states outside $[0,1]$. The logistic flow can blow up from negative values, so it
is used only as a deterministic control on that interval.

For the linear reaction $\Phi_h(u)=e^{ah}u$, a mode with diffusion symbol $\lambda$
has multiplier $g=e^{h(\lambda+a)}$. With diffusion kick variance $v_h$, its variance
after $n$ steps from deterministic data is $v_h\sum_{j=0}^{n-1}g^{2j}$. This is the
exact Gaussian law of the split chain. The unsplit Ornstein–Uhlenbeck law integrates
$\lambda+a$ in the kick and is a diagnostic comparison, not the gate.
See the [registered checks](https://github.com/GVourvachakis/exponax-spde/issues/174#issuecomment-7599792855).

### Multiplicative Euler–Maruyama and Milstein (Itô) {#multiplicative-eulermaruyama-ito}

**New in 0.6.0.** For scalar periodic reaction–diffusion, pass
`noise_type="multiplicative", scheme="etdrk"` with drift order 1–4. The spectral step adds
$e^{hA}\mathcal{F}(\sigma u\,\Delta W_Q)$ to the ETDRK drift, with
$A=\nu\Delta+c$. The kick uses the old, unprojected grid state even if the
reaction drift is dealiased. Raw rFFT Wiener increments do not include
$\sigma$ and coarsen by unweighted summation. Set `use_milstein=True` to
add $e^{hA}\mathcal{F}(\tfrac12\sigma^2u[(\Delta W_Q)^2-v_h])$, where
$v_h=h L^{-d}\sum_k q_k$ uses the full Fourier grid. Milstein requires a
concrete trace-class spectrum, for example Matérn $\alpha>d/2$.

Both schemes use Itô noise and add **no** Stratonovich drift correction. To express a
Stratonovich equation with the same diffusion fields $B_j(u)=\sigma g_j u$
as an Itô equation, add $\frac12\sum_j DB_j(u)[B_j(u)]
=\frac12\sum_j B_j^2u$ to its drift. This term is $\sigma^2u/L$ for the unit-power
sine and cosine pair on a box of length $L$. The unprojected fields commute.
Projecting both products onto $1,\cos x,\sin x$ on $[0,2\pi)$ instead gives
$(B_c B_s-B_s B_c)\cos x=-(\sigma^2/L)\sin x$ for the projected fields.

In the mean-only control, $P(1+b\Delta W<0)=\Phi(-1/(|b|\sqrt h))$ for
$\Delta W\sim N(0,h)$, where $\Phi$ is the standard normal cumulative distribution.
The method does not guarantee positivity or clip the state. Splitting,
Wagner–Platen, stochastic Taylor, taming and reflected or bounded
variants are not supported. The finite-grid product is defined for rough noise,
but that does not establish a classical continuum product. For positive
diffusivity, the Matérn roughness screen warns at $\alpha\le d/2-1$ in $d\ge2$.
The diagonal Milstein control checks the chain moments and strong order one
against the exact solution on the same path. Orders 2 and 4 have supplied-step
parity with Allen–Cahn, and order 3 has an independent supplied-step oracle.
The drift order is not a stochastic-order claim for general reactions and noise.
[Euler–Maruyama checks](https://github.com/GVourvachakis/exponax-spde/issues/174#issuecomment-7599792855)
and [Milstein checks](https://github.com/GVourvachakis/exponax-spde/issues/174#issuecomment-7617924024).

## Multi-field reaction–diffusion

**New in 0.6.0.** These APIs are experimental. The periodic system evolves channel-first arrays of shape `(channels, N, …, N)`. Its diagonal symbol represents $\nu_i\Delta u_i+a_i u_i$, with a user-supplied pointwise reaction coupling channels. The ETDRK order applies to the deterministic drift. The additive kick integrates the diagonal linear part exactly, not the nonlinear dynamics.

- **Gray–Scott.** `feed_rate` is $f$, `kill_rate` is $k$, and the diffusion contrast is $\nu_1/\nu_2$. The stock split leaves $f(1-u)-uv^2$ and $uv^2-(f+k)v$ in the reaction. [Gray and Scott (1984)](https://doi.org/10.1016/0009-2509(84)87017-7).
- **Fisher–KPP.** The stock split puts the linear growth $r$ in the propagator and $-ru^2$ in the reaction. The deterministic minimum planar front speed is $2\sqrt{\nu r}$ for $\nu,r>0$ on an unbounded line. It is not a prediction for the noisy periodic preset. Use one-element channel tuples.

For $r>0$, the zero state is unstable to perturbations of either sign. Additive noise can seed negative values. In the spatially uniform logistic reaction they diverge at $t_* = \log(1-1/u_0)/r$ for $u_0<0$. A short finite-grid example does not guarantee positivity or exclude blow-up. [Deferred demographic forcing](https://github.com/GVourvachakis/exponax-spde/issues/97#issuecomment-7458938325) is out of scope.

For independent forcing, pass per-channel `sigma` and either `noise_alpha` or `noise_spectrum`. For correlated forcing, pass a real channel-by-driver `noise_factor` and one shared `noise_spectrum`, without `sigma` or `noise_alpha`. Mean forcing defaults to off for each channel.

```python
import exponax_spde as spde
from exponax_spde.noise import Matern

step = spde.StochasticGrayScott(
    2,
    1.0,
    64,
    0.1,
    noise_factor=((0.03,), (-0.02,)),
    noise_spectrum=Matern(2.0),
    mean_noise=(False, False),
)
```

For each real orthonormal Fourier coordinate, the kick covariance is
$C_{ij}=Q_{ij} h\varphi_1(h(\lambda_i+\lambda_j))$, where $Q$ is the modal input covariance. Replay uses one joint raw-rFFT increment. Coarsening sums kicks with their corresponding channel propagators.

For Matérn forcing with positive diffusivity, a positive linear regularity margin requires $\alpha>d/2-1$. With no diffusion it requires $\alpha>d/2$. Conservative forcing lowers the effective $\alpha$ by one. The warning is a regularity screen, not a nonlinear continuum convergence result. Additive forcing does **not** preserve nonnegative concentrations. Nothing is clipped.

[Verification tests](../../tests/test_stochastic/test_reaction_diffusion_system.py) · [Noise normalisation](../noise_model.md)

::: exponax_spde.StochasticReactionDiffusionSystem

::: exponax_spde.StochasticGrayScott

::: exponax_spde.StochasticFisherKPP

### Brusselator

**New in 0.6.0.** This experimental periodic preset requires
the four physical parameters. The symbol contains only diffusion, with
`diffusivity_1` and `diffusivity_2` giving $D_u$ and $D_v$.

$$
\begin{aligned}
\partial_t u &= D_u\Delta u+a-(b+1)u+u^2v,\\
\partial_t v &= D_v\Delta v+bu-u^2v.
\end{aligned}
$$

The homogeneous equilibrium is $(a,b/a)$, with Hopf threshold
$b_H=1+a^2$. For positive diffusivities the continuum Turing threshold is
$b_T=(1+a\sqrt{D_u/D_v})^2$, at wavenumber
$k_T=(a^2/(D_uD_v))^{1/4}$. It is a stationary diffusion-driven onset
when $b_T<b_H$, so the homogeneous mode is still stable. A periodic grid
must admit a retained mode in the unstable band.

Additive forcing does not preserve nonnegative concentrations and the
preset does not clip. The [verification tests](../../tests/test_stochastic/test_brusselator.py)
distinguish the exact covariance of the linearised **discrete** update from
the continuous linear-noise approximation. This externally forced model
does not implement intrinsic chemical noise or cross diffusion.

[Prigogine and Lefever (1968)](https://doi.org/10.1063/1.1668896) ·
[Biancalani, Fanelli and Di Patti (2010)](https://doi.org/10.1103/PhysRevE.81.046215) ·
[Elf and Ehrenberg (2003)](https://doi.org/10.1101/gr.1196503)

::: exponax_spde.StochasticBrusselator

### Real Ginzburg–Landau amplitude

**New in 0.6.1.** This experimental preset stores $A$ as the
two channels $(\mathrm{Re}\,A,\mathrm{Im}\,A)$. Both use the
diagonal symbol $\lambda_k=\mu-D|k|^2$. The pointwise drift
$-g|A|^2 A$ couples the channels. Defaults are $D=4$ and $g=3$ for the
Swift–Hohenberg $-u^3$ convention. The periodic isotropic model supports
dimensions one through three. The [Swift–Hohenberg reduction](../reductions.md#swift-hohenberg-1d)
covered here is one-dimensional.

Use the system's independent noise inputs or a shared spectrum with
`noise_factor`. A factor $\sqrt{a/2}\,I_2$ with spectrum $q(k)$ and equal
mean switches gives circular forcing of complex rate $q_C(k)=a q(k)$.
The per-real-channel rate is $q_R(k)=q_C(k)/2$. For the linear control
`g=0` and $\mu<0$, a real orthonormal Fourier coordinate in either
channel has stationary variance $q_R(k)/(-2\lambda_k)$. Its step kick
has variance $q_R(k)h\varphi_1(2h\lambda_k)$. The complex power is the
sum over the two channels. Use the same regularity screen as the
[multi-field system](#multi-field-reactiondiffusion).

The [verification tests](../../tests/test_stochastic/test_real_ginzburg_landau.py)
cover the linear law, circular covariance, complex-field drift parity,
uniform saturation and joint replay. The ring sums and one-dimensional envelope
are finite-grid diagnostics. The envelope example is not a proof of the
continuum reduction. See [van Harten (1991)](https://doi.org/10.1007/BF02429847)
and [Kirrmann, Schneider and Mielke (1992)](https://doi.org/10.1017/S0308210500020989)
for deterministic validity results.
The [finite-annulus comparison](../../validation/compare_swift_hohenberg_ring.py)
uses the recorded ring sums.
The [two-dimensional roll preset](#newellwhiteheadsegel-roll-amplitude)
uses coupled Fourier blocks.

[Swift and Hohenberg (1977)](https://doi.org/10.1103/PhysRevA.15.319) ·
[Newell and Whitehead (1969)](https://doi.org/10.1017/S0022112069000176) ·
[Segel (1969)](https://doi.org/10.1017/S0022112069000127) ·
[Cross and Hohenberg (1993)](https://doi.org/10.1103/RevModPhys.65.851) ·
[Blömker, Hairer and Pavliotis (2005)](https://doi.org/10.1007/s00220-005-1368-8)

::: exponax_spde.StochasticRealGinzburgLandau

#### One-dimensional coupled amplitude study

**New in 0.6.1.** The registered ladder uses the periodic
Swift–Hohenberg box $[-L/\varepsilon,L/\varepsilon]$ with $L=2\pi$ and
$L\in\varepsilon\pi\mathbb N$, growth $\varepsilon^2\nu$ with $\nu=1$,
and real white forcing $\varepsilon^{3/2}\xi_\varepsilon$. The envelope
starts at $A_0(X)=0.4+0.2e^{iX/2}$ and the initial physical field is
$U_0(x)=2\varepsilon\,\mathrm{Re}(A_0(\varepsilon x)e^{ix})$.
Both steppers use order two and the half-rule cubic mask. The slow horizon
is $T_0=1$, the slow step is $1/400$, and the physical horizon is
$T_0/\varepsilon^2$.

The amplitude uses complex white noise at rate $\hat q(1)=1$,
with $\hat q(1)/2$ in each real channel. For $|K|<N_\varepsilon=2/\varepsilon$,
the amplitude mode $K$ and Swift–Hohenberg mode $N_\varepsilon+K$ share a
complex Wiener path. Joint Gaussian step convolutions use the two
linear rates and their exact cross-covariance. Modes outside this band
are independent between the models.

On 1,024 paths per row, measure the defect of $U/\varepsilon$ relative
to the exactly interpolated and modulated amplitude. S₂ is the root
mean square of the maximum spatial and temporal defect magnitude. R₂
uses the maximum over time of its spatial mean square and is diagnostic.
The [sizing record](../../validation/preregistrations/issue-190b.md#2026-12-13-addendum-stage-a-sizing-disclosure) gives the per-rung pilot and production relative standard errors.

| ε | Swift–Hohenberg points | Ginzburg–Landau points | S₂ | R₂ |
| ---: | ---: | ---: | ---: | ---: |
| 0.2 | 160 | 40 | 0.615664 | 0.201854 |
| 0.1 | 320 | 80 | 0.454931 | 0.129363 |
| 0.05 | 640 | 160 | 0.331948 | 0.084046 |
| 0.025 | 1280 | 320 | 0.242098 | 0.056330 |

The adjacent S₂ ratios have joint 99% upper bounds 0.745, 0.735 and 0.734.
The log–log slope over ε = 0.1, 0.05 and 0.025 is 0.455, with
a one-sided 99% lower bound of 0.451. The diagnostic R₂ slope
over the same rungs is 0.600.

At ε = 0.025, doubling the physical grid changes S₂ by +0.04% and
halving the time step changes it by −0.02%. The change from doubling the
amplitude grid is below 0.01% in magnitude. All three comparisons use
the baseline points, times and amplitude band.
Changing the observation set as well gives +1.07%, +2.70% and
+9.98%. The observation set fixes the measured S₂ constant for the
registered rate study. Keeping it fixed isolates refinement of the
discrete dynamics.

The [revised text](https://www.hairer.org/papers/AmplLarge.pdf) uses
Theorem 1.1, equation (1.5) and Definition 3.4. The August 2004 arXiv v1
uses Theorem 1.2, equation (1.3) and Definition 3.2. The continuum estimate
bounds the physical supremum error for suitable joint noise realisations.
The numerical ladder measures a discrete supremum.
[Study registration](../../validation/preregistrations/issue-190b.md).

### Newell–Whitehead–Segel roll amplitude

**New in 0.6.1.** This experimental preset describes rolls
along the first axis on a square periodic grid in $(X,Y)$. The real and
imaginary channels of $A$ use the generator
$\mu+4(\partial_X-(i/2)\partial_Y^2)^2$ and the pointwise cubic $-g|A|^2A$,
with $g=3$ by default. The two-channel Fourier block has diagonal
$d=\mu-4q^2-p^4$ and off-diagonal entries $-4iqp^2$ and $4iqp^2$.
The odd first-axis term vanishes at its Nyquist index.

The shared spectrum $s(k)$ gives $q_C(k)=\sigma^2s(k)$ and
$q_R(k)=q_C(k)/2$ in either real channel. With `g=0` and $\mu<0$,
the stationary modal covariance is $-q_R(k)(2B_k)^{-1}$ for block $B_k$.
The exact linear convolution gives the one-step covariance. The
[public-path gates](../../tests/test_stochastic/test_newell_whitehead_segel.py)
check both laws, interference between channels, deterministic parity,
realness, replay and coarsening.

Along the weakly damped parabola $q\approx-p^2/2$, the Matérn power
decays as $|p|^{-4\alpha_{\mathrm{noise}}}$, so the stationary linear
sum requires $\alpha_{\mathrm{noise}}>1/4$. The preset warns at or below
that threshold. The cubic is a finite-grid update without
renormalisation. Related renormalised equations have different
operators and hypotheses. [Da Prato and Debussche (2003)](https://doi.org/10.1214/aop/1068646370) ·
[Hoshino, Inahama and Naganuma (2017)](https://doi.org/10.1214/17-EJP125).

The formal slow variables $X=\varepsilon x$ and $Y=\sqrt{\varepsilon}\,y$
map a square of side $L$ to a physical Swift–Hohenberg box of
$L/\varepsilon \times L/\sqrt{\varepsilon}$. Exponax steppers use square
boxes, which precludes an end-to-end two-dimensional comparison at
these scales. The [one-dimensional envelope diagnostic](#real-ginzburglandau-amplitude)
illustrates modulation. The one-dimensional stochastic theorem uses
its own assumptions and joint noise realisations.
[Newell and Whitehead (1969)](https://doi.org/10.1017/S0022112069000176) ·
[Segel (1969)](https://doi.org/10.1017/S0022112069000127) ·
[Cross and Hohenberg (1993)](https://doi.org/10.1103/RevModPhys.65.851) ·
[Blömker, Hairer and Pavliotis (2005)](https://doi.org/10.1007/s00220-005-1368-8).

::: exponax_spde.StochasticNewellWhiteheadSegel

### Complex Ginzburg–Landau amplitude

**New in 0.6.1.** This experimental periodic preset advances
two real channels for $A=u+iv$ in one through three dimensions. Its
generator is $\mu+(1+i\alpha)\Delta$ and the reaction is
$-g(1+i\beta)|A|^2A$, with $g=1$ by default. It uses exponential
Runge–Kutta drift orders 1–4 and an exact linear additive kick. The
deterministic order does not imply the same stochastic order.

The shared spectrum $q(k)$ and scalar `sigma` give complex forcing rate
$q_C(k)=\sigma^2 q(k)$. Each real channel carries $q_R(k)=q_C(k)/2$.
A single mean switch controls both channels. In the linear limit
`g=0` with $\mu<0$, the complex stationary power is
$q_C(k)/[2(|k|^2-\mu)]$ and the lag correlation is
$\exp[(\mu-|k|^2-i\alpha|k|^2)\tau]$. Joint raw-rFFT replay uses matrix
weights when coarsening. The block kernel stays internal.

For Matérn forcing with exponent $\alpha_{\mathrm{noise}}\le d/2-1$
in $d\ge2$, the preset warns about rough forcing. The finite-grid cubic
has no renormalisation. [Hoshino, Inahama and Naganuma (2017)](https://doi.org/10.1214/17-EJP125).

The [verification tests](../../tests/test_stochastic/test_complex_ginzburg_landau.py)
cover the linear law, deterministic plane waves and the sideband growth
test on both sides of the Benjamin–Feir boundary. The shorter sideband
outside the long-wave band is diagnostic.
[Lange and Newell (1974)](https://doi.org/10.1137/0127034) ·
[Aranson and Kramer (2002)](https://doi.org/10.1103/RevModPhys.74.99).

The [block checks](../../tests/test_stochastic/test_block_linear.py)
use independent augmented exponentials and covariance quadrature.
Construction evaluates the two-by-two exponential and the exponential
integrator coefficients, including the confluent limit. It samples
the integrated covariance with a positive semidefinite square root.
[Van Loan (1978)](https://doi.org/10.1109/TAC.1978.1101743) ·
[Kassam and Trefethen (2005)](https://doi.org/10.1137/S1064827502410633) ·
[Higham (2008)](https://doi.org/10.1137/1.9780898717778) ·
[Hochbruck and Ostermann (2010)](https://doi.org/10.1017/S0962492910000048) ·
[Al-Mohy and Higham (2011)](https://doi.org/10.1137/100788860).

::: exponax_spde.StochasticComplexGinzburgLandau

### Finite-lattice Wick drifts

**New in 0.6.1.** The experimental counterterm computes the
stationary point variance of the stable reference
$-\nu|k|^2-m$, with $\nu,m>0$ and volume $L^d$. In the real
$L^2$-orthonormal Fourier basis, divide the sum of modal powers
$\sigma^2 q_k/[2(\nu|k|^2+m)]$ by $L^d$. The zero and even Nyquist
planes along the compressed last FFT axis have multiplicity one.
Every interior plane has multiplicity two. The mean switch controls
DC. The cutoff is the entire Cartesian Fourier grid for $N$ points
per axis on $[0,L)^d$, independently of the cubic mask.

In two dimensions the divergent part is $\sigma^2q_\infty\ln N/(4\pi\nu)$
at fixed $L$ for the square cutoff. The power limit $q_\infty$ is one
for white Matérn and zero for decaying Matérn, Band and Modes. In one
dimension the divergent part is zero. The finite part is the variance
minus the divergent part. In three dimensions both parts are `None`
because Wick ordering alone is insufficient. The linear variance is
still available.

```python
from math import pi

import exponax_spde as spde

noise = spde.noise.Matern(0)
reference = spde.lattice_counterterm(
    diffusivity=0.5,
    mass=1.0,
    num_spatial_dims=2,
    domain_extent=2 * pi,
    num_points=32,
    sigma=0.3,
    noise_spectrum=noise,
    mean_noise=False,
)
# For white forcing, the record splits variance into the logarithmic
# term (divergent_part) and the remainder (finite_part).
c_n = reference.variance
stepper = spde.StochasticAllenCahn(
    2,
    2 * pi,
    32,
    1 / 32,
    diffusivity=0.5,
    sigma=0.3,
    noise_spectrum=noise,
    mean_noise=False,
    use_taming=False,
    wick_variance=c_n,
)
```

Alternatively, pass a periodic unreflected additive Allen–Cahn or
diffusion stepper to the helper for its geometry and forcing. Specify
the stable reference diffusivity and mass in either form. For a
circular complex amplitude, use the explicit total complex forcing
rate: $\sigma^2q_k$ is the sum of the two real-channel rates and
$c_N=\mathbb E|A|^2$.

In Allen–Cahn the cubic acts on the dealiased field, while the Wick
correction $+3\lambda c_N$ shifts the linear symbol on every mode.
For white noise in two dimensions, the full-grid variance $c_N$
exceeds the masked variance $c_{\mathrm{mask}}$. At a fixed per-axis
retained fraction $f$, the extra Wick subtraction is
$c_N-c_{\mathrm{mask}}\approx\sigma^2\ln(1/f)/(4\pi\nu)$ at large $N$.
This gives a finite additional mass shift
$+3\lambda(c_N-c_{\mathrm{mask}})$. The full-grid choice remains
a valid finite renormalisation.

The [exponax 0.2.1 mask](https://github.com/Ceyron/exponax/blob/440082404ccc1d8906c6ea66382edf2f202e66bd/exponax/_spectral.py#L331-L338)
cuts each axis separately. With a configured fraction $f$ the
[inclusive cutoff](https://github.com/Ceyron/exponax/blob/440082404ccc1d8906c6ea66382edf2f202e66bd/exponax/nonlin_fun/_base.py#L62-L71)
is $K=\lfloor f\lfloor N/2\rfloor-1\rfloor$. For $K\ge 1$ below the
original Nyquist frequency, a grid with $2K+1$ points per axis counts
both signs of the outer mode. An even replacement grid counts its
Nyquist mode once. Keep the physical box and the forcing parameters
fixed. For the white reference above with $N=32$ and the half-rule mask,
$K=7$ and the exact masked variance is

```python
c_mask = spde.lattice_counterterm(
    diffusivity=0.5,
    mass=1.0,
    num_spatial_dims=2,
    domain_extent=2 * pi,
    num_points=15,
    sigma=0.3,
    noise_spectrum=noise,
    mean_noise=False,
).variance
```

**Core since 0.7.0.** The public `LatticeCounterterm` record describes a finite Gaussian
reference. Validation of the experimental Wick drift is separate.

::: exponax_spde.lattice_counterterm

::: exponax_spde.LatticeCounterterm

The real and complex amplitude presets use $|A|^2A-2c_N\,A$, with
coefficient $-g(1+i\beta)$ in the complex preset. The linear correction
enters propagation and noise integration. Allen–Cahn supports untamed
additive exponential time differencing orders 1–4, and the amplitude
presets support the same drift orders. These options cover one and two
dimensions. Wick ordering alone is insufficient in three dimensions.
The degenerate roll symbol has no established Wick renormalisation.

The [verification tests](../../tests/test_stochastic/test_wick.py)
compare the finite sum, stationary Gaussian laws and shifted
one-step update against independent references. The nonlinear
diagnostic measures $\mathbb E[u^2]-c_N$ with each drift. A fit across
$N=16,32,64$, weighted by inverse squared standard errors, gives
$-0.00191\pm0.00032$ per doubling for the plain drift and
$+0.00114\pm0.00033$ for Wick. The uncertainties are one standard
error. Both drifts vary with resolution in this descriptive comparison
at one time step. No continuum convergence is established.
[Hairer, Ryser and Weber (2012)](https://doi.org/10.1214/EJP.v17-1731)
proved triviality for the unrenormalised two-dimensional equation in
the limit of removed spatial regularisation at fixed noise intensity.
[Da Prato and Debussche (2003)](https://doi.org/10.1214/aop/1068646370) ·
[Hoshino, Inahama and Naganuma (2017)](https://doi.org/10.1214/17-EJP125) ·
[Hairer (2014)](https://doi.org/10.1007/s00222-014-0505-4) ·
[Catellier and Chouk (2018)](https://doi.org/10.1214/17-AOP1235).

### Oregonator

**New in 0.6.1.** The experimental periodic preset integrates
the two-variable Tyson–Fife model in one to three dimensions.

$$
\begin{aligned}
\partial_t u &= D_u\Delta u +
  \epsilon^{-1}\bigl[u-u^2-(fv+\phi)(u-q)/(u+q)\bigr], \\
\partial_t v &= D_v\Delta v + u-v.
\end{aligned}
$$

The excitable defaults are `epsilon=0.05`, `f=2.5`, `q=0.002`,
`diffusivity=(1, 1)` and `phi=0`. The time and diffusion units follow
the two-variable wave model. Constant non-negative `phi` enables
photosensitivity.
[Tyson and Fife (1980)](https://doi.org/10.1063/1.440418) ·
[Keener and Tyson (1986)](https://doi.org/10.1016/0167-2789(86)90007-2) ·
[Krug, Pohlmann and Kuhnert (1990)](https://doi.org/10.1021/j100375a021) ·
[Kiss et al. (2003)](https://doi.org/10.1039/B308315B).

At the positive homogeneous equilibrium $(s,s)$, the per-mode block is
the reaction Jacobian minus the diagonal diffusion. The exponential
Runge–Kutta stages integrate the remaining nonlinear reaction. If the
illuminated system has several positive equilibria, the largest centres
the step. The state and supplied increments retain the package's usual
physical and raw Fourier conventions.

The noise is additive with independent channel amplitudes and a shared
spatial spectrum. The per-mode forcing matrix is the spectral power
times $\mathrm{diag}(\sigma_u^2,\sigma_v^2)$. The exact linear
convolution supports replay and weighted coarsening. In two and three
dimensions, the regularity screen warns if an active channel lacks
positive linear regularity. The Matérn exponent must exceed $d/2-1$
with diffusion and $d/2$ without diffusion. No renormalisation theory
is established for the rational reaction. An input, reaction stage or
output with $u\le -q$ produces NaN. Additive forcing can leave the
positive concentration region. The preset applies no clipping or
taming.

Under-resolved steep fronts can trigger the NaN guard even in a
deterministic run. In the registered one-dimensional pulse diagnostic
on a periodic box of length 48, the run at $N=512$ and $h=1/400$
returned NaN after 157 finite steps. At $N=4096$ and the same step
size, the pulse did not cross either sensor. The measured speed
stabilised near 5.956 as $h$ fell from $1/800$ to $1/1600$ at $N=4096$,
and as $N$ rose from 1024 to 4096 at $h=1/1600$. Use these resolutions
as guidance for that fixture and refine both the grid and the time step
to check a new setup.

The tests compare the linear tangent and stationary covariance with
independent references. Pulse-speed refinement and the
[Oregonator Hopf reduction](../reductions.md#oregonator-hopf) are
diagnostics. The latter uses a projected cubic with centre-manifold
corrections and confines formal Hopf scaling to the small-cycle side
of the measured amplitude-growth bracket.
[Kuramoto (1984)](https://doi.org/10.1007/978-3-642-69689-3) ·
[Ipsen, Kramer and Sørensen (2000)](https://doi.org/10.1016/S0370-1573(00)00062-4) ·
[Krupa and Szmolyan (2001)](https://doi.org/10.1006/jdeq.2000.3929).

::: exponax_spde.StochasticOregonator

#### Stiff reaction splitting

**New in 0.8.0 (unreleased).** The experimental split scheme applies two
pointwise reaction half steps around exact Ornstein–Uhlenbeck diffusion. Use
`scheme="strang"` with `order=2`. The reaction runs on the physical grid
without a dealiasing mask. A single supplied increment belongs to the
diffusion operator, and coarsening uses that same operator. ETDRK kicks
include the homogeneous reaction block and require their own scheme.

With $g=(fv+\phi)/(u+q)$ the reaction reads

$$
\epsilon u_t=(u+qg)-(u+g)\,u,\qquad v_t=u-v .
$$

Each half step integrates these production and loss terms with the
second-order α-QSS predictor–corrector of Mott, Oran and van Leer (2000),
Eqs. (31)–(34) with the rational weight (39). With frozen production $P$ and
loss rate $R$ over a substep $\tau$, both stages take the form

$$
y^+=E(\tau R)\,y+\frac{1-E(\tau R)}{R}\,P,\qquad
E(z)=\frac{12\,[(z-5)^2+5]}{360+240z+72z^2+12z^3+z^4}\approx e^{-z}.
$$

Since $0<E\le1$ for $z\ge0$, the reaction keeps non-negative concentrations
non-negative at any substep length and stays away from the pole at $u=-q$.
The original paper proves A-stability for linear equations only, and accuracy
still needs short substeps. The number of substeps per half step defaults to at least
four, with substep length at most $\epsilon/32$. Supply a positive integer
as `reaction_substeps` when `dt` or `epsilon` is traced. Constant light is
supported. Supplied light raises `ValueError`. Additive noise can still push
a concentration below zero. A state that reaches $u\le-q$ gives NaN.

On the registered deterministic excitation fixture, the temporal order
falls from two to about one for steps above about $\epsilon/10$.
ETDRK4 is more accurate wherever its step is stable. At $\epsilon=0.05$,
the split's maximum error at $h=0.02$ was $9.63\times10^{-3}$, while
ETDRK4 was finite at $h=0.00125$ and returned NaN at $h=0.0025$.
This scheme claims no strong order with noise. Use a separately justified
weak order for Richardson extrapolation or multilevel bias estimates.
[α-QSS](https://doi.org/10.1006/jcph.2000.6605) ·
[Stiff splitting](https://ir.cwi.nl/pub/4597) ·
[Registered gates](https://github.com/GVourvachakis/exponax-spde/blob/main/validation/preregistrations/issue-192.md)

#### Log-normal illumination

**New in 0.7.0.** For the one-dimensional periodic
Oregonator, `OregonatorLightProcess` supplies the positive finite-grid
field $\phi=m\exp(G-\mathrm{Var}(G)/2)$. The point variances of the
listed Fourier modes add to $\mathrm{Var}(G)$. Each pair of sine
and cosine coordinates shares the same variance weight and all
coordinates share the correlation time. The field has mean $m$ and
covariance $m^2\,\mathrm{expm1}(C_{ij}(\tau))$, where $C$ is the
finite-grid covariance of $G$. The light enters the photosensitivity
coefficient as a random function of time. This uses finite correlation
time and makes no white-in-time light claim.
[Alonso et al. (2001)](https://doi.org/10.1103/PhysRevLett.87.078302).

Set the stepper's constant `phi` to the mean light. The block and
equilibrium remain centred there, and both second-order exponential
time-differencing Runge–Kutta stages evaluate the difference from the
mean at the left endpoint. `step_with_light` accepts a single physical
grid field for replay, using the same additive-noise key. Negative or
non-finite supplied light returns NaN in both channels. The regular
`step` continues to use constant light.

```python
import jax
import jax.numpy as jnp
import exponax_spde as spde

stepper = spde.StochasticOregonator(1, 2 * jnp.pi, 16, 1 / 128, phi=0.002)
light = spde.OregonatorLightProcess(
    correlation_time=0.25, mode_variances=(0.01, 0.02, 0.01)
)
initial = jnp.broadcast_to(jnp.asarray(stepper.equilibrium)[:, None], (2, 16))
rollout = jax.jit(spde.oregonator_light_rollout(stepper, light, 32))
states, coordinates = rollout(initial, None, jax.random.key(0))
```

The two histories share saved times. The helper stages left-point fields
in blocks of at most 32 steps before advancing the chemistry. With a saved
state at every time, reconstruct each left-point field from the corresponding
coordinates using `light.field`. Replay step $n$ using
`jax.random.fold_in(jax.random.fold_in(key, 2), n)`. Successive calls to
compiled `step_with_light` reproduce the helper bit for bit. Replay compiled
inside another loop may differ in the last bit. With zero mean or
zero power in all light modes, the helper uses the existing step.
The highest light mode must be strictly below half the grid size.

The [registered checks](https://github.com/GVourvachakis/exponax-spde/blob/main/validation/preregistrations/issue-221.md)
cover the supplied-light replay, constant-light limits, analytic light
moments and independent deterministic references. See the
[validation evidence](../validation_summary.md). For the registered bump
and probes the deterministic constant-light failure threshold was
bracketed at $[0.03433398,0.03433984]$. The upper endpoint defines
the light levels for the pulse diagnostic. Kiss et al. report a
travelling-pulse saddle-node at $0.03401$. The stochastic time-refinement
diagnostic gave an endpoint RMS slope of 1.122 (paired 99% interval
[1.081, 1.165]). Across the four illumination levels, the estimated
probability of ordered passage through both probes decreased from 0.554
to 0.107 in 3,664 paths. The highest illumination level exceeded 4%
relative standard error for crossing probability at the study's CPU limit.
The comparisons describe this fixture and the registered observation window.
[Kiss et al. (2003)](https://doi.org/10.1039/B308315B).

::: exponax_spde.OregonatorLightProcess

::: exponax_spde.oregonator_light_rollout
