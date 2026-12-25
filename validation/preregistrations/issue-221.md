# #221 preregistration — log-normal illumination for the Oregonator

Registered 2026-12-21 (Europe/Athens) against main
`303ff6e59ae91dfa1c05ef67884dd601d23be503` before sampling. The fixtures are
periodic and one-dimensional. Primary gates use the locked CPU float64
environment. Rounds 117 and 118 revised the plan on 2026-12-21, before
sampling. A gate failure is a specification error. Changes after sampling
require a dated addendum and fresh keys. The preregistration
follows the package's distinction between [acceptance checks and
diagnostics](https://gvourvachakis.github.io/exponax-spde/validation_summary/).

## Model

Extend the existing
[StochasticOregonator](https://github.com/GVourvachakis/exponax-spde/blob/v0.6.1/exponax_spde/stepper/_oregonator.py)
under D48 and D56. With the existing Tyson–Fife variables, the activator
reaction is

```math
R_u(u,v,\phi)=\epsilon^{-1}
\left[u-u^2-fv\frac{u-q}{u+q}-\phi\frac{u-q}{u+q}\right],
\qquad R_v(u,v)=u-v .
```

The illumination occupies the existing photosensitivity term.
Its coefficient depends on the activator, so the fluctuations enter
as parametric noise. Diffusion and the existing additive chemical
noise retain their roles. Set the additive chemical forcing
amplitudes to zero in all fixtures below to isolate illumination.
Use the existing pole policy at $u\le -q$ for inputs, reaction stages
and accepted outputs. Invalid states produce NaN.
[Tyson and Fife (1980)](https://doi.org/10.1063/1.440418),
[Krug, Pohlmann and Kuhnert (1990)](https://doi.org/10.1021/j100375a021),
[Alonso et al. (2001)](https://doi.org/10.1103/PhysRevLett.87.078302).

## Finite-grid illumination law

Let $x_j=jL/N$ and $\theta_j=2\pi x_j/L$. Use $m_j=m=0.002$ for
the primary law and replay fixtures. Let $Z_0,Z_{1c},Z_{1s},Z_{2c},Z_{2s}$
be independent stationary, unit-variance Ornstein–Uhlenbeck coordinates,
with the common correlation time $\tau_c=1/4$. Form

```math
G(x,t)=\sqrt{0.01}Z_0(t)+\sum_{k=1}^2\sqrt{v_k}
\left[ Z_{kc}(t)\cos(2\pi kx/L)+Z_{ks}(t)\sin(2\pi kx/L)\right],
\qquad (v_1,v_2)=(0.02,0.01).
```

These weights specify the physical point covariance directly. Each sine
and cosine pair contributes $v_k$ to the point variance. The stationary
variance is $s^2=0.04$. For a step $\Delta$, initialise each coordinate
as $N(0,1)$ and update it by
$Z_{n+1}=a_\Delta Z_n+\sqrt{-\mathrm{expm1}(-2\Delta/\tau_c)}\thinspace\xi_n$
with $a_\Delta=e^{-\Delta/\tau_c}$ and independent standard normal
$\xi_n$. The exact finite-grid covariance at lag $\ell$ is

```math
 C_{ij}(\ell)=e^{-|\ell|/\tau_c}
 \left[0.01+0.02\cos(\theta_i-\theta_j)+0.01\cos(2(\theta_i-\theta_j))\right].
```

Set $\phi_i=m_i\exp(G_i-s^2/2)$. The Gaussian exponential moment gives
$E[\phi_i]=m_i$ and
$\mathrm{Cov}(\phi_i(t),\phi_j(t+\ell))=m_i m_j\thinspace\mathrm{expm1}(C_{ij}(\ell))$.
Use a zero field for $m=0$ and constant $m$ for zero modal variance.

For $\tau_c>0$ the light is a continuous random coefficient in a
reaction term integrated against time. Solve the resulting random PDE
path by path. The illumination itself introduces no Itô or Stratonovich
integral. A limit with white-in-time illumination would require a
separate Wong–Zakai analysis, including the scaling and any
Stratonovich correction. The fixtures here keep $\tau_c/h\ge16$.
[Wong and Zakai (1965)](https://doi.org/10.1214/aoms/1177699916).

## Time discretisation and coupled refinement

Use the left-point light $\phi(x,t_n)$ at both reaction evaluations of
the existing order-2 exponential time-differencing Runge–Kutta step.
Keep the linear block and equilibrium centring at the spatially
constant reference $m$. In both stages the existing nonlinear remainder
at $m$ gains $(\phi(x,t_n)-m)b(u)$, where
$b(u)=-\epsilon^{-1}(u-q)/(u+q)$ in the activator channel. Evaluate this
product on the collocation grid using the existing state dealiasing
convention. Advance the light to the next grid time with the exact OU
transition. The constant-light limit uses the same constant-$`m`$ path
as the existing stepper.

For any fixed finite spatial grid, on a bounded trajectory separated
from the pole, the drift is Lipschitz in the state and illumination.
A sample path of $\phi$ is Hölder of any exponent $0<\alpha<1/2$ on
a compact time interval. Over a step the frozen-light perturbation
contributes a state error bounded by a trajectory-dependent constant
times $\int_0^h s^\alpha\thinspace ds=O(h^{1+\alpha})$. Smooth autonomous
reaction stepping on the frozen field contributes $O(h^3)$ locally.
A discrete Grönwall bound then gives the worst-case pathwise
$O(h^\alpha)$ estimate on the pole-separated interval. The random
ordinary differential equation references develop pathwise methods
for time dependence with Hölder regularity. For smooth deterministic
forcing the same freezing argument with $\alpha=1$ gives first order.
[Grüne and Kloeden (2001)](https://doi.org/10.1023/A:1021995918864),
[Kloeden and Jentzen (2007)](https://doi.org/10.1098/rspa.2007.0055).

For the specific OU driver, the augmented fixed-grid state $(y,Z)$ is
an SDE with constant additive Brownian coefficients in the OU coordinates
and zero diffusion coefficients in the chemical coordinates. This is
the light-only system used by D1. Compare exact OU updates on the same
Wiener path. Write $F(y,Z)$ for the full semidiscrete chemistry drift
and $\mathcal L$ for the augmented generator. Apply Itô's formula to
$F$, then integrate in time. The frozen-light defect has an ordinary
term $\int_0^h (h-r)\mathcal L F\thinspace dr$ and a martingale term with
integrand $(h-r)D_ZF\thinspace\Sigma_{\rm OU}$. The first has conditional
mean $O(h^2)$ and the second has zero conditional mean and variance
$O(h^3)$. The smooth ETDRK2 step at fixed light contributes $O(h^3)$.
Thus the local conditional mean is $O(h^2)$ and the conditional
root-mean-square defect is $O(h^{3/2})$.

Milstein's fundamental theorem gives global mean-square order one
under the global Lipschitz and smoothness conditions for this estimate.
Here apply the argument to smooth globally Lipschitz extensions
agreeing on bounded sets separated from the pole, including bounded
OU coordinates. The weighted martingale estimate also bounds the
conditional $L^p$ defect by $O(h^{3/2})$ on the extension for each finite
$p\ge2$. The accumulated martingale defects have maximal $L^p$ norm
$O(h)$, while the accumulated conditional means have norm $O(h)$ by
stability and discrete Grönwall. The all-moment grid-error bound then
gives pathwise order $1-\eta$ for any $\eta>0$ by Kloeden and
Neuenkirch. Localise both statements to paths on which the true and
numerical states stay in such a bounded, pole-separated set. This
predicts RMS order one for D1, which remains diagnostic.
[Milstein (1988)](https://doi.org/10.1137/1132113),
[Kloeden and Neuenkirch (2007)](https://doi.org/10.1112/S1461157000001388).

Generate the finest OU skeleton once for each path. The coarser runs
read it at identical physical times. Equivalently, two fine-step
unnormalised innovations $\eta_1,\eta_2$ coarsen to
$a_{h/2}\eta_1+\eta_2$ with variance $1-a_h^2$. Share the stationary
initial coordinates across levels and share phases across illumination
levels in the pulse diagnostic.

## Approved public interface (D61)

> D61: The #221 log-normal light uses interface option B from the PR #235 preregistration, amended as follows. OregonatorLightProcess takes correlation_time and mode_variances, the point variances of modes 0 to K with K < N/2, and is one-dimensional; step_with_light and oregonator_light_rollout raise ValueError in other dimensions. Negative or non-finite supplied light yields NaN, as at the pole. The helper derives its keys by the registered convention: tag 0 for the stationary draw, tag 1 and the step index for OU innovations, tag 2 and the step index for additive chemistry noise. A helper run and a supplied-light replay of its recorded fields therefore agree bit for bit. When stepper.phi is zero or every mode variance is zero, the helper calls the existing step; step_with_light with a constant field equal to stepper.phi matches step to round-off. step(u, key) keeps its constant-light meaning.

The light process synthesises fields on a one-dimensional periodic grid.
The sequence `mode_variances` contains the point-variance contributions
of modes $0,\ldots,K$ in the basis above. The real Ornstein–Uhlenbeck (OU)
state has shape $(1+2K,)$, with one coordinate for mode zero and one
cosine–sine pair per positive mode. The registered fixture has $K=2$
and five coordinates. The process stores the fixed configuration and
`field` raises `ValueError` unless $K<N/2$ for the supplied `num_points`.
The rollout applies the same grid check when constructed. The existing
Oregonator constructor retains its signature.

```python
class OregonatorLightProcess:
    def __init__(
        self,
        *,
        correlation_time: float,
        mode_variances: Sequence[float],
    ) -> None: ...
    def stationary_state(self, *, key: PRNGKeyArray) -> Array: ...
    def advance(self, z: Array, dt: float, *, key: PRNGKeyArray) -> Array: ...
    def field(self, z: Array, *, mean: float, num_points: int) -> Array: ...


class StochasticOregonator:
    @property
    def phi(self) -> float: ...
    def step(self, u: Array, *, key: PRNGKeyArray) -> Array: ...
    def step_with_light(
        self,
        u: Array,
        light: Array,
        *,
        key: PRNGKeyArray,
    ) -> Array: ...


def oregonator_light_rollout(
    stepper: StochasticOregonator,
    light_process: OregonatorLightProcess,
    num_steps: int,
    *,
    include_init: bool = True,
    stride: int = 1,
) -> Callable[[Array, Array | None, PRNGKeyArray], tuple[Array, Array]]: ...
```

The returned callable takes `(u_init, z_init, key)`. With `z_init=None`
it draws the stationary coordinates from the tag-0 key. An explicit
`z_init` starts the light from those coordinates. The scan carries
the $(2,N)$ chemical field and the separate OU state, and returns
their histories at the same saved times. For zero-based step index
$n$, derive keys from the path key using `jax.random.fold_in`.

| Use | Key |
| --- | --- |
| Stationary OU state | `fold_in(key, 0)` |
| OU innovation for step `n` | `fold_in(fold_in(key, 1), n)` |
| Additive chemical noise for step `n` | `fold_in(fold_in(key, 2), n)` |

For nondegenerate light, construct the physical field from $Z_n$ and
`stepper.phi`, use it in `step_with_light` for both left-point stages
with the tag-2 step key, then advance $Z_n$ with the tag-1 step key.
With `include_init=True` and `stride=1` the saved OU states give every
left-point field. Replay those fields with the same tag-2 keys and
the same initial chemical state to reproduce the helper's chemical
history bit for bit.

Choose the chemical branch at trace time from the fixed mean and
modal configuration. If `stepper.phi == 0` or all mode variances are
zero, the helper calls the existing `step` with the tag-2 step keys.
Replay of these special cases uses that same branch. A direct
`step_with_light` with a constant field equal to `stepper.phi` agrees
with `step` to round-off on the same keys.

`step_with_light` takes a physical light field of shape $(N,)$.
Any negative or non-finite entry makes the complete chemical output
NaN, as at the pole. Both `step_with_light` and construction of
`oregonator_light_rollout` raise `ValueError` for an Oregonator with
spatial dimension other than one.

`step(u, key=key)` and `stepper(u, key=key)` retain their
constant-light meaning at `stepper.phi`. The current
`stochastic_rollout` and `stochastic_ensemble_rollout` continue to
use that two-channel path. To form a log-normal light ensemble,
batch the coupled callable over independent path keys, with one
stationary draw per path unless supplying a separate OU start for
each path. This preserves the existing Fourier increment shape.
[Oregonator stepper](https://github.com/GVourvachakis/exponax-spde/blob/v0.6.1/exponax_spde/stepper/_oregonator.py),
[rollout and ensemble code](https://github.com/GVourvachakis/exponax-spde/blob/v0.6.1/exponax_spde/_rollout.py),
[JAX key derivation](https://docs.jax.dev/en/latest/_autosummary/jax.random.fold_in.html).

## PASS gates

Unless specified below, use $\epsilon=0.1$, $f=3$, $q=0.002$,
$D_u=D_v=1$, $N=16$, $L=2\pi$, $h=1/128$, additive forcing zero,
order 2 and half-rule dealiasing. Initialise the chemical state at the
homogeneous positive equilibrium for the reference $m$ with
$(0.0002\cos(2\pi x/L),-0.0001)$ added to $(u,v)$.
When comparing independent implementations at round-off, use the
maximum absolute error divided by the maximum absolute reference
value and require at most $10^{-12}$. A zero reference requires
exact zero.

| Gate | Fixture and verdict |
| --- | --- |
| L1. Replay | Use root key 221160101 for 32 steps at positive $m$ with nonzero modal variance. Require two helper runs to give identical finite light and chemical arrays bit for bit. Replay the recorded left-point fields with `step_with_light` and the same tag-2 step keys. Require the helper and supplied-light replay to agree bit for bit at every step. |
| L2. Zero light | With $m=0$ and nonzero Gaussian weights, require exact zero at every light grid point. Compare the helper taking the trace-time branch with the existing dark stepper over 32 steps, using the same tag-2 step keys from 221160102. Require bitwise agreement. Centre both chemical states at the dark equilibrium before adding the same perturbation. |
| L3. Zero Gaussian variance | At $m=0.002$ set all modal weights to zero. Require the exact constant field $m$ and compare the helper taking the trace-time branch with the existing constant-light stepper bit for bit over 32 steps. Using the same tag-2 step keys from 221160103 and the same initial state, also run 32 steps with `step_with_light` supplying the constant field `stepper.phi`. Require agreement with the existing `step` history at every step within the registered $10^{-12}$ normwise bound. |
| L4. Representable light | Check all grid values of the L1 trajectory and every recorded field in L5 for strictly positive finite light. Also use deterministic modal coordinate vectors from the 32 vertices of $[-6,6]^5$, with $m=0.002$, and require positive finite light at each point. The triangle inequality bounds the exponent on these vertices by $\pm6(0.1+2\sqrt{0.02}+0.2)-0.02$. |
| L5. Light moments | Use the ten comparisons and rules in the next section. Targets come from the analytic finite-grid law. |
| L6. Deterministic forcing | Use the independent smooth-light reference below. Check the first-order error bound and pole clearance. |
| L7. Pole | Replay a positive spatially constant light $m$, with additive forcing zero. Start from the safe homogeneous equilibrium and then repeat with activator exactly $-q$ or $-2q$ at one point. Use key 221160104. The safe control must be finite and the invalid steps must return all NaN on both exact repeats. |
| L8. Spatial forcing | Supply $\phi(x)=m(1+\cos(2\pi x/L)/4)$ for one step from the homogeneous equilibrium at $m$. Compare the complete chemical state with the NumPy Fourier step oracle below. The reference cosine coefficient of the activator at $k=1$ must exceed $10^{-12}$ in absolute value, using the coefficient $2\thinspace\mathrm{Re}(\hat u_1)/N$. |
| L9. Invalid supplied light | Start from the safe homogeneous equilibrium at $m$. Check that the constant field $m$ gives a finite step. Replace its first entry in turn by $-m$, NaN, $+\infty$ and $-\infty$. Use key 221160107 for the control and each replacement with additive forcing zero. Require every entry of both chemical channels to be NaN in each invalid case. |
| L10. One-dimensional scope | Construct the constant-light Oregonator in two dimensions with the registered $N$ per axis. Require both construction of `oregonator_light_rollout` for this stepper and a `step_with_light` call with a constant $(N,N)$ field on the homogeneous equilibrium to raise `ValueError` for the dimension. Use key 221160108 for the step. The light-process constructor has no grid-size argument. Require `field` with $K=2$, $N=4$ and a zero OU state to raise `ValueError` for the mode bound. |

### L5 statistics and multiplicity

Use 163,840 independent paths in chunks of 2,048, with root key
221160105. Draw the stationary coordinates and advance them at the
registered $h$ to the two lags $1/8$ and $1/4$. Gate four means at both
locations $0,L/8$ and times $0,1/4$. Gate six covariances for
$(i,j)=(0,0)$ and $(0,N/8)$ at lags $0,1/8,1/4$. One vector of these
ten observables comes from each whole path. Use the theoretical $m$
for centring each covariance product.

Before those statistical draws, use eight replay paths with separate
root key 221160106. Generate the five initial normal coordinates and
32 vectors of normal innovations with the registered key convention.
Supply the same arrays to the light update and an independent NumPy
oracle. Set $a=\exp(-h/\tau_c)$ and
$\eta_n=\sqrt{1-\exp(-2h/\tau_c)}\thinspace\xi_n$ in float64. Reference each
step by the direct weighted sum
$Z_n=a^n Z_0+\sum_{j=0}^{n-1}a^{n-1-j}\eta_j$.
Compare the complete five-coordinate array and reconstructed light
array at every time $0\le n\le32$ to the round-off bound. This
deterministic comparison includes the steps between the L5
statistical observations.

For $X=\phi_i/m_i$ and $Y=\phi_j/m_j$ at the chosen lag, let
$c=C_{ij}(\ell)$ and define

```math
 M(a,b)=E[X^aY^b]
 =\exp\left[\tfrac12s^2\{a(a-1)+b(b-1)\}+ab\,c\right].
```

The means have coefficient of variation
$\sqrt{\mathrm{expm1}(s^2)}$. The covariance product divided by
$m_i m_j$ has expectation $\mathrm{expm1}(c)$ and second moment

```math
 M(2,2)-2M(2,1)-2M(1,2)+4M(1,1)+M(2,0)+M(0,2)-3 .
```

Subtract the squared expectation to get its variance. The largest
analytic coefficient of variation is below 4.802. The path count
covers both 2.5% planned relative standard error and the five-standard
error, 99.9% power calculation for a 10% contrast to the corresponding
analytic target. With the conservative contrast CV $4.802/0.1$, the
precision size is $\lceil (4.802/0.025)^2\rceil=36{,}895$ and the power
size is $\lceil ((5+3.090232)\thinspace4.802/0.1)^2\rceil=150{,}927$.
Here $3.090232$ is the standard normal 99.9th percentile to six
decimals. Use the sample standard error for each verdict. All ten
comparisons require $|z|\le3.29$ (two-sided Bonferroni, family-wise
$\alpha=0.01$) and observed relative standard error at most 4%,
using the absolute sample mean or sample covariance in its denominator. Report the exact target,
estimate, standard error, relative standard error and verdict for
each comparison.

### L6 independent deterministic reference

On the registered box use a homogeneous state, with initial condition
$(s+0.0002,s-0.0001)$ where $s$ is the equilibrium for $m$.
Prescribe $\phi(t)=m(1+0.2\sin(2\pi t))$ to $T=1$.
Independently solve the two-component reaction equation using SciPy
DOP853 in float64 with relative tolerance $10^{-12}$, absolute
tolerance $10^{-14}$ and maximum step $1/256$. Confirm the reference
with Radau at the same tolerances. Require agreement within
$10^{-10}$ in the time-maximum normwise error at the common observation
times $j/128$. Repeat the numerical calculation for
$h=1/128,1/256,1/512$.

Let $F(y,\phi)$ denote the full point reaction and
$B(y)=(b(u),0)^\mathsf{T}$. In the local defect of the left-point step
the missing time derivative contributes $-h^2 B(y)\phi'(t)/2$.
Integrate the independent variational equation
$\dot e=F_y(y(t),\phi(t))e-B(y(t))\phi'(t)/2$ with $e(0)=0$ alongside
the DOP853 and Radau reference trajectories. Require the two $e$
references to agree within $10^{-8}$ normwise at the observation
times. For each numerical step size require the maximum absolute
state error over the observation times to be at most
$2h\thinspace\max_j\Vert e(j/128)\Vert_\infty$ and all compared states to satisfy
$u+q>q$. The factor of two is a preregistered allowance for the
higher-order terms. For the signed error
$`\mathrm{err}_h(t_j)=y_h(t_j)-y_{\rm ref}(t_j)`$ require
```math
r(h)=\max_j \|\mathrm{err}_h(t_j)/h-e(t_j)\|_\infty
\le 0.1\max_j \|e(t_j)\|_\infty
```
at each registered $h$. Require $r(h/2)\le r(h)/1.5$ for both
adjacent pairs. Report actual error, leading-term reference, both
remainder ratios and minimum pole clearance.

### Independent one-step oracle for L6 and L8

Independently construct the homogeneous equilibrium at $m$ and
its point Jacobian $J_m$ from the rational drift. For centred
state $w=y-(s,s)$ use the linear symbol
$A_k=J_m-\mathrm{diag}(D_u,D_v)(2\pi k/L)^2$.
Use NumPy real FFTs and retain $|k|\le3$ in the nonlinear input and
output on this $N=16$ half-rule grid. At each stage evaluate
$R((s,s)+w,\phi)-J_m w$ on the masked state and transform the result
back with the output mask to obtain $r(w,\phi)$. The Fourier oracle
uses $E=\exp(hA)$ and weights $h\varphi_1(hA)$ and
$h\varphi_2(hA)$ from SciPy's exponential of a block upper triangular
matrix with $hA$ as its first diagonal block, zero remaining diagonal
blocks and identity blocks on the first superdiagonal. Form
$a=Ew+h\varphi_1(hA)r(w,\phi)$, then
$a+h\varphi_2(hA)\lbrace r(a,\phi)-r(w,\phi)\rbrace$. Restore the equilibrium
before comparing physical states within the round-off bound.

For L6 compare the signed first-step state at each registered $h$
with this oracle using the left field $\phi(0)$ in both stages.
Use $\phi(h)$ in the same oracle as a deterministic negative control.
Require the two independent oracle outputs to differ by more than
100 times the round-off threshold. This check also includes the
ETDRK2 drift error and determines the forcing convention directly.
For L8 take the assigned spatial field in both stages and compare
the full state and the signed activator cosine coefficient with the
oracle at the round-off threshold.

## DIAGNOSTIC fixtures

**D1 — coupled random-light time refinement.** Use the primary
fixture to $T=1$, with $h=1/64,1/128,1/256,1/512$ and a same-path
reference at $h=1/2048$. Predict root-mean-square order one. The 4:1
ratio at the finest step biases the fitted slope upward by up to about
0.16 if fully correlated leading errors make the difference scale as
$h-h_{\rm ref}$, so expect a slope near 1.1. Report
root-mean-square endpoint errors against the same-path reference and
pole-failure counts. Fit the slope of log RMS error against log step
size over $h=1/128,1/256,1/512$ by ordinary least squares and use the
registered 2,000 paired whole-path resamples for a two-sided 99%
percentile interval. Flag the result for investigation if that
interval lies entirely outside $[0.8,1.2]$. This diagnostic flag has
no effect on a PASS verdict. Measure errors on paths finite at all
levels and report the denominator.

**D2 — subexcitable propagation.** Use $\epsilon=0.05$, $f=2.5$,
$q=0.002$, $D_u=1$, $D_v=0$, $L=48$, $N=1024$, $h=1/800$ and $T=10$.
The text of Kiss et al. reports $\phi_m=0.03401$ for these kinetic
parameters and diffusivity ratio $D=D_v/D_u=0$. This is the saddle-node
bound for travelling-pulse existence. Finite-bump ignition and passage
of the probes define a different observable on this grid. The Fig. 7
caption gives $\epsilon=0.004,0.005$, while the text gives $0.04,0.05$.
Use the text's $\epsilon=0.05$.

For each mean $m$, compute its equilibrium $s(m)$ and initialise by
```math
d_L(x,12)=\min_{n\in\mathbb Z}|x-12+nL|,\qquad
u_0(x)=s(m)+0.9\exp\left[-\frac{d_L(x,12)^2}{2(0.8)^2}\right],
\qquad v_0(x)=s(m).
```
The bump has height 0.9 and standard deviation 0.8 in the spatial
coordinate. Sample $u$ at both probes $x=18,24$ at every time step
and use linear interpolation between consecutive samples for the
first upward crossings of $u=0.2$. Success requires both crossings in
order by $T$. A complete, finite trajectory without that pair counts
as failure. Record a pole failure separately.

Before stochastic sampling, run a deterministic constant-light
bisection on this same grid, bump and probes. Start with
$[0.028,0.040]$ and verify that the lower endpoint succeeds and the
upper endpoint fails. At each midpoint replace the lower endpoint on
success and the upper endpoint on failure. Stop at bracket width at
most $10^{-5}$. Define $\phi_c^h$ as the final upper endpoint, the
smallest tested failing mean in the bisection bracket. If the
bracket fails, a deterministic pole failure occurs or the observed
outcomes violate the success-to-failure ordering, report calibration
unresolved. Report the final bracket and $\phi_c^h$ beside the
literature $\phi_m$. The bisection estimates the finite-bump
threshold for this fixture.

Use four mean light levels $\phi_c^h\lbrace0.94,0.98,1.02,1.06\rbrace$, rounded
to the nearest $10^{-5}$ with ties to even. Run the constant-light
controls at those levels and verify their ordering. Compare with
log-normal light with the registered $v_k$ and $\tau_c$ if the
deterministic calibration resolves. Record probability of both ordered crossings,
speed $6$ divided by the delay conditional on both crossings, and
pole failures as a separate outcome. If sampled means bracket an
observed probability of one half, report the bracket and its sampling
uncertainty. A crossing at finite distance need not imply a
persistent travelling wave. Keep the constant-light controls and
compare with the propagation phenomena in Kádár et al. and Alonso
et al. descriptively.
[Kiss et al. (2003)](https://doi.org/10.1039/B308315B),
[Kádár et al. (1998)](https://doi.org/10.1038/35814),
[Alonso et al. (2001)](https://doi.org/10.1103/PhysRevLett.87.078302).

## Keys, pilot and CPU budget

For each random ensemble, use the stated root key and fold in the
zero-based path index. Apply the registered D61 tags to each path
key. For a shared-path refinement, generate the tag-1 innovations
using the zero-based time index on the finest grid and use the shared
OU skeleton at the corresponding coarse times. Use the same draws
across paired comparisons. L5 uses its analytic sample size, with no
pilot.

| Diagnostic | Pilot root | Pilot bootstrap seed | Fresh evaluation root | Evaluation bootstrap seed |
| --- | ---: | ---: | ---: | ---: |
| D1 | 221160201 | 221160202 | 221160203 | 221160204 |
| D2 | 221160211 | 221160212 | 221160213 | 221160214 |

Use independent 1,024-path pilots and 2,000 fixed-seed whole-path
resamples for statistics with unknown variability. Resample pairs
as units across the refinement or illumination levels. Use the
one-sided 95% upper bootstrap bound for the coefficient of variation
to plan a 2.5% relative standard error, applying the delta method for
root-mean-square errors and ratio estimates such as conditional speed.
For a Bernoulli propagation outcome use its Bernoulli variance and
a binomial confidence interval, including at the endpoints. Record
pilot statistics and the precision calculation separately. For any
fresh diagnostic evaluation take the maximum target sample size in
its family, round up to a multiple of 256 and cap at 8,192. Use 2,000
paired resamples for evaluation intervals. For nonzero targets
report observed relative standard error and flag estimates above 4%
as insufficiently resolved. Report unconditional sample size, valid
counts and uncertainty for conditional observables. For an empty
conditional sample or a required sample above the cap, report the
diagnostic as unresolved. The diagnostic families carry no acceptance
band and do not enter L5's multiplicity correction.

Budget 3–8 CPU worker-hours for validation, with up to 2 for the
gates and D1 pilot and the balance for D2. Run one JAX-heavy job at a
time. Chunk ensembles and retain per-path summary statistics rather
than full ensembles of space-time fields. Apply the repository's
fast and slow test resource limits. Preserve completed diagnostic
records and report unresolved results if the CPU budget is reached.

## 2026-12-21 addendum — dependency-floor replay

The locked float64 run on commit
`7b776e1ec7e08971c3b9c294643c093643cb9367` passed L1–L10. In
[the dependency-floor run](https://github.com/GVourvachakis/exponax-spde/actions/runs/50863273383/job/156990656472),
L1 failed the bitwise requirement. On JAX 0.6.2 with the original
fixtures, 108 of 1,024 replayed concentrations differed, with maximum
absolute difference $8.674\times10^{-19}$. Keep that failure in the
record. A deterministic reproduction using identical input fields
isolated the failure to combining light reconstruction and the
chemical step in one scan body. Separate assembly passed the
deterministic comparison.

Stage the physical light fields before the chemistry scan so it uses
the same input as supplied-light replay. This changes neither the
pointwise reaction nor the left-point convention, OU law or key tags.
Check the revision at both the dependency floor and the locked
version. Freeze the revision before running the affected L1–L3
fixtures on fresh keys 221190101, 221190102 and 221190103, respectively.
The original comparisons remain as regression tests. Retain the
original evidence with its actual provenance. The assertions and
32-step sizes are unchanged. The other gates, D2 calibration and
stochastic-study review checkpoint retain their registered scope.

## 2026-12-21 addendum — bounded light staging and diagnostic execution

Stage at most 32 physical light fields at a time. Compare replay on
both the locked and dependency-floor JAX environments, retaining the
earlier 32-step cases. Run L1–L3 on fresh keys 221200101, 221200102
and 221200103 after committing this revision. At grid size 1,024,
compile 64-step and 8,000-step rollouts with dense and final-only
histories. Require temporary memory within 2 MiB and growth of at
most 128 KiB per history mode. Count saved outputs separately.

D1 uses the mean square over both chemical channels and the grid of
the terminal difference. D2 uses the already resolved deterministic
calibration, upper endpoint 0.03433984375, and means 0.03228,
0.03365, 0.03503 and 0.03640. Its unconditional success indicators
include all paths in the denominator. A pole trajectory is recorded
separately and cannot be a success. Estimate conditional-speed
precision via the ratio influence function $I(v-\bar v)/\Pr(I=1)$
and use exact two-sided 99% binomial intervals for success, with
paired 99% percentile intervals for conditional speed. For zero
estimated success in a pilot, precision-based sizing is unresolved
and the evaluation uses the registered cap subject to the worker-hour
limit. Neither this convention nor lack of resolution changes the
diagnostic verdict class.


The first locked check at key 221200101 found 23 differences of at
most $8.674\times10^{-19}$ when the comparison used a separately
compiled chemistry scan. The unbounded baseline reproduces the same
23 differences on that key. The bounded and original helpers agree
bit for bit on the same path. Replay through successive compiled
calls to the public `step_with_light` on the recorded fields is
bitwise on both dependency sets. Preserve the discrepant scan
result. Freeze a check of the public single-step replay on the
original keys and fresh key 221200111. The bitwise criterion and
all sampling laws remain unchanged. D1 and D2 use the frozen
supplied-step algorithm and do not depend on the replay harness.

The final scheduling refinement carries the scalar time index in
the scan, eliminating the temporary vector of time indices. It
keeps the keys and physical updates unchanged. Check that temporary
bytes are independent of rollout length in the compiled fixtures.
The D1 and D2 calculations call the unchanged supplied-step path
and retain the frozen study provenance.
