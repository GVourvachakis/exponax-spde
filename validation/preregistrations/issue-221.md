# #221 preregistration — log-normal illumination for the Oregonator

Registered 2026-12-21 (Europe/Athens) against main
`303ff6e59ae91dfa1c05ef67884dd601d23be503` before sampling. The fixtures are
periodic and one-dimensional. Primary gates use the locked CPU float64
environment. A gate failure is a specification error. Changes after
sampling require a dated addendum and fresh keys. The preregistration
follows the package's distinction between [acceptance checks and
diagnostics](https://gvourvachakis.github.io/exponax-spde/validation_summary/).

## Model

Extend the existing
[StochasticOregonator](https://github.com/GVourvachakis/exponax-spde/blob/v0.6.1/exponax_spde/stepper/_oregonator.py)
under D48 and D56. With the existing Tyson–Fife variables, the activator
reaction is

$$
R_u(u,v,\phi)=\epsilon^{-1}
\left[u-u^2-fv\frac{u-q}{u+q}-\phi\frac{u-q}{u+q}\right],
\qquad R_v(u,v)=u-v .
$$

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

$$
G(x,t)=\sqrt{0.01}Z_0(t)+\sum_{k=1}^2\sqrt{v_k}
\left[ Z_{kc}(t)\cos(2\pi kx/L)+Z_{ks}(t)\sin(2\pi kx/L)\right],
\qquad (v_1,v_2)=(0.02,0.01).
$$

These weights specify the physical point covariance directly. Each sine
and cosine pair contributes $v_k$ to the point variance. The stationary
variance is $s^2=0.04$. For a step $\Delta$, initialise each coordinate
as $N(0,1)$ and update it by
$Z_{n+1}=a_\Delta Z_n+\sqrt{-\operatorname{expm1}(-2\Delta/\tau_c)}\,\xi_n$
with $a_\Delta=e^{-\Delta/\tau_c}$ and independent standard normal
$\xi_n$. The exact finite-grid covariance at lag $\ell$ is

$$
 C_{ij}(\ell)=e^{-|\ell|/\tau_c}
 \left[0.01+0.02\cos(\theta_i-\theta_j)+0.01\cos(2(\theta_i-\theta_j))\right].
$$

Set $\phi_i=m_i\exp(G_i-s^2/2)$. The Gaussian exponential moment gives
$E[\phi_i]=m_i$ and
$\operatorname{Cov}(\phi_i(t),\phi_j(t+\ell))=m_i m_j\operatorname{expm1}(C_{ij}(\ell))$.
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
transition. The constant-light limit uses the same constant-$m$ path
as the existing stepper.

For any fixed finite spatial grid, on a bounded trajectory separated
from the pole, the drift is Lipschitz in the state and illumination.
A sample path of $\phi$ is Hölder of any exponent $0<\alpha<1/2$ on
a compact time interval. Over a step the frozen-light perturbation
contributes a state error bounded by a trajectory-dependent constant
times $\int_0^h s^\alpha\,ds=O(h^{1+\alpha})$. Smooth autonomous
reaction stepping on the frozen field contributes $O(h^3)$ locally.
A discrete Grönwall bound then gives $O(h^\alpha)$ globally on the
pole-separated interval. The bound provides neither a leading power
nor a two-sided finite-grid rate band. Classify the coupled random-light
refinement as **DIAGNOSTIC**. For a smooth deterministic forcing the
same argument with $\alpha=1$ gives a first-order bound for left-point
illumination.
[Grüne and Kloeden (2001)](https://doi.org/10.1023/A:1021995918864),
[Kloeden and Jentzen (2007)](https://doi.org/10.1098/rspa.2007.0055).

Generate the finest OU skeleton once for each path. The coarser runs
read it at identical physical times. Equivalently, two fine-step
unnormalised innovations $\eta_1,\eta_2$ coarsen to
$a_{h/2}\eta_1+\eta_2$ with variance $1-a_h^2$. Share the stationary
initial coordinates across levels and share phases across illumination
levels in the pulse diagnostic.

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
| L1. Replay | Use root key 221160101 for 32 steps at positive $m$, including nonzero modal variance. Require two calls with the same keys to give the same finite light and chemical arrays bit for bit. Require the supplied-light replay on the recorded left-point fields to reproduce the keyed chemistry bit for bit. |
| L2. Zero light | With $m=0$ and nonzero Gaussian weights, require exact zero at every light coordinate and bitwise agreement with the existing dark stepper over 32 steps using key 221160102. Centre both chemical states at the dark equilibrium before adding the same perturbation. |
| L3. Zero Gaussian variance | At $m=0.002$ set all modal weights to zero. Use key 221160103. Require the constant field $m$ exactly and bitwise agreement with the existing constant-light stepper over 32 steps. |
| L4. Representable light | Check all grid values of the L1 trajectory and every recorded field in L5 for strictly positive finite light. Also use deterministic modal coordinate vectors from the 32 vertices of $[-6,6]^5$, with $m=0.002$, and require positive finite light at each point. The triangle inequality bounds the exponent on these vertices by $\pm6(0.1+2\sqrt{0.02}+0.2)-0.02$. |
| L5. Light moments | Use the ten comparisons and rules in the next section. Targets come from the analytic finite-grid law. |
| L6. Deterministic forcing | Use the independent smooth-light reference below. Check the first-order error bound and pole clearance. |
| L7. Pole | Replay a positive spatially constant light $m$, with additive forcing zero. Start from the safe homogeneous equilibrium and then repeat with activator exactly $-q$ or $-2q$ at one point. Use key 221160104. The safe control must be finite and the invalid steps must return all NaN on both exact repeats. |
| L8. Spatial forcing | Supply $\phi(x)=m(1+\cos(2\pi x/L)/4)$ for one step from the homogeneous equilibrium at $m$. Compare the complete chemical state with the NumPy Fourier step oracle below. The reference cosine coefficient of the activator at $k=1$ must exceed $10^{-12}$ in absolute value, using the coefficient $2\,\mathrm{Re}(\hat u_1)/N$. |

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
$\eta_n=\sqrt{1-\exp(-2h/\tau_c)}\,\xi_n$ in float64. Reference each
step by the direct weighted sum
$Z_n=a^n Z_0+\sum_{j=0}^{n-1}a^{n-1-j}\eta_j$.
Compare the complete five-coordinate array and reconstructed light
array at every time $0\le n\le32$ to the round-off bound. This
deterministic comparison includes the steps between the L5
statistical observations.

For $X=\phi_i/m_i$ and $Y=\phi_j/m_j$ at the chosen lag, let
$c=C_{ij}(\ell)$ and define

$$
 M(a,b)=E[X^aY^b]
 =\exp\left[\tfrac12s^2\{a(a-1)+b(b-1)\}+ab\,c\right].
$$

The means have coefficient of variation
$\sqrt{\operatorname{expm1}(s^2)}$. The covariance product divided by
$m_i m_j$ has expectation $\operatorname{expm1}(c)$ and second moment

$$
 M(2,2)-2M(2,1)-2M(1,2)+4M(1,1)+M(2,0)+M(0,2)-3 .
$$

Subtract the squared expectation to get its variance. The largest
analytic coefficient of variation is below 4.802. The path count
covers both 2.5% planned relative standard error and the five-standard
error, 99.9% power calculation for a 10% contrast to the corresponding
analytic target, with coefficient of variation at most $4.802/0.1$.
Use the sample standard error for each verdict. All ten comparisons
require $|z|\le\min(5,\Phi^{-1}(1-0.01/(2\cdot10)))$ and observed
relative standard error at most 4%, using the absolute sample mean
or sample covariance in its denominator. Report the exact target,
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
$2h\,\max_j\|e(j/128)\|_\infty$ and all compared states to satisfy
$u+q>q$. The factor of two is a preregistered allowance for the
higher-order terms. Report actual error, leading-term reference and
minimum pole clearance at each step size.

### Independent one-step oracle for L6 and L8

Independently construct the homogeneous equilibrium at $m$ and
its point Jacobian $J_m$ from the rational drift. For centred
state $w=y-(s,s)$ use the linear symbol
$A_k=J_m-\operatorname{diag}(D_u,D_v)(2\pi k/L)^2$.
Use NumPy real FFTs and retain $|k|\le3$ in the nonlinear input and
output on this $N=16$ half-rule grid. At each stage evaluate
$R((s,s)+w,\phi)-J_m w$ on the masked state and transform the result
back with the output mask to obtain $r(w,\phi)$. The Fourier oracle
uses $E=\exp(hA)$ and weights $h\varphi_1(hA)$ and
$h\varphi_2(hA)$ from SciPy's exponential of a block upper triangular
matrix with $hA$ as its first diagonal block, zero remaining diagonal
blocks and identity blocks on the first superdiagonal. Form
$a=Ew+h\varphi_1(hA)r(w,\phi)$, then
$a+h\varphi_2(hA)\{r(a,\phi)-r(w,\phi)\}$. Restore the equilibrium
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
reference at $h=1/2048$. Report root-mean-square endpoint errors
against that reference, paired slope intervals and pole-failure
counts. Measure errors only on paths finite at all levels and report
the denominator. The Hölder estimate does not give a two-sided
acceptance band.

**D2 — subexcitable propagation.** Use $\epsilon=0.05$, $f=2.5$,
$q=0.002$, $D_u=1$, $D_v=0$, $L=48$, $N=1024$, $h=1/800$ and $T=10$.
The illuminated transition in §3 and Fig. 7 of Kiss et al. motivates
the near-transition levels. The text reports $\phi_m=0.03401$ for
$\epsilon=0.05$. Use $m\in\{0.032,0.034,0.036,0.038\}$, including
levels on the subexcitable side of that reported threshold. Compute
each initial equilibrium using its own mean light and add a periodic
Gaussian activator bump of height 0.9 and width 0.8 centred at $x=12$.
Keep $v$ at equilibrium. Run once at each mean with constant light and
compare with log-normal light with the registered $v_k$ and $\tau_c$.
Record the first upward crossings of $u=0.2$ at $x=18,24$ by linear
interpolation in time. Record probability of both ordered crossings,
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
zero-based path index. Reserve separate streams per path for the
stationary draw (tag 0) and innovations (tag 1 followed by the
zero-based time index on the finest grid). Use the same draws across
paired comparisons. L5 uses its analytic sample size, with no pilot.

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
The T4 is reserved for release-candidate verification.
