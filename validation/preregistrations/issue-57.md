# #57 preregistration · preconditioned invariant-measure sampler

25 December 2026. Design under D60 and D84. It adds an experimental sampler
for the invariant law of one-dimensional parabolic SPDEs with additive
space–time white noise and a Lipschitz drift. The sampler advances in
algorithmic time. It does not follow the physical evolution. Run I1 and I2
without random numbers before drawing any key for I3.

## Target

On a periodic grid of $N$ points with spacing $\Delta x$ take

```math
dX=\left(\nu\partial_{xx}X-\kappa X+f(X)\right)dt+\sigma\,dW,
```

with a pointwise drift $f=-V'$. Let $P=(\kappa-\nu\partial_{xx})^{-1}$. The
invariant law on the grid is

```math
d\mu(u)\propto\exp\left(-\frac{2}{\sigma^2}\sum_j\Delta x\,V(u_j)\right)
dN\left(0,\tfrac{\sigma^2}{2}P\right)(u).
```

The drift is evaluated on the grid without dealiasing, because this makes it
the exact gradient of the grid potential.

## Scheme

Preconditioning by $P$ gives $dY=G(Y)\thinspace dt+\sigma P^{1/2}dB$ with
$G(y)=-y+Pf(y)$. It keeps the invariant law. One step draws a single kick
$\xi_n$ with covariance $\sigma^2hP$ and computes

```math
\bar Y_n=Y_n+\tfrac12\xi_n,\qquad Y_{n+1}=Y_n+hG(\bar Y_n)+\xi_n .
```

This is Eq. (30) of
[Bréhier, Busnot Laurent, Debussche and Vilmart (2025)](https://arxiv.org/abs/2512.17714).
The samples are the values $\bar Y_n$. The state for the next step is $Y_{n+1}$.

What the literature gives:

- The preconditioned dynamics has the same invariant law and mixes
  exponentially if the Lipschitz constant of the drift is below the smallest
  eigenvalue of $\kappa-\nu\partial_{xx}$ (Assumption 1, Proposition 3.1).
- The scheme has order two for the invariant law, with a small
  enough step, and is exact without drift (Theorem 5.4). The theorem needs drifts and
  observables in the classes of Section 3.2. The authors state there that
  $f(u)=-u+\cos u$ belongs to them for the one-dimensional Laplacian. The
  drifts used below have bounded derivatives of every order as well.
- The results are stated for unit noise and a strictly negative operator with a
  trace-class inverse. A positive $\kappa$ or a fixed mean provides such an
  operator on the periodic grid. Other values of $\sigma$ follow from the same
  calculation and are checked by I1.

A drift that is not globally Lipschitz lies outside this scope. With
$f(u)=3u-u^3$ and $\kappa=2$ every chain started from $u=6$ diverged for
$h\ge1/8$ in review, although chains started in the bulk stayed there for 20
units of algorithmic time. The strong convergence result of
[Mukam and Tambue (2026)](https://doi.org/10.1093/imanum/draf152) for one-sided
Lipschitz drifts concerns implicit Euler on a finite time interval with noise
smoother than white noise. It does not cover this sampler. Metropolis-adjusted
methods remove both the step-size bias and the Lipschitz condition
([Cotter, Roberts, Stuart and White, 2013](https://doi.org/10.1214/13-STS421)).
They need a separate registration.

## Interface

`exponax_spde.experimental.PreconditionedSampler(num_points, domain_extent,
drift, *, step_size, diffusivity, damping, sigma, fixed_mean=None)`

- `drift` is a pointwise function of a real array.
- `damping` is $\kappa$. The constructor needs $\kappa>0$ or a `fixed_mean`. With a
  fixed mean the zero mode of the drift and of the noise is removed.
- `initial(key)` draws the state from the Gaussian law without drift.
- `sample(state, key, num_steps, record_every=1)` returns the recorded samples
  and the final state. Two consecutive calls continue one chain.
- `step_with_normals(state, normals)` returns one sample and the next state from
  supplied standard normals on the grid. `sample` uses it.
- Names and documentation speak of steps and samples, not of time.

## I1 · PASS · Gaussian law without sampling

Use $L=2\pi$, $\nu=1$, $\kappa=2$, $\sigma=0.7$, $N=16$ and $N=17$, and
$h=1,1/2,1/8$. Take $f=0$ and $f(u)=-u/2$, each with a free and with a fixed
mean. Differentiate `step_with_normals` with respect to the state and the
normals. Solve the discrete Lyapunov equation of the state and form the
covariance of the returned sample, including its dependence on the shared
normals. Require the full $N\times N$ covariance to equal
$\frac{\sigma^2}{2\Delta x}(\kappa+b-\nu\partial_{xx})^{-1}$, with $b=0$ or
$b=1/2$ and the zero mode removed for a fixed mean, to relative $10^{-11}$ in
every case.

## I2 · PASS · Order two without sampling

Use $N=1$, $L=1$, $\kappa=2$, $\sigma=1$ and $f(u)=\tfrac32\sin u$, whose
Lipschitz constant is below $\kappa$. One grid point leaves a scalar chain.
Build its transition operator from `step_with_normals` on 220 Chebyshev points
in $[-6,6]$ with 80 Gauss–Hermite nodes, solve for the invariant weights and
evaluate $E\bar Y^2$, $E\cos\bar Y$ and $E\bar Y^4$. Compare with quadrature of
the density $\exp(-2y^2-3\cos y)$. For $h=1/8,1/16,1/32$ require both adjacent
orders of each relative bias to lie within $2\pm0.15$. Repeat with 260 points
and 100 nodes. The results must differ by less than 1% of the smallest bias.
Report the same orders for the uncorrected states $Y_n$.

## I3 · PASS · Sampled law on a grid

Use $L=2\pi$, $\nu=1$, $\kappa=2$, $\sigma=1$, $f(u)=\tfrac14\sin u$ and $N=16,32$.
Observe the squared zero mode, the mean of the two squared coordinates of
mode 1, and the spatial mean of $u^2$. The reference weights independent
draws of $N(0,P/2)$ by $\exp(-2\sum_j\Delta x V(u_j))$ with
$V(u)=\tfrac14\cos u$, following the frozen code of #155. Use four million draws
and require an effective sample size above 90%.

Run 300,000 independent chains at $h=1/2$ from `initial` for 48 steps and use
the last sample of each. Any two chains with the same kicks approach each
other by a factor of at most $1-\tfrac12(1-\tfrac18)=0.5625$ per step.
Divide each bias by the reference value. The two-sided bounds of all six
biases, at joint confidence 99%, must lie inside $\pm0.02$.

In review the largest relative standard error was 0.0027, and the second
moment of a scalar chain with this drift and step had a relative bias of about
$10^{-5}$. A correct implementation therefore passes with probability above
99.9%. The gate fails if the sampler ignores the drift, which shifts the three
values by 6% to 12%, or returns the states $Y_n$, which shifts them by about
28%.

Use root key 57251225, folded by grid, arm and batch. The gate is not repeated
with other keys except under D67.

## I4 · PASS · Contract

- Invalid parameters, $\kappa\le0$ without a fixed mean and a drift that changes
  the shape or the dtype raise documented errors.
- A chain continued from the returned state equals one longer chain when the
  supplied normals agree.
- `jax.jit` and `jax.vmap` over states and keys work in float64 and float32.
- The documentation states the Lipschitz condition and that samples carry no
  physical time, so transition estimates and time correlations are out of
  scope. No physical-time stepper changes.

## D1 · DIAGNOSTIC · Cost against the physical dynamics

For the problem of I3 with $N=64$ report the integrated autocorrelation, in
steps, of the three observables and of mode 16 for this sampler at $h=1/2$
and for `StochasticReactionDiffusion` with ETDRK2 at three step sizes, together
with the bias and the run time per effective sample.

Allocate two CPU worker-hours. A failed gate follows D67 and D71.
