# #192 preregistration · split scheme for the stochastic Oregonator

25 December 2026. Design under D60, D80, D81 and D83. It adds a second scheme
to `StochasticOregonator` for steps that the exponential Runge–Kutta
schemes cannot take. Run S1–S7 with deterministic inputs before drawing
any random key. This registration schedules no sampled runs.

## Scheme

Write the drift as diffusion plus the pointwise reaction

```math
F(u,v)=\left(\frac1\epsilon\left[u(1-u)-(fv+\phi)\frac{u-q}{u+q}\right],\;
u-v\right).
```

One step of length $h$ consists of

1. a reaction half step $\Phi_{h/2}$ on the grid values,
2. the exact Ornstein–Uhlenbeck step of diffusion and additive noise,
   $\hat w_k\mapsto e^{-k^2Dh}\hat w_k+\xi_k$,
3. a second reaction half step $\Phi_{h/2}$.

This is the layout of `StochasticAllenCahn(scheme="strang")`. The step
uses one supplied kick $\xi$. Kicks coarsen with the diffusion propagator
$e^{-k^2Dh}$. They differ from the kicks of the `etdrk` scheme, whose
propagator contains the reaction block, so the two cannot be exchanged.

The reaction half step consists of $m$ equal substeps $\tau=h/(2m)$ of the
α-QSS predictor–corrector of
[Mott, Oran and van Leer (2000)](https://doi.org/10.1006/jcph.2000.6605).
Use their Eqs. (31)–(34) with one corrector and the rational weight of
Eq. (39). The restatement in
[Guidry and Harris (2011)](https://arxiv.org/abs/1112.4750), Eq. (4), prints
160 instead of 180 in this weight, which reduces the order to one.
With $g=(fv+\phi)/(u+q)$ the reaction splits into production and loss,

```math
u_t=P-Ru,\qquad P=\frac{u+qg}{\epsilon},\qquad R=\frac{u+g}{\epsilon},
\qquad v_t=u-v .
```

For frozen $P$ and $R$ one step from $y$ is

```math
\Psi(y;P,R)=y+\frac{\tau(P-Ry)}{1+\alpha(\tau R)\,\tau R},\qquad
\alpha(z)=\frac{180+60z+11z^2+z^3}{360+60z+12z^2+z^3}.
```

The predictor uses $P_0$ and $R_0$ at the start and gives $P_1$ and $R_1$.
The corrector starts again from $y$ with

```math
\bar R=\tfrac12(R_0+R_1),\qquad
\bar P=\bar\alpha P_1+(1-\bar\alpha)P_0,\qquad \bar\alpha=\alpha(\tau\bar R).
```

Both fields use the same rule, with production $u$ and loss rate 1 for $v$.
The corrector runs once.

The method has order two. The factor that multiplies $y$ in $\Psi$ is
positive for every $z=\tau R\ge0$, because

```math
1-(1-\alpha(z))z=\frac{12(z^2-10z+30)}{360+60z+12z^2+z^3}
```

and $z^2-10z+30$ has no real root. $P$ and $R$ are non-negative for
$u,v,\phi\ge0$. The reaction therefore keeps both fields non-negative at any
substep length, and it cannot reach the pole at $u=-q$ from there. Additive
noise can still make a field negative.

By default

```math
m=\max\left(4,\left\lceil\frac{16h}{\epsilon}\right\rceil\right),
```

so a substep is at most $\epsilon/32$. This is an accuracy choice and does not
depend on $q$.

Splitting a stiff reaction can reduce the order from two to one
([Verwer and Sportisse, 1998](https://ir.cwi.nl/pub/4597)). Expect
order two for $h\ll\epsilon$ and about one above $\epsilon/10$. No strong
order is claimed with noise. For the FitzHugh–Nagumo system,
[Bréhier, Cohen and Giordano (2024)](https://doi.org/10.3934/dcdsb.2023094)
prove strong rates for Lie–Trotter splitting only.

## Interface

- `scheme="etdrk"` stays the default and stays bitwise unchanged.
  `scheme="strang"` selects the split step.
- `reaction_substeps=None` applies the default $m$. An integer of at least
  one replaces it. The default needs concrete `dt` and `epsilon`. With traced
  values and no integer the constructor raises an error that says so.
- `scheme="strang"` requires `order=2`. The reaction is evaluated on the grid
  without dealiasing, so it accepts `dealiasing_fraction` only as `None` or
  at its default value.
- `step_with_light` raises an error for the split scheme.
- A state at or below $u=-q$ on input, after any substep, after the kick or on
  output gives NaN. Nothing is clipped.

## S1 · PASS · Reaction substeps

Use $\epsilon=0.05$, $f=1.4$, $q=0.002$, $\phi=0$ and the implemented
substep without diffusion. Integrate from $(0.8,0.01)$ to $T=0.2$ and from
$(0.1,0.05)$ to $T=0.05$ with 160, 320, 640 and 1,280 substeps. Compare
with SciPy DOP853 at `rtol=1e-13`, `atol=1e-15`. A second DOP853 run at
`rtol=3e-14` must differ from it by less than 1% of the smallest error.
Require every adjacent order of the largest componentwise error to lie within
$2\pm0.1$.

## S2 · PASS · Linear law

Use $\epsilon=0.05$, $f=2.5$, $q=0.002$, $L=2\pi$, $N=33$, four
substeps, and diffusivities $(1,1)$ and $(1,0.6)$. The positive equilibrium
is linearly stable. Differentiate the implemented step at the equilibrium
with respect to the state and to the kick. For each of the modes
$k=1,2,5$ this gives matrices $M_h$ and $E_h$.

- Let $K$ be the derivative of one substep of length $h/8$ at the equilibrium,
  written out by hand from the partial derivatives of $P$ and $R$. Require
  $E_h=K^4$ and $M_h=E_h\thinspace e^{-k^2Dh}E_h$ to relative $10^{-11}$. Let $J$
  be the Jacobian of the reaction at the equilibrium.
- Let $Q_h$ be the covariance of one kick with unit variance rate in both
  fields. Solve $C_h=M_hC_hM_h^\mathsf T+E_hQ_hE_h^\mathsf T$ and compare with
  the solution of $(J-k^2D)C+C(J-k^2D)^\mathsf T=-I$. For
  $h=0.005,0.0025,0.00125,0.000625$ require each adjacent order of the
  relative error to lie within $2\pm0.1$.

## S3 · PASS · Order on an excitation wave

Use $\epsilon=0.05$, $f=1.4$, $q=0.002$, $\phi=0$, diffusivities
$(1,0.6)$, $L=15$, $N=384$, $T=1$ and zero kicks. Start from
$u=s+0.8\exp(-(x-7.5)^4)$ and $v=s$, with $s$ the equilibrium. The
reference is SciPy Radau on the same Fourier collocation equations with their
exact Jacobian, at `rtol=1e-10`, `atol=1e-12`. A second run at
`rtol=1e-9` must differ from it by less than 1% of the smallest error. For
800, 1,600 and 3,200 steps require both adjacent orders of the largest error
to lie within $2\pm0.1$. Report the error and order for 10, 20, 25, 50, 100,
200 and 400 steps without a bound.

## S4 · PASS · Large steps

On the S3 fixture ETDRK4 returns NaN at $h=0.0025$ and a finite solution at
$h=0.00125$. Confirm both. Then require a finite split solution with largest
error at most $2\times10^{-2}$ at $h=0.02$. That is eight times the step at
which ETDRK4 fails, so D80 is met wherever its limit lies between the two.
Repeat with $\epsilon=0.02$ and $T=0.5$, where the ETDRK4 steps are 0.00125
and 0.000625 and the split step is 0.01. Run the first split case also in
float32, with the same bound.

## S5 · PASS · Non-negative concentrations

Integrate the reaction alone to $t=60\epsilon$ with half steps of length $h/2$,
for $h/\epsilon=0.1,0.4,1,4$, from all combinations of
$u_0\in\lbrace0.05,0.3,0.5,0.8,1\rbrace$, $v_0\in\lbrace0.001,0.01,0.1,0.2,0.3\rbrace$,
$f\in\lbrace0.8,1.4,2,2.5\rbrace$, $q\in\lbrace0.0002,0.0008,0.002,0.01\rbrace$ and
$\epsilon\in\lbrace0.01,0.05\rbrace$. Run each case with the default number of
substeps and with one substep per half step. Require $u>0$ after every substep
in all 800 combinations. Report the smallest $u/q$.

## S6 · PASS · Random-number path and coarsening

For a fixed key require `step` to equal `step_with_increment` with the kick
from `sample_increment` to relative $10^{-12}$. Apply the implemented kick
map to unit normals and require its covariance to equal
$\sigma^2q_k(1-e^{-2k^2Dh})/(2k^2D)$ in every mode, with the limit
$\sigma^2q_kh$ at zero diffusion, to relative $10^{-12}$. Require two
coarsened kicks to have the covariance of one kick of twice the step.

## S7 · PASS · Contract

- `scheme="etdrk"` reproduces the stored results bit for bit.
- Every rejection in the interface section raises its documented error.
- The split step works under `jax.jit`, under `jax.vmap` over keys and with
  `jax.grad` in the initial state. A pole crossing gives NaN under the first two.
- The probe over public estimators accepts the scheme or rejects it with a
  documented error (D70). Estimators that assume a fixed convergence
  order state the order loss above $\epsilon/10$.

## D1 · DIAGNOSTIC · Error against run time

On the S3 fixture report run time per step and per unit time, with
compilation excluded, for ETDRK2, ETDRK4 and the split scheme, together with
the errors. Report the device and the precision.

## Values from the review

Largest errors measured in review:

| $h$ | $m$ | $\epsilon=0.05$, $T=1$ | $m$ | $\epsilon=0.02$, $T=0.5$ |
| ---: | ---: | ---: | ---: | ---: |
| 0.05 | 16 | 2.3e-2 | 40 | 3.9e-2 |
| 0.02 | 7 | 9.6e-3 | 16 | 1.1e-2 |
| 0.01 | 4 | 4.5e-3 | 8 | 7.0e-3 |
| 0.005 | 4 | 1.6e-3 | 4 | 3.9e-3 |
| 0.0025 | 4 | 4.7e-4 | 4 | 1.5e-3 |
| 0.00125 | 4 | 1.3e-4 | 4 | 4.8e-4 |
| 0.000625 | 4 | 3.2e-5 | 4 | 1.3e-4 |
| 0.0003125 | 4 | 8.1e-6 | 4 | 3.3e-5 |

ETDRK4 gives 1.3e-5 at $h=0.00125$ in the first case and 4.0e-5 at
$h=0.000625$ in the second. It stays the more accurate choice wherever its
step is stable.

Allocate two CPU worker-hours for S1–S7 and D1. A failed gate follows D67
and D71. A sampled study needs its own registration and starts only after all
gates pass.
