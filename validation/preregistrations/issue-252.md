# #252 preregistration draft · stochastic Benjamin–Bona–Mahony equation

23 December 2026. Design for review under D68. The one-dimensional
periodic solver uses conservative quadratic flux, corrected complex
ETDRK weights and additive finite-grid noise. Run B1–B3 in float64
on deterministic inputs before drawing any stochastic key. This
registration schedules no sampled runs.

## Equation, force placement and units

Write the evolution of $u$ as
```math
du=(1-g\partial_{xx})^{-1}
   \left[-a u_x-\frac b2 \partial_x(u^2)\right]dt+\sigma\,dW,
   \qquad g>0.
```
Thus the linear symbol is $-iak/(1+gk^2)$ and the quadratic
multiplier is $-ibk/(2(1+gk^2))$. Noise in this contract enters after
the inversion. A spatial force with power $q_j$ applied before the
inversion instead gives effective power $q_j/(1+gk^2)^2$. Use real
orthonormal Fourier coordinates and one rate $\sigma^2q_j$ for each
real harmonic. At DC the linear and quadratic multipliers vanish.
Use the alias-free default two-thirds mask for the quadratic flux.

[Benjamin, Bona and Mahony (1972)](https://doi.org/10.1098/rsta.1972.0032)
give the deterministic regularised long-wave equation. Their
derivation and the long-time deterministic comparisons of
[Bona, Pritchard and Scott (1983)](https://homepages.math.uic.edu/~bona/papers/1983-2.pdf)
do not specify a stochastic forcing convention. The placement above
and each covariance target are finite-grid choices for this solver.

## B1 · PASS · Exact travelling profile and independent temporal reference

Set $y=\mathrm{cn}^2(\kappa(x-ct)\mid m)$ and $u=B+Ay$. The
once-integrated travelling equation has left-hand side
$gc\thinspace u''+(a-c)u+bu^2/2$. The
[Jacobi differential identities](https://dlmf.nist.gov/22.13)
give $y''=\kappa^2[2(1-m)+4(2m-1)y-6my^2]$.
Setting the coefficients of $y^2$ and $y$ to zero yields
```math
 A=\frac{12m\kappa^2 cg}{b}, \qquad
 B=\frac{c-a-4gc\kappa^2(2m-1)}{b},\qquad
 L=\frac{2K(m)}{\kappa}.
```
Independently verify that the variable part of the integrated
residual, evaluated by SciPy elliptic functions and analytic
derivatives at 129 points, is at most $10^{-12}$ relative to the
nonconstant terms. Use the SciPy elliptic profile as the independent
reference. Fix $a=b=g=1$, $m=0.9$, $\kappa=0.35$, $c=1.6$,
$N=129$, $T=L/c$ and zero kicks, and report relative $L^2$ errors.

| Order | Steps over $T$ |
| --- | --- |
| 1, 2 and 3 | 512, 1024, 2048, 4096 |
| 4 | 32, 64, 128, 256 |

Require every adjacent order within $p\pm0.1$ and the 256-step
ETDRK4 error at most $10^{-8}$. Check that the independent profile
contains negligible energy beyond the retained band for these
errors. Report the additional 4,096-step ETDRK4 profile error as
a spatial and round-off control. These are deterministic temporal
orders on one smooth fixture.

## B2 · PASS · Supplied-path energy balance

Use $a=b=g=1$, $L=2\pi$, $N=33$, ETDRK4 and
$u_0=0.2\cos x+0.08\sin 2x+0.06\cos 3x$. Fix
$h\in\lbrace0.02,0.01\rbrace$, $T=0.4$, $\sigma=0.3$, $q_1=1$ and $q_2=1/4$,
with other powers zero. In each pair use the deterministic supplied
kick of amplitude $\sqrt{2h\sigma^2q_j}$ and angle
$2\pi(n+1)j/\sqrt5$ for steps $n=0,\ldots,T/h-1$.

Use $\Vert u\Vert_g^2=\int(u^2+g u_x^2)\thinspace dx$. Applying
$1-g\partial_{xx}$ to the drift and integrating by parts gives
zero energy derivative in the alias-free Galerkin system. Compute
the three quadratic terms in
```math
\|u_{n+1}\|_g^2
 =\|\Phi_h(u_n)\|_g^2
 +2\langle\Phi_h(u_n),\xi_n\rangle_g+\|\xi_n\|_g^2
```
with independent Fourier differentiation and physical quadrature.
Require relative normwise closure at $10^{-12}$. Report the
accumulated signed drift defect and require its magnitude divided
by $T\sigma^2\sum_\ell (1+gk_\ell^2)q_\ell$ to be at most $10^{-5}$.
The sum uses the real coordinates, so a nonzero harmonic pair
contributes twice. This denominator is also the expected
energy injection from the independent centred kicks.

## B3 · PASS · Exact finite-grid covariance

With $b=0$, zero initial data, the B2 grid and spectrum plus
$q_0=1/2$, and $h=1/64$, apply the implemented kick map to fixed
unit-normal inputs. Compose the exact linear propagator and
supplied kicks at $t=h$ and $t=8h$. Its phase has unit modulus,
including the zero phase at DC. Each real variance is therefore
$t\sigma^2q_j$ in the post-inversion convention. Compute
$MM^\mathsf T$ from the implemented unsampled normal-to-state map
and compare to the diagonal reference with relative normwise
error at most $10^{-12}$, checking unforced and cross-mode
covariances as well. Repeat with weights $q_j/(1+gk^2)^2$ to
verify the documented pre-inversion convention. Check the
angular phase at each resolved mode against the independent
one-step multiplier to $10^{-12}$.

Allocate two CPU worker-hours for B1–B3. Record the frozen commit,
residual, order table, energy defects and covariance comparison.
Any later stochastic study needs a separate registered design after
the deterministic gates pass.
