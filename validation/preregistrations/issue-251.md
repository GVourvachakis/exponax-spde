# #251 preregistration draft · stochastic Ostrovsky equation

23 December 2026. Design for review under D68. The public model is a
one-dimensional periodic equation with additive forcing and fixed zero
spatial mean. Run O1–O5 in float64 using deterministic inputs before
drawing any random key. This registration schedules no sampled runs.

## Equation and conventions

Use the angular wavenumbers $k=2\pi j/L$ and
$$
dA=\left[-\frac{\alpha}{2}\partial_x(A^2)-\beta\partial_x^3 A+
         \gamma\partial_x^{-1}A\right]dt+\sigma\,dW.
$$

On a nonzero mode the inverse derivative multiplies by $1/(ik)$ and
the symbol is $i(\beta k^3-\gamma/k)=-i\omega_k$.
The DC state and forcing are fixed at zero. Use the corrected complex
ETDRK weights and the conservative quadratic flux. The default mask
keeps $|j|\le\lfloor(2/3)\lfloor N/2\rfloor-1\rfloor$.
Use independent real orthonormal sine and cosine forcing coordinates
at each positive forced index. With modal weight $q_j$, each coordinate
has variance rate $\sigma^2q_j$.

[Grimshaw and Helfrich (2008)](https://doi.org/10.1111/j.1467-9590.2008.00412.x)
give the deterministic rotating long-wave equation and its KdV
special case. The real-line theorem of
[Yan, Yang and Duan (2019)](https://doi.org/10.1016/j.jde.2019.06.003)
uses their positive-dispersion sign combination, with rotation. The
local result assumes $\mathcal F_0$-measurable $H^s(\mathbb R)$ initial
data almost surely, $s>-3/4$, and a spatial noise operator that is
Hilbert–Schmidt from $L^2(\mathbb R)$ both into $H^s$ and into their
low-frequency weighted $\dot H^{s,-1/2+\epsilon}$ space. The global
result takes $s=0$ with the corresponding noise hypothesis and
$L^2(\mathbb R)$ initial data. These hypotheses concern the real-line
problem. The tests below concern a finite periodic lattice and
deterministic ETDRK order.

## O1 · PASS · Linear phase and the zero-rotation limit

Use $L=2\pi$, $N=33$, $h=1/64$, $\alpha=0$, $\gamma=0.4$,
$\beta=\pm1$ and zero kicks. Check all nonzero resolved indices on
unit sine and cosine inputs against $e^{-i\omega_k h}$ with maximum
normwise relative discrepancy at most $10^{-12}$. Verify the zero DC
state. Repeat at $\gamma=0$ and $\alpha=1$ against
`StochasticKortewegDeVries` with $b_1=\alpha$, $a_3=\beta$,
zero diffusion and hyperdiffusion, and the same mask and order.
Use the O3 initial field and zero terminal kicks with the same bound.

## O2 · PASS · Independently computed travelling waves

Use $L=2\pi$, $N=33$, $\alpha=1$, $\gamma=0.4$, $\beta=\pm1$, and
$A(0)=1$ at the crest. In the retained even cosine subspace, solve
for the coefficients $a_j$ and speed $c$ with an independent Newton
solve, initial guess $\cos x$ and $c=\gamma-\beta$. The integrated
travelling-wave equation gives
$$
(-c-\beta k^2+\gamma/k^2)a_j+
   \frac{\alpha}{2}\,[A^2]_{j,\cos}=0
$$
on nonzero retained indices, with $\sum_j a_j=1$. Evaluate the
quadratic projection by exact convolution of the two-sided cosine
coefficients. Require maximum residual at most $10^{-12}$, and
verify the residual with oversampled trigonometric quadrature.
Compare 1,024 zero-kick ETDRK4 steps over $T=L/|c|$ with the
translated profile. Require relative $L^2$ error at most $10^{-8}$.
The review prototype speeds −0.567130 and 1.343431 identify the two
branches. Report the converged speeds and residuals.

## O3 · PASS · Deterministic ETDRK orders

Keep the O2 box, grid and coefficients. Set
$A_0=0.2\cos x+0.08\sin 2x+0.06\cos 3x$ and $T=1/4$. Use the
independent real-coordinate Galerkin right-hand side, with the
convolution assembled by direct summation, in SciPy DOP853. Use
`rtol=2e-13`, `atol=2e-15`, then tighten to `3e-14` and
`3e-16`. Require the reference shift to be below 1% of the finest
error. Report relative $L^2$ errors for both signs of $\beta$.

| Order | Steps over $T$ |
| --- | --- |
| 1 | 256, 512, 1024, 2048 |
| 2 | 128, 256, 512, 1024 |
| 3 | 64, 128, 256, 512 |
| 4 | 32, 64, 128, 256 |

Require each adjacent order to lie within $p\pm0.1$.
O2's travelling waves serve as a separate test of phase and profile
accuracy.

## O4 · PASS · Supplied-path energy balance

Keep the O3 field and coefficients. Use ETDRK4, $T=0.4$,
$h\in\{0.02,0.01\}$, $\sigma=0.3$ and $q_1=1,q_2=1/4$.
Set all other powers to zero. At step $n=0,\ldots,T/h-1$
supply $\sqrt{2h\sigma^2q_j}$ times the unit vector with angle
$2\pi(n+1)j/\sqrt{5}$ in each of the two real harmonic planes.
Each supplied kick then has squared norm $h\,\operatorname{tr}Q$,
where $Q$ includes both harmonics and $\sigma^2$.

Integration by parts makes the conservative quadratic term
orthogonal to $A$. Both linear multipliers are skew, so the exact
alias-free drift conserves $L^2$. For the implemented drift
$\Phi_h$ verify
$$
\|A_{n+1}\|^2=\|\Phi_h(A_n)\|^2+
  2\langle\Phi_h(A_n),\xi_n\rangle+\|\xi_n\|^2
$$
to relative normwise $10^{-12}$, using independent physical-grid
quadrature. Report the signed accumulated drift defect
$\sum_n(\|\Phi_h(A_n)\|^2-\|A_n\|^2)$
and require its magnitude divided by $T\operatorname{tr}Q$ to be
at most $10^{-5}$. For the centred independent stochastic kicks,
conditional expectation removes the cross term. The expected energy
is initial energy plus $T\operatorname{tr}Q$ plus the expected
accumulated numerical drift defect. The supplied-path bound concerns
these fixtures.

## O5 · PASS · Exact finite-grid covariance

Disable the flux, keep both O1 dispersion signs and the O4 spectrum,
and start from zero. At $t=h,8h$ with $h=1/64$, apply the implemented
kick map to fixed unit normals and compose the steps with supplied
kicks. The angular phase is an orthogonal rotation in each harmonic
plane. Thus each one-step covariance is $\sigma^2 q_jh I_2$, and the
terminal covariance is $\sigma^2q_jt I_2$. Compute $MM^\mathsf T$
from the implemented linear map $M$. Require the full covariance
including cross-mode entries to meet the $10^{-12}$ relative
normwise bound. Verify that every unforced covariance row and column
and the DC state are zero. Confirm variance units in the physical
basis by the factor $\sqrt{\Delta x}$ in the orthonormal transform.

Allocate two CPU worker-hours for O1–O5. Record the frozen commit,
oracle residuals, both dispersion signs and all verdicts. A stochastic
diagnostic needs a separate registered design and begins only after the
deterministic gates pass.

## 23 December 2026 addendum · O3 independent reference precision

Round 128 O3 failed its reference-convergence check at order 3. The
shift was 1.969e-12 for β = +1 and 1.962e-12 for β = −1, above
1% of the respective finest-step errors. Those rows remain archived
as FAIL. An independent 40-digit calculation isolated the cause to
the absolute tolerance on unit Fourier coefficients. The earlier
cross-check used raw transform coefficients, which are 33 times larger
and made the same absolute tolerance 33 times stricter.

Under D71, rerun the entire O3 gate with the original scheme, fixture,
ladders, order bands and reference-accuracy requirement. For the same
direct-convolution Galerkin right-hand side in unit Fourier coefficients,
compare DOP853 at relative tolerances 1e-13 and 3e-14, each with absolute
tolerance 1e-18, and an independent 40-digit mpmath Taylor solution.
Use 64 uniform Taylor steps of order 18 over the registered interval.
For positive j in 1…9, put w[j] = β j³ − γ/j and use

$$
(n+1)a_{n+1,j}
= i w_j a_{n,j}
  - \frac{i j}{2}\sum_{r=0}^{n}\sum_\ell a_{r,\ell}a_{n-r,j-\ell},
$$

where the second sum keeps both indices in the retained band, negative
modes are conjugates and the mean is zero. Compare every pair of the
three reference solutions in relative L² norm. Every difference must
be below 1% of the finest error at every order, using the Taylor
solution as the order reference. This addendum changes only the O3
independent references and precedes the rerun.
