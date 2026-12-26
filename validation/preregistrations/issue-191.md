# #191 preregistration draft · stochastic free-slip Rayleigh–Bénard convection

22 December 2026. This is a design for review before implementation and
sampling. Scope follows [D59](https://github.com/GVourvachakis/exponax-spde/issues/191#issuecomment-7704252209).
Verification uses deterministic covariance as the gate and Monte Carlo
only to confirm the random-number path, per D67.

## Equations, walls and horizontal mean

On $0\le x<L_x$, $0\le z\le 1$, use the layer height, thermal-diffusion
time and plate temperature difference as units. Let the total temperature
be $1-z+\theta$. Use
$(u,w)=(-\psi_z,\psi_x)$, $\omega=\Delta\psi$, and
$J(\psi,f)=\psi_x f_z-\psi_z f_x$. Write the equations as

```math
d\omega=(\Pr\,\Delta\omega+\Pr\,\mathrm{Ra}\,\theta_x-J(\psi,\omega))\,dt
        +dW_{\omega},
\qquad
d\theta=(\Delta\theta+\psi_x-J(\psi,\theta))\,dt.
```

Fourier modes impose horizontal periodicity. Vertical sine bases for
$\psi$, $\omega$ and $\theta$ impose $\psi=\omega=\theta=0$ at the plates.
Thus $w=0$ and $u_z=0$ there, and the plate temperatures are fixed.
The horizontal velocity uses a vertical cosine basis and its derivative
uses a sine basis. Retain the horizontally averaged, depth-dependent
shear, including the $k_x=0$ vorticity modes. Fix the two wall streamfunction
values to the same constant, use zero for that constant, and omit the
spatially uniform horizontal velocity and its forcing. This sets the bulk
horizontal momentum to zero and allows convectively driven mean shear.

For the specified body forcing, use divergence-free additive
white-in-time acceleration on selected velocity modes. In an
orthonormal real sine-in-$`z`$ vorticity mode $e_{j,n}$, let
$d=k_j^2+(n\pi)^2$ and give the acceleration streamfunction coefficient
$-\sqrt{q}/d$ on its independent standard Wiener coordinate. Its curl
supplies vorticity variance rate $q$. The nonzero horizontal sine and cosine
harmonics of $e_{j,n}$ have normalisation $\sqrt{4/L_x}$ on the layer.
For the linear and random-number fixtures use $q=0.36$ on both real
harmonics of each $(j,n)\in\lbrace1,2\rbrace\times\lbrace1,2\rbrace$. All other forcing
coordinates, including $k_x=0$ and temperature, have zero variance.
This specifies a body force. Thermal and random-stress flux models
fall outside the proposed tests.

## PASS R1 · Linear dispersion and stationary threshold

With the Jacobians and forcing off, each pair $(\omega_{\cos},\theta_{\sin})$
or $(\omega_{\sin},-\theta_{\cos})$ has the real block

```math
A=\begin{pmatrix}
-\Pr d & \Pr\,\mathrm{Ra}\, k_j\\ k_j/d & -d
\end{pmatrix}.
```

Use the analytic roots
$-(1+\Pr)d/2\pm\sqrt{(1-\Pr)^2d^2/4+\Pr\thinspace\mathrm{Ra}\thinspace k_j^2/d}$.
For $k_j>0$ the neutral curve is
$`\mathrm{Ra}_c(k_j,n)=d^3/k_j^2`$. The continuous minimum is at
$n=1$, $k_c=\pi/\sqrt{2}$, with $`\mathrm{Ra}_c=27\pi^4/4`$.
Set $L_x=2\sqrt{2}$, horizontal resolution 32 and 16 interior vertical
sine degrees of freedom. Use $\Pr=1,10$, $j=1,2,3$ and $n=1,2$.
Compare at $\mathrm{Ra}/\mathrm{Ra}_c=0.9,1,1.1$, with $h=1/256$.
Use independent NumPy/SciPy modal matrices on both unit coordinate inputs.
Require relative normwise maximum error at most $10^{-12}$ for the
one-step map and for the analytic growth rates, scaling the eigenvalue
error by $\max(d,\Pr d)$ at neutrality. Additionally require
$`|P_{ij}-P_{ij,\mathrm{ref}}|/|P_{ij,\mathrm{ref}}|\le 10^{-10}`$
for each nonzero reference entry of the one-step map $P=e^{hA}$.
The normwise bound covers exact zeros. The fundamental must be
stable, neutral to that bound, and unstable in that order. Check that the
minimum on the tested lattice occurs at $(j,n)=(1,1)$. At $j=0$ verify
the two independent diffusion laws and zero bulk horizontal momentum
for an admissible vertically sheared mean state.

## PASS R2 · Exact linear covariance

Use the R1 box and grid at $\mathrm{Ra}=0.8\mathrm{Ra}_c$, $\Pr=1$,
$h=1/256$ and the specified body force. Within each real pair set
$G=(\sqrt{0.36},0)^\mathsf{T}$. Compute independently

```math
C(t)=\int_0^t e^{sA}GG^\mathsf{T}e^{sA^\mathsf{T}}\,ds.
```

Reference each block with Gauss–Legendre integration of SciPy matrix
exponentials. Use 32 and 64 nodes and require their relative normwise
difference at most $10^{-14}$. Check $t=h,8h$. Evaluate the implemented
coefficient map from supplied standard normals with zero-state
differentiation, compose the eight steps with the implemented
propagator, and compute $M M^\mathsf{T}$ on host. Require diagonal and
off-diagonal entries together to meet the $10^{-12}$ relative
normwise bound against $C(t)$, including the velocity–temperature
cross-covariance. For every entry of every forced block at $t=h,8h$,
also require
```math
\frac{|C_{ij}-C_{ij,\mathrm{ref}}|}
{\sqrt{C_{ii,\mathrm{ref}}C_{jj,\mathrm{ref}}}}\le 10^{-10}.
```
Retain the independent quadrature convergence check above. Check
cross-mode blocks and unforced modes to
$10^{-12}$ of the largest nonzero target entry. Independently solve the
stable continuous Lyapunov equation and check its discrete invariance
under the implemented $e^{hA}$ and $C(h)$ at the same tolerance.
Use supplied-zero and fixed unit inputs for these gates.

### Random-number path confirmation · DIAGNOSTIC

Use 512 independent paths, folded by the path index from root
`191125101`. Compare one keyed sample with its own supplied-normal
replay and compare moments after whitening the 16 forced real
coordinates at $h$ with the independent covariance from R2. Across the
eight independent real pairs, the first whitened coordinate has exact
mean zero, variance one and square variance two. Pool those coordinates
across modes and paths for 4,096 observations. Report the mean with
exact standard error $1/64$ and the second moment with exact standard
error $\sqrt{2}/64$ (2.21%). Show the pooled diagnostics with two-sided
Bonferroni intervals at the 1% family level and report per-pair
observations descriptively. R2 determines the covariance verdict.
Use a fresh fixed root only under a dated addendum.

## PASS R3 · Lorenz projection

For the isolated three-mode Galerkin subspace, choose $k=k_c$,
$d=k^2+\pi^2$, $r=\mathrm{Ra}/\mathrm{Ra}_c=1.2$ and $\Pr=10$.
Use $\psi=A_1\sin(kx)\sin(\pi z)$ and
$\theta=B_1\cos(kx)\sin(\pi z)+C_2\sin(2\pi z)$.
Project each RHS term onto these modes after evaluating it.
In rescaled time $\tau=(k^2+\pi^2)t$, use
$X=\pi k A_1/(\sqrt{2}d)$, $Y=\pi r B_1/\sqrt{2}$ and
$Z=-\pi r C_2$. The independent target drift is

```math
\frac{dX}{d\tau}=\Pr(Y-X),\qquad
\frac{dY}{d\tau}=rX-Y-XZ,\qquad
\frac{dZ}{d\tau}=XY-\frac{4\pi^2}{d}Z.
```

Require the projected drift to meet the $10^{-12}$ normwise relative
bound on $(X,Y,Z)=(0.25,-0.125,0.05)$, its three unit vectors and
$(0.1,0.2,-0.3)$. Use independent exact trigonometric projection and
the analytic Lorenz coefficients above. The full model's retained
mean shear is outside this three-mode truncation.

Then take 32 ETDRK4 steps of size $1/64$ in $\tau$ from the registered
nonzero state. Use an independent NumPy/SciPy ETDRK4 on the displayed
Lorenz drift, with matrix φ functions from the augmented exponential.
Compare both zero kicks and the fixed supplied terminal kicks
$10^{-3}(\sin(n+1),\cos(n+1),0)$ for $n=0,\ldots,31$ in Lorenz units.
Map the identical kicks and initial coefficients to the PDE modes.
Require the maximum normwise relative state discrepancy over the
path to be at most $10^{-12}$. The comparison gates the truncation
and its discretisation.

## DIAGNOSTIC observations

For onset, use the same zero-bulk-momentum convention at
$\Pr=1,10$ and $\mathrm{Ra}=\mathrm{Ra}_c(1+\epsilon)$ with
$\epsilon=0.02,0.04,0.08$. Report
$\mathrm{Nu}=1+\langle w\theta\rangle$,
$\mathrm{Re}=\sqrt{\langle u^2+w^2\rangle}/\Pr$ and the
depth-dependent horizontal mean velocity. Retain mean shear in the
full simulation. Record time averaging and both grid and time
resolution alongside the values. Compare envelope coefficients to
Cross's free-boundary convention after converting the vertical length,
slow time and amplitude normalisations. Nusselt, shear and envelope
comparisons have descriptive verdicts and no acceptance bands. The
first implementation should record the precise averaging, resolution
and envelope fixtures by dated addendum before any diagnostic sampling.

## Pre-implementation review · 22 December 2026

R1 adds entrywise relative checks for nonzero entries of the one-step
map. Small off-diagonal entries can be accurate in a normwise
comparison even when the relative error in the coupling is large.
The independent review found a maximum entrywise error of $1.5\times10^{-15}$
for the package's block exponential on the reviewed R1 and R2 cases.

R2 adds the covariance bound scaled by reference standard deviations.
At $t=h$, the vorticity variance is about $1.2\times10^{-3}$, while
the temperature variance ranges from $1.4\times10^{-11}$ to
$1.5\times10^{-10}$. A normwise bound of $10^{-12}$ can therefore
admit a relative error of about $9\times10^{-5}$ in the smallest
temperature variance. Against 50-digit references, the independent
review found a maximum scaled discrepancy of $5.7\times10^{-15}$
for the package's kick covariance and a maximum entrywise relative
error of $1.2\times10^{-15}$ for 64-node quadrature. The
32-versus-64-node comparison differed by at most $2.2\times10^{-15}$.
Both changes were registered before implementation or sampling.

## Source scope

- [Saltzman (1962)](https://doi.org/10.1175/1520-0469%281962%29019%3C0329%3AFAFCAA%3E2.0.CO%3B2)
  supplies the finite-amplitude deterministic Galerkin construction.
  The forcing and finite-grid covariance references above are separate.
- [Lorenz (1963)](https://doi.org/10.1175/1520-0469%281963%29020%3C0130%3ADNF%3E2.0.CO%3B2)
  supplies the three-mode deterministic equations. The projection gate
  addresses these modes, with no bound from that paper for the full PDE.
- [Goluskin, Johnston, Flierl and Spiegel (2014)](https://doi.org/10.1017/jfm.2014.577)
  documents the interaction of free-slip mean shear with heat transport.
  Its observed heat-flux values set no finite-grid acceptance tolerance.
- [Cross (1980)](https://doi.org/10.1063/1.863198) derives deterministic
  amplitude equations at onset for free and rigid plates. Use the
  free-boundary coefficients for interpreting the envelope.
- [Newell and Whitehead (1969)](https://doi.org/10.1017/S0022112069000176)
  and [Segel (1969)](https://doi.org/10.1017/S0022112069000127) give the
  deterministic finite-bandwidth and slow-modulation derivations. The
  stochastic envelope comparison remains descriptive.

Budget two CPU worker-hours for gates and four for diagnostics.
Run one solver-heavy job at a time, freeze the code and fixture
before sampling, and report completed paths and attainment of
diagnostic precision at the budget boundary.

## 23 December 2026 addendum · coupled Lorenz split and random-number precision

This addendum precedes implementation and sampling. R1 and R2 retain
the bounds and fixtures above.

For R3 put the full coupled linear operator in the ETDRK4 propagator
and $\varphi$ weights:
```math
L=\begin{pmatrix}
-\Pr & \Pr & 0\\ r & -1 & 0\\ 0 & 0 & -4\pi^2/d
\end{pmatrix},
\qquad N(X,Y,Z)=(0,-XZ,XY).
```
Use the equivalent split in the convection stepper. A diagonal-only
split changes the 32-step comparison by about $1.2\times10^{-7}$ in the
reviewer's calculation. Register the three-mode comparison on a
$6\times4$ cell-centred Fourier–sine mesh with retained quadratic
indices $|j|\le1$, $n\le2$. Project every nonlinear stage to the retained
band. The three Lorenz modes form an invariant subspace of that
Galerkin truncation for the registered initial states and kicks. The
full solver retains horizontal shear on larger grids.

In the random-number diagnostic whiten each ordered real pair with
the inverse of the lower Cholesky factor of the independent $C(h)$.
Pool both whitened coordinates, giving $8\times2\times512=8192$
values. The exact mean SE is $1/\sqrt{8192}=0.01105$, and the exact
relative SE of the second moment is $\sqrt{2/8192}=1.5625$%.
Also pool the products of the two coordinates within each pair,
giving 4,096 observations for the zero cross-moment, with exact
SE $1/64$. Use the registered root and path folding. The 1% two-sided
Bonferroni diagnostic intervals cover the three pooled moments.
Also report per-pair results descriptively. A further diagnostic records
the 28 distinct first-coordinate cross-products between different pairs.
For each product mean use exact SE $1/\sqrt{512}$ and a separate 1%
Bonferroni family. Report the empirical SE of the mean of the per-path
eight-pair averages against its exact value $1/64$. This checks the
independence used in the pooled intervals. Estimate the observed relative
SE of the pooled second moment from the 512 independent path averages and
assert that it is at most 4%.
The random-number verdict stays **DIAGNOSTIC**. Run the deterministic
R1–R3 gates before the random-number confirmation.

## 23 December 2026 addendum · multimode advection and temporal order

R4 uses deterministic inputs and leaves the R1–R3 fixtures and the
registered random-number diagnostic unchanged. Use the horizontal
basis $(1,\cos(jkx),\sin(jkx))$ and the vertical basis
$\sin(n\pi z)$, where $k=2\pi/L_x$. On the $16\times12$ solver grid
use all retained modes, $0\le j\le5$ and $1\le n\le7$. Let
$\ell=0$ for the mean, $2j-1$ for cosine and $2j$ for sine. In the
unscaled trigonometric basis initialise mode $(\ell,n)$ with
```math
\omega_{\ell n} =
 \frac{8\cos(2\ell+3n)}{1+j^2+n^2},
\qquad
\theta_{\ell n} =
 \frac{0.12\sin(3\ell+2n)}{1+j^2+n^2}.
```
Set $L_x=2\sqrt2$. This includes depth-dependent mean shear and
both horizontal harmonic orientations.

**R4a.** Form $\psi_k=-\omega_k/(k_x^2+n^2\pi^2)$
in an independent real trigonometric basis. Evaluate the exact
derivatives and products on a $24\times24$ horizontal-periodic,
vertical-midpoint quadrature. This quadrature integrates all
products with the retained target harmonics exactly. Compare both
projected Jacobians with the stepper's deterministic tendency
minus its linear tendency at $\Pr=1$, $\mathrm{Ra}=0$. Require
relative maximum error at most $10^{-12}$ for each field.

**R4b.** From those same projected Jacobians, check the vorticity
pairings against $\omega$ and $\psi$ and the temperature pairing
against $\theta$. Each absolute pairing divided by the product of
the corresponding spatial $L^2$ norms must be at most $10^{-12}$.
Periodicity and impermeability make advection skew under these
pairings. Orthogonal Galerkin projection preserves them.

**R4c.** At $\Pr=2$, $\mathrm{Ra}=900$, integrate the full nonlinear
drift to $T=0.02$ with zero kicks and 16, 32, 64 and 128 equal steps.
The independent real-coordinate Galerkin system uses the same
quadrature construction and SciPy DOP853 at relative and absolute
tolerances $2\cdot10^{-13}$ and $2\cdot10^{-15}$. Compare with a
reference tightened to $3\cdot10^{-14}$ and $3\cdot10^{-16}$ and
require the shift to be below 1% of the finest measured error.
Measure the final relative $L^2$ error of the two channels together.
Require slopes in $[3.9,4.1]$ on the last two adjacent pairs.
