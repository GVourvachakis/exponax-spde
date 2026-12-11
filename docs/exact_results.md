# Exact pathwise references

## Spatially uniform noise and random Galilean translation

Consider a periodic scalar equation with quadratic convection,

$$
du=[L u-b u\,u_x]\,dt+dG(t).
$$

The constant-coefficient linear operator $L$ has DC eigenvalue $-r\leq0$,
and $G$ is spatially uniform. Let $m$ solve $dm=-r m\,dt+dG$ with the
initial spatial mean as its initial value. Let $v$ solve the deterministic
equation with centred initial data. The solution on the same realised path is

$$
u(t,x)=m(t)+v(t,x-X(t)),
\qquad X(t)=b\int_0^t m(s)\,ds.
$$

The chain rule contributes $-b m\,v_x$ from the shift and $-r m\,dt+dG$
from the mean. The shift has finite variation, so it contributes no Itô
correction. For the conservative convention $-b_1\partial_x(u^2)/2$,
the cross term $2mv$ gives $-b_1m\,v_x$, hence $b=b_1$. The
non-conservative convention $-b_1u\,u_x$ gives the same coefficient in
one dimension. Wadati used this transformation for stochastic KdV.
[Wadati (1983)](https://doi.org/10.1143/JPSJ.52.2642)

A Fourier Galerkin projector that retains the constant commutes with
translation and differentiation. Multiplication by the mean preserves the
retained space, so the identity holds for any such Fourier truncation.
The pseudo-spectral test uses alias-free products. For the height-form Kuramoto–Sivashinsky
stepper, the nonlinearity depends on spatial gradients and its DC output
vanishes. The mean decouples without translating the deterministic height.

## Coupled reference and predicted error

On a one-dimensional domain of length $\ell$, use
`Modes([(0,)])` and `mean_noise=True`. The real white-grid DC coefficient
has variance $N$. At $r=0$ the package multiplies it by
$\sigma\sqrt{h/(\ell/N)}$. The physical forcing amplitude is therefore
$s=\sigma/\sqrt{\ell}$, and replay uses a raw DC kick of $Ns\,\Delta W$.

Draw exact jointly Gaussian pairs $(\Delta W_i,I_i)$ on the fine grid,
with $I_i=\int_0^{h_f}(h_f-s')\,dW_{t_i+s'}$. Their variances are
$h_f$ and $h_f^3/3$, with covariance $h_f^2/2$. The coarse kick sums
the fine kicks. The coarse integrated increment adds the remaining time
times each earlier fine kick. At the final time compute
$\int_0^T W(s')ds'=\sum_i[h_fW(t_i)+I_i]$. Multiply each deterministic
terminal Fourier coefficient by $\exp(-i k X(T))$, where $k$ is the
physical angular wavenumber, and add $Ns W(T)$ at DC.

With $r=0$, the deterministic part of the ETDRK step holds the mean at its
left-endpoint value. The missing shift is $b s\sum_j I_j$ on the coarse
intervals. Its variance is exactly $b^2s^2T h^2/3$. Taylor expanding the
translation gives the leading terminal error

$$
\operatorname{RMS}(u_h(T)-u(T))
\sim h\,|b|s\sqrt{T/3}\,\|v_x(T)\|_{L^2}.
$$

This prediction isolates the stochastic contribution. ETDRK1 also has
a deterministic error of order $h$. The exact-path tests cover 1-D
Burgers and conservative Kuramoto–Sivashinsky, check both convection forms, and check
the decoupled mean in height-form Kuramoto–Sivashinsky.
[Validation evidence](validation_evidence.csv)

## Multiplicative heat flow with a spatially constant factor

??? example "Exact periodic integrating factor"

    For $dX=AX\,dt+sX\,d\beta$, scalar Brownian multiplication commutes with
    the heat operator and each spectral mask. The Itô product rule gives

    $$
    X_T=e^{s\beta_T-s^2T/2}e^{TA}X_0.
    $$

    On the periodic grid of length $L$, `Modes([(0,)])` selects DC. The raw
    constant Fourier coefficient of a real white draw has variance $N$.
    The factor $\sqrt{h/dx}$ and inverse transform normalisation $1/N$ give
    physical variance $h/(N\,dx)=h/L$. Thus $s=\sigma/\sqrt L$.
    A spatially constant product preserves every Fourier mode, so it
    creates no aliasing under any dealiasing mask.

    This is the periodic counterpart of the scalar integrating factor in
    Example 1 of von Hallern, Mißfeldt and Rößler. In the Dirichlet example,
    the coefficient acts as a scalar multiplier on the sine modes.
    [Example 1](https://arxiv.org/pdf/2412.08299#page=12) ·
    [Exact reference tracking](https://github.com/GVourvachakis/exponax-spde/issues/120)

??? example "Measured strong order at the exact reference"

    Mean-only forcing used intensity 0.4 on a 16-point grid with steps
    from 1/8 to 1/128. The first study used 9,600 paths per level.
    ERKM1.5 used 7,104 paths per level with separate keys. Both designs
    passed the predeclared order bands.

    | Method | Paired slope, 99% interval | Independent slope, 99% interval |
    | --- | --- | --- |
    | Wagner–Platen | 1.500 [1.483, 1.517] | 1.492 [1.478, 1.506] |
    | ERKM1.5 (independent study, 7,104 paths per level) | 1.499 [1.482, 1.517] | 1.514 [1.494, 1.533] |
    | Milstein | 0.994 [0.973, 1.016] | 0.988 [0.969, 1.007] |
    | Euler–Maruyama | 0.506 [0.489, 0.523] | 0.490 [0.475, 0.505] |

    With a nonzero cubic drift and smooth spatial Matérn noise, the paired
    slopes were 1.598 [1.565, 1.631] for Wagner–Platen and 1.046 [1.031,
    1.059] for Milstein against a fine Wagner–Platen reference. These are
    **DIAGNOSTIC**. The cubic is not globally Lipschitz.

    See the [frozen evidence CSV](validation_evidence.csv) for the
    `test_multiplicative_ewp_exact_order`, `test_erkm15_exact_order`
    and spatial-cubic rows.


??? example "Cole–Hopf"

    Start from $Z_0=1+\eta\cos(kx)$ with $0<\eta<1$. Heat flow gives
    $Z=1+\eta e^{-\nu k^2t}\cos(kx)$. Compare the centred $H=\log Z$ and
    $u=-2\nu\partial_x H$ to the height Kuramoto–Sivashinsky and conservative Burgers solvers.
    For centred Kardar–Parisi–Zhang use `second_order_scale=-nu`, `fourth_order_scale=0`
    and `gradient_norm_scale=-2*nu`. The Cole–Hopf fields are not
    bandlimited. Their errors decrease under separate space and time
    refinements, not by exact equality at a fixed spectral truncation.

    Mean-mode-only Itô noise multiplies the heat field by
    $\exp(s\beta_t-s^2t/2)$, where $s^2=\sigma^2 q_0/L$ in 1-D. Its
    logarithm adds only a spatial constant. Centred height and the
    velocity computed with the same discrete derivative therefore agree
    to round-off with the deterministic heat transform. The log-moment
    gate tests the exact diagonal control, not a time-discrete EM or
    Milstein step.

    With smooth spatial forcing, [checks 3–4](https://github.com/GVourvachakis/exponax-spde/issues/178)
    passed the 18 exact discrete heat-chain moment comparisons and the fixed-grid
    heat slope gate (0.526, paired 99% interval [0.518, 0.535]). The centred-height
    and velocity comparisons and grid ladders remain diagnostic. Neither test
    establishes a continuum Cole–Hopf identity or covers space–time white noise.

    [Verification rows](validation_evidence.csv) ·
    [Hopf](https://doi.org/10.1002/cpa.3160030302) ·
    [Cole](https://doi.org/10.1090/qam/42889)

## Gaussian absolute equilibria with matched noise

??? example "Burgers–Hopf and 2-D vorticity"

    Retained real Fourier coordinates are orthonormal in physical volume
    $V=L^d$. For a conjugate pair, a raw forward-transform coefficient is
    $N^d(y_c-i y_s)/\sqrt{2V}$. Self-conjugate DC and Nyquist coefficients
    are $N^d y/\sqrt{V}$ without a sine partner. The tests omit these
    special modes for the mean-zero absolute equilibria.

    The alias-free Galerkin drift preserves phase volume and energy for
    Burgers–Hopf, and also enstrophy for vorticity. Independent coordinate
    variances are $C_j=1/(2\beta)$ and
    $C_j=(a/|k_j|^2+b)^{-1}$ respectively. Damping $d_j$ and variance
    rate $2d_j C_j$ preserve this same Gaussian under the linear
    Ornstein–Uhlenbeck update. The continuous-time nonlinear and linear
    generators therefore also preserve it in combination. This does
    not imply exact invariance of the numerical nonlinear time step.

    The tests start in the target law, with no burn-in, and use an
    alias-free two-thirds mask. They check the nonlinear conservation
    rates, Jacobian divergence and finest-step moments. Coarse-step
    deviations are diagnostics. [Majda–Timofeyev](https://doi.org/10.1073/pnas.230433997)
    · [Kraichnan–Montgomery](https://doi.org/10.1088/0034-4885/43/5/001)
    · [Frozen tests](validation_evidence.csv)

??? example "Long-horizon Gaussian checks"

    The $T=1$ experiment is a short-horizon check. The supplementary
    experiment uses the same matched generators, with $T=20$ for Burgers
    and $T=14$ for vorticity. Both exceed or equal two inverse slow-mode
    damping rates and five eddy turnovers. Define one turnover as
    $\ell/U_{\rm rms}$, where $\ell=L/(2\pi k_{\min})$ and
    $U_{\rm rms}=\sqrt{2\mathbb E[E]/|D|}$. Here $k_{\min}$ is the smallest
    nonzero integer wave-number magnitude in the retained space, and
    $|D|$ is the domain volume.

    The initial ratios are reported separately because the paths start
    from the target Gaussian. The finest-step gate checks the aggregate
    variance and every retained real coordinate. Coarse-step bias is
    diagnostic. A fitted slope is not interpreted if no coarse-step
    deviation exceeds three standard errors. [Evidence](validation_evidence.csv)

    A Burgers–Hopf supplement couples six levels at the longer horizon,
    including two corrected orders. The common path reduces sampling noise
    in adjacent-level differences. The ordinary coarse relative deficit
    recedes as the step is refined. Signed biases and fitted weak slopes
    are diagnostic, while the cosine–sine symmetry family is gated across
    all levels and methods. [Evidence](validation_evidence.csv)

## Linearised thermal Cahn–Hilliard–Cook

??? example "Finite-time modal power"

    For mobility $M$, free-energy curvature $f''$ and
    $\kappa=|k|^2$, put $a_k=-M\kappa(f''+\gamma\kappa)$ and
    $r_k=2Mk_BT\kappa$. In the real coordinates above,

    $$
    S_k(t)=e^{2a_kt}S_k(0) + r_k\frac{e^{2a_kt}-1}{2a_k}.
    $$

    At $a_k=0$ the noise term is $r_kt$. DC is unchanged. Stable modes
    have a stationary power while growing spinodal modes do not. The
    regression test uses the exact linear Gaussian transition at a
    coarse step, tests both curvature signs at two times, and includes
    Nyquist powers. The continuum point-variance warning in 2-D does
    not invalidate the finite-grid Gaussian law.
    [Grant et al., Eqs. (2.6)–(2.10)](https://doi.org/10.1103/PhysRevB.31.3027)
    · [Frozen tests](validation_evidence.csv)

## The one-dimensional Allen–Cahn Gibbs law

The periodic Galerkin equation has reversible density proportional to
$\exp(-E/\varepsilon)$ in real orthonormal coordinates. A time integrator
need not preserve it. [Berglund](https://doi.org/10.48550/arXiv.1901.07420)

??? example "Projection, noise and the independent reference"

    This is the finite-dimensional counterpart of the Gibbs law relative
    to the massive Gaussian free field in Berglund's Theorems 2.5.5–2.5.6
    and Eqs. (2.5.4)–(2.5.7).

    The energy integrated over the periodic interval is

    $$
    E(u)=\int_0^L\left(\frac\nu2 |u_x|^2+\frac a2 u^2+\frac g4 u^4\right)dx.
    $$

    The cubic gradient in the retained space is $gP[(Pu)^3]$.
    The half-rule has $K=3$ at $N=16$ and $K=7$ at $N=32$. Since
    $4K<N$, the mesh quadrature integrates the quartic and every
    retained-mode cubic test product exactly. The drift is recovered
    from a deterministic first-order ETDRK step and checked against
    the gradient of an independently evaluated energy.

    In the raw Fourier transform, the constant coordinate is scaled
    by $N/\sqrt L$ and the cosine/sine pair by $N/\sqrt{2L}$.
    The package's white-grid factor $1/\sqrt{dx}$ therefore makes
    each of the retained real coordinates a standard Brownian motion
    before multiplying by $\sqrt{2\varepsilon}$. The noise and initial
    field have no unretained components.

    The reference integrates with independent Gaussian draws, reweighted
    by the exponential of the energy difference divided by
    $-\varepsilon$. It reports effective sample size and a ratio SE,
    and is checked against the exact quadratic Gaussian case. The
    convex test uses an independent negative linear reaction and the
    stock masked quartic. It checks ordinary ETDRK against this reference.
    Double-well mixing, corrected ETDRK, coarse-step bias and spatial
    refinement are diagnostic. [Evidence](validation_evidence.csv)

??? example "Fresh modal-power and symmetry gates"

    Exact projection, an invariant zero start and isotropic forcing in
    each cosine/sine pair imply translation invariance in law at every
    step. The mode power is the sum of the two squared coordinates. A
    separate zero-target symmetry family compares their difference. Raw
    kick covariance was checked on 262,144 draws per grid. Each of the
    two gate families uses a 1% Bonferroni correction across both grids.
    The covariance of the coordinates is kept inside the per-path sum.

    At both resolutions, fresh convex ETDRK1 trajectories met the power
    and symmetry gates. The historical 32-point coordinate-wise miss
    remains diagnostic and did not decide either gate. Coupled adjacent
    differences, corrected ETDRK and double-well mixing are diagnostic.
    [Verification evidence](validation_evidence.csv)


## Invariant-law time-step bias

??? example "Gibbs law and Burgers–Hopf · DIAGNOSTIC"

    Adjacent-step differences on shared paths reduce the sampling variance
    of the weak-bias fits. Coarse corrected ETDRK introduced larger bias
    than plain ETDRK in the Gibbs study, despite smaller resolved changes
    on finer levels and higher fitted weak orders. The four-mode
    Burgers–Hopf study showed smaller differences with corrected ETDRK4.
    Neither result determines the bias of another stationary observable.
    [Frozen evidence](validation_evidence.csv) ·
    [Scheme guidance](higher_order_additive.md#choosing-a-scheme)
