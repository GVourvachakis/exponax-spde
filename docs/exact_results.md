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
The pseudo-spectral test uses alias-free products. For the height-form KS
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
Burgers and conservative KS, check both convection forms, and check
the decoupled mean in height-form KS.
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
