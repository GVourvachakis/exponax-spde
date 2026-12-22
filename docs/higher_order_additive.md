# Experimental higher-order additive schemes

`StochasticReactionDiffusion` advances scalar periodic equations with drift
$\nu\Delta u+c u+f(u)$ and additive noise. Pass a pure JAX function as
`reaction` and the linear coefficient as `first_order_coefficient` (default −1).
Select ETDRK for orders 1–4 of the deterministic drift. ETDRK1 samples the
exact linear stochastic convolution. For space–time white driving, use
ETDRK1 as the baseline. Proposition 2.9 gives a $M^{-1}$ RMS lower
bound in a one-dimensional example for methods whose only stochastic inputs
are the grid-time linear convolutions. [Djurdjevac, Gerencsér and Kremp](https://arxiv.org/pdf/2406.03058#page=7) ([published version](https://doi.org/10.1214/25-AOP1818))

## Wagner–Platen choices

Let $A=\nu\Delta+c$, $S_h=\exp(hA)$ and $F$ be the masked reaction. The
stage draws the raw Wiener increment $\Delta W$ and $I=\int_0^h(h-s)\,dW_s$,
both including the spectral forcing amplitude. Its common correction is

$$
D=hF(Y)+DF(Y)\left[\frac{h^2}{2}(AY+F(Y))+I\right]
    +\frac{h^2}{4}P[f''(PY)c].
$$

Here $P$ applies the dealiasing mask and $c$ is the per-unit-time point
variance of the noise projected onto the nonlinear input. The masked Fourier
transforms project each input to a nonlinear product and each output. The
code differentiates the elementwise reaction by JAX automatic differentiation.

- `ewp` uses $S_hY+S_{h/2}[D+\Delta W+A(I-h\Delta W/2)]$, the additive
  reduction of Becker, Jentzen and Kloeden's Eq. (3).
- `ewp_ou` uses $S_hY+S_{h/2}D+O$, with $O=\int_0^h S_{h-s}\,dW_s$.
  The three increments share a Brownian path. The OU sampler uses orthogonal
  Gaussian regression and a series for the small-argument residual variance.

Replay accepts a two- or three-leaf increment. Coarsening sums the Wiener
increments, adds the elapsed-time weights to the integrated Wiener increments,
and propagates each OU contribution over the remaining fine steps. Both
schemes require additive noise on a periodic grid without reflection.
[BJK Eq. (3) and Lemma 3](https://doi.org/10.1137/15M1008762) · [Open text](https://arxiv.org/pdf/1309.4648)

## Scope of the order claim

??? example "Assumptions on the reaction and forcing"

    BJK assumes a strictly negative linear operator, regular initial data, smooth
    globally Lipschitz coefficients on the needed Hilbert scales, and bounded
    moments. Assumption 1 requires $\nu|k|^2-c>0$ for all retained modes, so $c<0$ when
    the grid includes the constant mode. For Allen–Cahn, set `reaction` to
    $u\mapsto-\lambda u^3$ and `first_order_coefficient` to $\lambda$.
    With positive diffusivity and Matérn decay $q_k\sim |k|^{-2\alpha}$, the
    weighted Hilbert–Schmidt condition gives $\beta<(2\alpha-d)/4$. When
    $\alpha>1+d/2$, the resulting sufficient noise exponent is
    $\min(3/2,(2\alpha-d)/4+1/2)^-$ under the other assumptions. With nonzero noise, EWP warns below
    $\alpha=2+d/2$.

    Smoothness of an elementwise function does not alone give the required
    Fréchet derivatives of its superposition on $L^2$. At fixed resolution the
    problem is a finite-dimensional SDE. For a smooth Lipschitz reaction the
    stochastic Taylor calculation motivates order $3/2$ for the two EWP variants.
    The measurements below are fixed-grid checks. Uniform estimates as the grid
    is refined and strong rates under rough noise require separate analysis.
    [Clason §2.3](https://arxiv.org/pdf/1708.04180) · [Kloeden–Platen Ch. 10](https://doi.org/10.1007/978-3-662-12616-5)

## Transform counts

??? example "FFT counts and how to count them"

    From a Fourier state, each ETDRK drift stage uses one inverse and one forward
    transform. Each EWP update uses two inverse and two forward transforms for
    the common correction. Keyed sampling adds one transform for ETDRK, two for
    EWP and three for EWP OU. Replay with supplied increments omits those sampling
    transforms.

    | Scheme | Keyed FFTs per Fourier step | Supplied increment FFTs |
    | --- | ---: | ---: |
    | ETDRK1 | 3 | 2 |
    | ETDRK2 | 5 | 4 |
    | ETDRK3 | 7 | 6 |
    | ETDRK4 | 9 | 8 |
    | EWP | 6 | 4 |
    | EWP OU | 7 | 4 |

## Frozen fixed-grid results

The periodic sine reaction uses $c=-1$, noise intensity 2, the half rule,
and time steps $2^{-3}$ through $2^{-7}$. Reference paths use the exact-OU
Wagner–Platen variant at $2^{-11}$ with exact coarsening. Regime A has
$\nu=0.05,\ \alpha=4$ and regime B has $\nu=2,\ \alpha=1.5$.

??? example "Fixed-grid convergence and RMS"

    | Regime, grid | Scheme | Order, paired 99% CI | Max RMS RSE | RMS at finest step | Verdict |
    | --- | --- | --- | ---: | ---: | --- |
    | A64 | ewp | 1.493 [1.471, 1.516] | 2.11% | 0.0001841 | PASS |
    | A64 | ewp_ou | 1.490 [1.467, 1.513] | 2.20% | 0.0001839 | PASS |
    | A64 | etdrk1 | 0.995 [0.978, 1.011] | 1.63% | 0.005985 | PASS |
    | A64 | etdrk2 | 0.994 [0.976, 1.010] | 1.66% | 0.005915 | DIAGNOSTIC |
    | A128 | ewp | 1.487 [1.463, 1.511] | 2.19% | 0.0001845 | PASS |
    | A128 | ewp_ou | 1.485 [1.460, 1.509] | 2.28% | 0.0001844 | PASS |
    | A128 | etdrk1 | 0.996 [0.980, 1.013] | 1.62% | 0.006069 | PASS |
    | A128 | etdrk2 | 0.995 [0.978, 1.012] | 1.64% | 0.005996 | DIAGNOSTIC |
    | B64 | ewp | 1.018 [1.014, 1.022] | 0.36% | 0.002635 | DIAGNOSTIC |
    | B64 | ewp_ou | 1.521 [1.509, 1.534] | 1.11% | 0.0001941 | PASS |
    | B64 | etdrk1 | 0.992 [0.983, 1.002] | 0.86% | 0.006219 | PASS |
    | B128 | ewp_ou | 1.510 [1.486, 1.533] | 1.93% | 0.0002014 | DIAGNOSTIC |

All eight gated slopes passed the independent-level 99% interval test.
The [frozen evidence](validation_evidence.csv) lists the
`test_independent_wagner_platen_order` node IDs for A64, A128 and B64.
The largest agreement z was 1.56 and the largest observed RMS RSE was 2.04%.
The diagnostic ETDRK2 slopes stayed near one.

In regime B the formal noise-regularity ceiling for EWP is
$\min(3/2,(2\cdot1.5-1)/4+1/2)=1.0$. The strict inequality would
require an exponent below 1, outside BJK's theorem range of $[1,3/2)$.
The measured slope of 1.018 [1.014, 1.022] is consistent with order one
at this grid. Regime B falls outside the
sufficient smoothness rule for order $3/2$. The EWP OU slope of 1.52 is a
fixed-grid result. Its finest-step errors at $N=64$ and $N=128$ differ by
less than 4%.

At the finest step, EWP OU has about 32 times lower RMS than ETDRK1 at
about 2.4 times the cost per step. Extrapolating the order-one ETDRK1
error and a constant per-step cost, ETDRK1 would cost about 13–14 times
as much at equal RMS. [Measured costs](performance.md#cpu-workprecision-for-additive-schemes).

## Stochastic Taylor correction to ETDRK

On the periodic grid, `scheme="etdrk_taylor"` adds a joint-Wiener
correction to the existing deterministic ETDRK step at orders 2–4.
It supports the nonlinear periodic steppers with unreflected additive
noise, including untamed Allen–Cahn and both Kuramoto–Sivashinsky forms.
Vector Burgers applies the spectral gradient to every leaf of the
joint increment. [Stepper support](capabilities.md)
At zero noise the update agrees bit for bit with ETDRK at the same order.

??? example "Update and trace contractions"

    For deterministic step $\Phi_p$ and projected nonlinear operator $F$,
    the corrected update is

    $$
    Y_+=\Phi_p(Y)+O+e^{hA/2}\left(DF(Y)[I_B]+\frac{h^2}{4}T(Y)\right).
    $$

    $O$ is the exact linear stochastic convolution. The amplitude-scaled
    $I_B=\int_0^h (h-s)B\,dW_s$ is its jointly sampled integrated Wiener term.
    Autodiff differentiates the stepper's masked nonlinear operator.
    In raw rFFT units, its point variance rate is the Hermitian-weighted
    sum of the squared projected amplitudes divided by $N^d$.
    The second derivative contracts against that projected covariance.
    The factor $h^2/4$ comes from integrating the second-order term
    $sT(Y)/2$ over the step.

    | Nonlinearity | Hessian trace for homogeneous noise |
    | --- | --- |
    | Pointwise reaction, Allen–Cahn, Swift–Hohenberg | $P[f''(P Y)C]$, with point variance rate $C$ |
    | Cahn–Hilliard | $6\nu c_3 C\,P\Delta(PY)$, including the mobility $\nu$ |
    | Scalar or potential vector Burgers, conservative Kuramoto–Sivashinsky | Zero by reflection symmetry of the covariance or differentiation of a constant |
    | Navier–Stokes and Kolmogorov vorticity | Zero by orthogonality of the velocity and gradient wavevectors |
    | Height-form Kuramoto–Sivashinsky | Spatially constant before the zero-mode fix, zero with the fix |

    The trace checks sum nested directional derivatives over the full real
    grid noise basis. The three leaves can be coarsened exactly with the
    same rules as EWP OU.

??? example "Strong order and the Galilean reference"

    In the [mean-only forcing examples](exact_results.md), ETDRK orders
    2–4 give finest-step RMS-to-prediction ratios of about 0.98–1.04.
    At order 1, the Burgers and conservative Kuramoto–Sivashinsky ratios are 1.26 and 1.12.
    The order-one deterministic error contributes at the same order as
    the missing within-step Brownian translation. The Taylor term
    recovers that translation to leading order. Its centred placement
    error is locally of RMS order $h^{5/2}$ and the next translation term
    has a conditional mean of order $h^3$. Both can contribute to
    order two globally on these mean-only forcing problems.

    | Noise and setting | Strong time order |
    | --- | --- |
    | Smooth additive, corrected ETDRK on a fixed grid | $3/2$ under the smooth additive SDE assumptions |
    | White additive in the 1-D OU-sample setting above | One is the information ceiling for schemes using only grid-time OU samples |
    | Smooth commutative pointwise multiplicative | One with Milstein. Wagner–Platen and ERKM1.5 gave $3/2$ on the [exact constant-factor reference](exact_results.md#multiplicative-heat-flow-with-a-spatially-constant-factor). |

??? example "Frozen Taylor order estimates"

    | Case | Scheme | Slope, paired 99% CI | Finest RMS |
    | --- | --- | --- | ---: |
    | A64 | Corrected ETDRK2 | 1.492 [1.473, 1.511] | 0.0001828 |
    | A64 | Corrected ETDRK4 | 1.493 [1.474, 1.512] | 0.0001828 |
    | A64 | ETDRK2 | 0.997 [0.982, 1.013] | 0.00596 |
    | B64 | Corrected ETDRK2 | 1.549 [1.528, 1.570] | 0.0002061 |
    | B64 | Corrected ETDRK4 | 1.537 [1.515, 1.560] | 0.0002008 |
    | B64 | ETDRK2 | 1.001 [0.983, 1.019] | 0.005894 |
    | burgers | Corrected ETDRK4 | 2.010 [2.000, 2.021] | 1.05e-05 |
    | ks-flux | Corrected ETDRK4 | 2.000 [1.987, 2.013] | 7.403e-06 |

    Independent levels passed the same order bands. The full estimates
    and bootstrap diagnostics are in the [evidence CSV](validation_evidence.csv).

[Measured CPU cost per step](performance.md#cpu-cost-of-the-additive-taylor-correction).


## Choosing a scheme

| Setting | Starting point |
| --- | --- |
| White or rough additive forcing | ETDRK1. In the white-noise example above, order one is optimal given only grid-time OU samples. |
| Smooth additive, stochastic error dominates | Corrected ETDRK2. EWP OU costs less for the tested reaction–diffusion problem. |
| Smooth additive, deterministic error dominates | Corrected ETDRK4. |
| Multiplicative forcing | Milstein (order one); [exact EWP](schemes.md#multiplicative-wagnerplaten) for small grids or sparse spectra; [increment EWP](schemes.md#increment-trace) (measured order 1.5, FFT cost); [ERKM1.5](schemes.md#multiplicative-erkm15) for pointwise reaction or mean-only noise. A non-identity mask with spatial noise can reduce ERKM to order one. |
| Long-run statistics, many forced modes and coarse steps | Start with plain ETDRK and check stationary observables at the chosen step. See the diagnostic below. |
| Expectations | Richardson extrapolation. [Multilevel Monte Carlo follow-up](https://github.com/GVourvachakis/exponax-spde/issues/137) |

??? example "Invariant-law bias at coarse steps · DIAGNOSTIC"

    With white noise on retained modes, plain ETDRK1 had smaller Gibbs-law
    bias at $h\geq 1/32$ in the stiff convex and double-well Allen–Cahn
    tests. In the 32-point double well, the fourth-moment bias at $h=1/8$
    was $-22.3\%$ for corrected ETDRK2 and $-21.1\%$ for corrected ETDRK4,
    against $+5.0\%$ for ETDRK1. All three were within about 1% at $h=1/64$.
    The corrected schemes' resolved weak fits were about 1.3–1.9, against
    about 1.0–1.15 for ETDRK1.

    With only four forced mode pairs in Burgers–Hopf, corrected ETDRK4
    had a fitted aggregate order of about 2 and a 36× smaller adjacent-level
    change than plain ETDRK4 from $h=1/64$ to $h=1/128$. Strong order
    does not rank stationary bias. Check long-run statistics at the step
    you intend to use. The Burgers numbers use aggregate stationary
    variance in the [frozen weak-bias rows](validation_evidence.csv)
    `test_burgers_coupled_bias_and_symmetry[etdrk-4]` and
    `test_burgers_coupled_bias_and_symmetry[etdrk_taylor-4]`.
    They are not pathwise strong-order results.
    [Evidence and scope](exact_results.md#invariant-law-time-step-bias)

??? example "Resolution, diagnostic slopes and equal-accuracy extrapolation"

    Finest-level RMS spread over $N=64,128,256,512$, as a percentage of the
    smallest error in each row.

    | Regime | EWP OU | Corrected ETDRK4 |
    | --- | ---: | ---: |
    | A | 3.21% | 3.26% |
    | B | 2.64% | 2.59% |

    The smooth-noise Allen–Cahn and Burgers fits were 1.57 and 1.67,
    respectively. Their adjacent-level slopes decreased to 1.52 and 1.56.
    Quadratic and cubic drifts lack global Lipschitz bounds, and explicit
    schemes can lose moment bounds. These finite-grid studies are
    diagnostic. Hutzenthaler, Jentzen and Kloeden establish a moment
    divergence result for Euler under superlinear growth.
    [Paper](https://doi.org/10.1098/rspa.2010.0348) · [Open text](https://arxiv.org/abs/0905.0273)

    **Extrapolation.** At the finest corrected ETDRK2 RMS, plain ETDRK2
    would cost 15.08× as much in A and 12.93× in B. This multiplies the
    interleaved per-step cost ratio by the finest-step RMS ratio, assuming
    first-order error decay and constant step cost for plain ETDRK2.
    Corrected ETDRK2 took 1.19–1.22× the per-step time of EWP OU.
    See the [interleaved timing measurements](performance.md#cpu-cost-of-the-additive-taylor-correction).

??? example "Extended periodic Taylor study · DIAGNOSTIC"

    The first six cases use $N=16$ per axis, noise intensity 0.35 and
    initial cosine amplitude 0.1. Scalar fields average the axis cosines,
    while vector Burgers uses one cosine per component. These small-grid,
    small-amplitude checks exercise each implementation. The Chen–StocBench
    case uses directional forcing of intensity 1 and starts at zero.

    | Case | Grid | Corrected ETDRK2 | Corrected ETDRK4 | ETDRK2 |
    | --- | --- | ---: | ---: | ---: |
    | Navier–Stokes | 2-D, $N=16$ | 1.501 [1.494, 1.507] | 1.501 [1.494, 1.508] | 0.991 [0.985, 0.996] |
    | Kolmogorov | 2-D, $N=16$ | 1.899 [1.889, 1.909] | 1.887 [1.877, 1.897] | 1.003 [0.990, 1.016] |
    | Cahn–Hilliard | 1-D, $N=16$ | 1.490 [1.467, 1.514] | 1.490 [1.467, 1.514] | 0.993 [0.973, 1.014] |
    | Swift–Hohenberg | 1-D, $N=16$ | 1.508 [1.485, 1.532] | 1.507 [1.485, 1.532] | 0.984 [0.964, 1.006] |
    | Vector Burgers | 2-D, $N=16$ | 1.584 [1.573, 1.594] | 1.565 [1.554, 1.575] | 0.996 [0.987, 1.003] |
    | Height Kuramoto–Sivashinsky | 1-D, $N=16$ | 1.520 [1.504, 1.538] | 1.517 [1.501, 1.535] | 0.999 [0.984, 1.014] |
    | Chen–StocBench | 2-D, $N=64$ | 1.511 [1.499, 1.522] | 1.515 [1.503, 1.527] | 0.987 [0.976, 0.999] |

    Entries are fitted RMS slopes and paired 99% intervals from 1,024 paths
    per case at $h=2^{-3}$ through $2^{-7}$. Corrected ETDRK4 at $2^{-11}$
    supplies the common-path reference. Corrected ETDRK2 local slopes fell
    from 1.96 to 1.81 for Kolmogorov and from 1.67 to 1.52 for vector Burgers.
    Second-order contributions are most visible at these coarser steps,
    and the finer slopes move toward 1.5. The Cahn–Hilliard and Swift–Hohenberg
    ETDRK2 controls exceeded 4% RMS RSE, reaching 4.39% and 4.07%.

    [Per-level estimates and seeds](../validation/periodic_taylor_study.csv) ·
    [Reproduction driver](../tests/test_stochastic/periodic_taylor_study.py)
