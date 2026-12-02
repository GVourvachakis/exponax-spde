# Time integration schemes

- [ETDRK drift orders](noise_model.md#drift-order) describe the deterministic
  integration used with the stochastic increment.
- [Multiplicative Euler–Maruyama and Milstein](noise_model.md#multiplicative-noise-and-milstein)
  are available for periodic Allen–Cahn. Milstein needs trace-class noise.
- [Taming](noise_model.md#drift-order) controls the Allen–Cahn cubic and caps
  deterministic accuracy at order one.
- [Lie and Strang splitting](noise_model.md#exact-flow-allencahn-splitting)
  for Allen–Cahn use an exact reaction flow with additive noise.

## Multiplicative Wagner–Platen

For smooth noise on periodic Allen–Cahn, set `scheme="ewp"` and
`noise_type="multiplicative"`. The experimental scheme uses fixed stages
(`order=1`). It does not combine with taming, reflection, Milstein or
bounded domains. With zero noise its linear heat update agrees with ETDRK,
but the nonlinear deterministic Taylor stages are different.

??? example "Reduction of Becker, Jentzen and Kloeden Eq. (3)"

    Write $S=\exp(hA/2)$, $A=\nu\Delta+\lambda$, $F(Y)=-\lambda P[(PY)^3]$,
    and $D=AY+F(Y)$. The mask $P$ acts on the drift. The noise vector
    fields $B_j(Y)=Yg_j$ are collocated and commute. For the rate
    $c(x)=\sum_jg_j(x)^2$, sample the joint pair
    $w=\Delta W$ and $I=\int_0^h(h-t)\,dW_t$, both including the noise amplitude.
    The update is $S^2Y$ plus $S$ applied to the sum below.

    | Term in Eq. (3) | Pointwise reduction or drift contribution |
    | --- | --- |
    | Drift and its derivative | $hF(Y)+(h^2/2)F'(Y)D$ |
    | Integrated Wiener correction to the drift | $F'(Y)[YI]$ |
    | Drift Hessian trace | $(h^2/4)\sum_j F''(Y)[Yg_j,Yg_j]$ |
    | First Wiener kick and semigroup correction | $Yw + A[Y(I-hw/2)]$ |
    | Drift correction to the diffusion | $D(hw-I)$ |
    | Iterated Itô integrals | $Y(w^2-hc)/2 + Y(w^3-3hcw)/6$ |
    | Diffusion Hessian | Zero for linear multiplicative diffusion |

    Stochastic Fubini gives the complementary integral $hw-I$.
    Itô's formula gives the quadratic and cubic polynomials because
    the pointwise fields commute. Automatic differentiation computes the
    drift derivatives. In the Hessian term the mask acts on each
    $Yg_j$ before summation. A direct sum over the filtered grid basis
    avoids materialising all directions but costs $O(N^{2d}\log N)$ per
    step, with $N^d$ directions. The masked contraction
    $W(p,p')=\sum_m a_m^2 P_{p+m}P_{p'+m}$ generally depends on more than
    $p-p'$, so there is no general shortcut as a single FFT convolution.
    If fewer than $N^d/4$ signed modes have nonzero amplitude, the code
    switches to the Fourier basis and uses one inverse FFT per active mode.
    This sums the same covariance, with no truncation of nonzero modes.

    Construction warns above 64 grid points: the dense replay median was
    0.289 ms on 8² points, 1.345 ms on 16² and 9.136 ms on 32² in the
    float64 CPU cost check. The exact order gates set the cubic drift
    coefficient to zero. Cubic terms are checked by the independent
    one-step oracle and the spatial-noise diagnostic.

    Replay takes a pair of raw Fourier arrays. Coarsening sums the kicks
    and adds the remaining time times each kick to the integrated leaf.
    [BJK Eq. (3)](https://arxiv.org/pdf/1309.4648) ·
    [Exact reference and measured order](exact_results.md#multiplicative-heat-flow-with-a-spatially-constant-factor) ·
    [Frozen EWP evidence](validation_evidence.csv)

::: exponax_spde.TamedPolynomialNonlinearFun
::: exponax_spde.TamingOrderWarning

::: exponax_spde.stepper.phi1
