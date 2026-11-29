"""
Stochastic Allen-Cahn SPDE stepper.

Equation (Itô):  ∂ₜu = νΔu + λ(u - u³) + σ(u) ξ(x, t)

Method: exponential drift with stochastic forcing
─────────────────────────────────────────
The PDE is split, following the built-in ``exponax.stepper.reaction.AllenCahn``
stepper convention, as

    L(u) = ν Δu + λu     ← handled analytically by ETD
    𝒩(u) = -λ u³         ← evaluated explicitly

so that L + 𝒩 = ν Δu + λu - λu³ = ν Δu + λ(u - u³).

At the default order 1, the drift and stochastic update are

    û_k(t+Δt) = E_k û_k(t)
                + φ₁(L_k Δt) Δt · 𝒩̂_k(u(t))   [ETD1 step]
                + stochastic_increment_k           [EEM noise]

where E_k = exp(L_k Δt) and φ₁(z) = (eᶻ - 1)/z. Orders 2–4 apply the
complete deterministic ETDRK step before the same stochastic update.

Additive stochastic convolution
────────────────────────────────
Let q_k = (1 + |k|²_phys)^(-α) and F_h(L_k) = h φ₁(2hL_k), for h = Δt.
For a real, independent unit Gaussian field ξ in physical space, draw

    Ô_k = σ sqrt(q_k F_h(L_k) / dx^d) · FFT(ξ)_k.

The unnormalised FFT has E|FFT(ξ)_k|² = N^d. The real draw supplies
the Hermitian symmetry on DC and Nyquist planes. F_h uses the stored
real symbol L_k, including when exp(hL_k) underflows. See
docs/noise_model.md for the variance units and migration.

Multiplicative noise
────────────────────
Draw a plain Wiener increment ΔŴ_k = sqrt(q_k Δt / dx^d) · FFT(ξ)_k.
Multiply by σu at the step-start grid points and propagate the FFT of
the kick by E_k. The optional Milstein kick is
½σ²u(ΔW² − v_W), with scalar v_W = Δt mean_full(q) / dx^d, and uses the
same propagator. The stochastic product uses collocation. The propagation
follows the stochastic exponential Euler approach of Lord & Tambue (2013),
https://doi.org/10.1093/imanum/drr059. For the commutative SPDE Milstein
correction, see Jentzen & Röckner (2015),
https://doi.org/10.1007/s10208-015-9247-y.
"""

from __future__ import annotations

from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from exponax import fft, ifft, spectral
from exponax.nonlin_fun import ZeroNonlinearFun
from jaxtyping import Array, Complex

from ..noise import _resolve_spectrum, _Spectrum
from ..nonlin_fun import TamedPolynomialNonlinearFun
from ..symmetry import _Parity
from ._base import (
    _BaseStochasticStepper,
    _validate_noise_parameters,
    _warn_for_rough_noise,
    _warn_for_taming,
)


def _reaction_flow(u: Array, scaled_time: float) -> Array:
    def forward():
        decay = jnp.exp(-scaled_time)
        weight = jnp.sqrt(-jnp.expm1(-2 * scaled_time))
        denominator = jnp.hypot(decay, weight * u)
        return u / jnp.where(denominator == 0, 1, denominator)

    def backward():
        magnitude = jnp.abs(u)
        numerator = u * jnp.exp(scaled_time)
        inside = jnp.hypot(
            jnp.sqrt(jnp.maximum(0, (1 - magnitude) * (1 + magnitude))), numerator
        )
        # Backward trajectories outside [-1, 1] have a finite-time pole.
        scaled = jnp.sqrt(-jnp.expm1(2 * scaled_time)) * magnitude
        outside = jnp.sqrt((1 - scaled) * (1 + scaled))
        denominator = jnp.where(magnitude <= 1, inside, outside)
        equilibrium = (magnitude == 1) & (denominator == 0)
        return jnp.where(
            equilibrium, u, numerator / jnp.where(equilibrium, 1, denominator)
        )

    return jax.lax.cond(
        scaled_time == 0,
        lambda: u,
        lambda: jax.lax.cond(scaled_time > 0, forward, backward),
    )


class StochasticAllenCahn(_BaseStochasticStepper):
    """
    Timestepper for the d-dimensional (``d ∈ {1, 2, 3}``) stochastic
    Allen-Cahn SPDE on periodic boundary conditions, with an exponential
    drift integrator and additive or multiplicative stochastic forcing.

    In Itô form the equation reads

    ```
        ∂ₜu = ν Δu + λ(u - u³) + σ(u) ξ(x, t)
    ```

    with ``ν > 0`` the interface width, ``λ ≥ 0`` the reaction rate,
    ``σ(u)`` the noise coefficient (see ``noise_type``), and ``ξ(x, t)``
    a Q-Wiener process with spectral covariance

    ```
        Q_k ∝ (1 + |k|²_phys)^{-α}
    ```

    The deterministic limit (``sigma=0``) recovers the classical Allen-Cahn
    reaction-diffusion equation, producing sharp diffuse interfaces whose
    width scales as ``√ν``.  The expected long-time behaviour is the
    formation and coarsening of phase domains separated by smooth interfaces
    of thickness ``O(ν)``.

    Note that the Allen-Cahn equation is often solved with Dirichlet boundary
    conditions; here we use periodic boundary conditions throughout.

    **Arguments:**

    - `num_spatial_dims`: The number of spatial dimensions ``d``.
    - `domain_extent`: The size of the domain ``L``; the domain is assumed
        to be a scaled hypercube ``Ω = (0, L)ᵈ`` with periodic boundaries.
    - `num_points`: The number of points ``N`` used to discretize the
        domain. This **includes** the left boundary point and **excludes**
        the right boundary point. In higher dimensions the number of points
        in each dimension is the same. Hence, the total number of degrees of
        freedom is ``Nᵈ``.
    - `dt`: The timestep size ``Δt`` between two consecutive states.
    - `diffusivity`: The diffusion coefficient ``ν ≥ 0``. Smaller positive values
        produce thinner interfaces. With ``ν = 0`` the model is a grid-level
        SDE system with no continuum claim. Defaults to ``0.01``.
    - `lambda_`: Any real reaction rate. The Allen–Cahn regime has ``λ ≥ 0``.
        With splitting and ``λ < 0``, states with ``|u| > 1`` may reach a
        finite-time reaction pole within a step and return non-finite values.
        Setting ``lambda_=0``
        reduces the equation to the stochastic heat equation, whose
        nonzero modes have Gaussian invariant covariance ``C_k = Q_k/(2ν|k|²)``
        and can be validated analytically.  Defaults to ``1.0``.
    - `noise_type`: Either ``"additive"`` (``σ(u) = σ``) or
        ``"multiplicative"`` (``σ(u) = σu``, linear / gradient-type).
        Defaults to ``"additive"``.
    - `sigma`: The physical Q-Wiener amplitude ``σ ≥ 0``.
        Setting ``sigma=0`` recovers the deterministic Allen-Cahn solver; the output is
        then identical regardless of the PRNG key. Defaults to ``0.1``.
        Negative values of ``sigma``, ``diffusivity`` or ``noise_alpha`` raise
        ``ValueError``.
    - `noise_spectrum`: Optional Matérn or band spectrum. With a spectrum,
        leave `noise_alpha` at its default.
    - `noise_alpha`: Spectral colour index ``α ≥ 0`` for the Q-Wiener
        covariance ``Q_k ∝ (1 + |k|²_phys)^{-α}``.  ``α = 0`` gives
        space-time white noise; ``α > d/2`` gives a trace-class
        noise. With ``σ > 0``, ``ν > 0`` and ``d ≥ 2``, construction warns
        with ``exponax_spde.NoiseRegularityWarning`` for additive and
        multiplicative Euler–Maruyama noise when ``α ≤ d/2 - 1``.
        See ``docs/noise_model.md`` for the continuum assumptions and how to
        silence the warning for intentional finite-grid use. Each sign
        check requires a concrete argument. A tracer in any of the three
        noise parameters suppresses the constructor's regularity warning.
        Validate those inputs before tracing. Defaults to ``1.0``.
    - `use_taming`: Whether to apply Hutzenthaler-Jentzen taming to the
        cubic nonlinear term

        ```
            𝒩_tamed(u) = 𝒩(u) / (1 + Δt |𝒩(u)|)
        ```

        Recommended for large ``lambda_`` or large ``sigma``.  Set to
        ``False`` only when comparing against an untamed deterministic
        reference (``exponax.stepper.reaction.AllenCahn``). The default
        ``None`` resolves to ``True`` for ETDRK and ``False`` for splitting.
    - `use_milstein`: Whether to add the first-order Milstein correction
        for multiplicative noise. Enabling it requires trace-class noise
        (``noise_alpha > num_spatial_dims / 2``); the term is applied only
        to multiplicative updates. Defaults to ``False``.
    - `order`: Order of the exponential integrator for the drift. Supported
        values are 1, 2, 3 and 4, with default 1 (exponential Euler).
        Other values raise ``ValueError``. The noise treatment sets the overall
        stochastic order. With taming enabled, higher drift orders warn
        because taming changes the drift by O(h), limiting accuracy to
        first order relative to the untamed model. A traced noise
        parameter suppresses this construction-time warning.
    - `scheme`: ``"etdrk"`` (default), ``"lie"`` or ``"strang"``. The split
        schemes use exact pointwise reaction and a heat-convolution step.
        They require additive noise, ``order=1``, and no taming or Milstein.
        The nonlinear reaction is collocated without dealiasing. The
        convolution and coarsening use only the diffusion symbol.
        The ``strang_split_step`` utility is a separate SSA–SPDE scaffold.
    - `mean_noise`: Include DC in the forcing (default ``True``).
        Setting it to ``False`` also removes DC from the Milstein centring
        variance. Reaction can still change the spatial mean.
    - `dealiasing_fraction`: For ETDRK, the fraction of the highest wavenumbers to
        dealias in the nonlinear evaluation.  Default ``2/3`` (Orszag's
        rule); ``1/2`` is tighter for the cubic nonlinearity.

    **Notes on calling convention:**

    ```python
    u_next = stepper(u, key=jax.random.PRNGKey(0))
    ```

    The ``BaseStepper.step()`` interface (no key) is deliberately
    disabled and raises ``NotImplementedError``.  Use the ``__call__``
    interface or ``step_fourier(u_hat, key=key)`` directly.

    For batched operation use ``jax.vmap``::

    ```python
    keys = jax.random.split(jax.random.PRNGKey(0), M)
    u_batch = jax.vmap(lambda k: stepper(u0, key=k))(keys)
    ```

    **Increments (experimental)**

    ``sample_increment(key)`` gives an additive stochastic convolution or
    a σ-free multiplicative Wiener increment in raw rFFT units. Replay it
    with ``step_with_increment(u_hat, increment)``. On the fine stepper,
    ``coarsen_increments(increments)`` combines consecutive draws along the
    leading axis for one longer step.

    Compile methods with ``equinox.filter_jit`` or JIT a closure over the
    stepper. Physverify runs only in tests, after the JAX solve.

    **References:**

    - Allen, S. M., & Cahn, J. W. (1979). A microscopic theory for
        antiphase boundary motion and its application to antiphase domain
        coarsening. *Acta Metallurgica*, 27(6), 1085-1095.
        https://doi.org/10.1016/0001-6160(79)90196-2

    - Lord, G. J., Powell, C. E., & Shardlow, T. (2014).
        *An Introduction to Computational Stochastic PDEs*.
        Cambridge University Press.
        https://doi.org/10.1017/CBO9781139017329
        (EEM method, exact variance formula, and Q-Wiener
        discretisation: Chapters 7-10.)

    - Jentzen, A., & Kloeden, P. E. (2009a). Overcoming the order
        barrier in the numerical approximation of stochastic partial
        differential equations with additive space-time noise.
        *Proceedings of the Royal Society A*, 465(2102), 649-667.
        https://doi.org/10.1098/rspa.2008.0325
        (Exponential integration with additive SPDE noise.)

    - Jentzen, A., & Kloeden, P. E. (2009b). The numerical approximation
        of stochastic partial differential equations.
        *Milan Journal of Mathematics*, 77(1), 205-244.
        https://doi.org/10.1007/s00032-009-0100-0
        (Review of convergence theory for numerical SPDEs.)

    - Hutzenthaler, M., Jentzen, A., & Kloeden, P. E. (2011). Strong and
        weak divergence in finite time of Euler's method for stochastic
        differential equations with non-globally Lipschitz continuous
        coefficients. *Proceedings of the Royal Society A*, 467(2130),
        1563-1576. https://doi.org/10.1098/rspa.2010.0348
        (Divergence of untamed Euler for super-linearly growing
        coefficients; motivation for taming.)

    - Hutzenthaler, M., & Jentzen, A. (2015). Numerical approximations
        of stochastic differential equations with non-globally Lipschitz
        continuous coefficients. *Memoirs of the American Mathematical
        Society*, 236(1112). https://doi.org/10.1090/memo/1112
        (Convergence theory for tamed SDE methods with non-globally
        Lipschitz continuous coefficients, which motivates the taming here.)

    - Cox, S. M., & Matthews, P. C. (2002). Exponential time differencing
        for stiff systems. *Journal of Computational Physics*, 176(2),
        430-455. https://doi.org/10.1006/jcph.2002.6995
        (ETD1 and ETDRK4 methods.)

    - Kassam, A.-K., & Trefethen, L. N. (2005). Fourth-order time-stepping
        for stiff PDEs. *SIAM Journal on Scientific Computing*, 26(4),
        1214-1233. https://doi.org/10.1137/S1064827502410633
        (Contour-integral method for stable ETD coefficient evaluation.)

    - Funaki, T. (1995). The scaling limit for a stochastic PDE and the
        separation of phases. *Probability Theory and Related Fields*,
        102(2), 221-288. https://doi.org/10.1007/BF01213390
        (Nonlinear phase separation and the sharp-interface limit of
        stochastic Allen–Cahn. In the λ=0 tests, the reference follows from
        the linear Ornstein–Uhlenbeck covariance in docs/noise_model.md.)
    """

    # ── Scalar hyperparameters ─────────────────────────────────────────
    diffusivity: float
    lambda_: float
    use_taming: bool
    scheme: str = eqx.field(static=True)
    _dealiasing_fraction_stoch: float

    _noise_parities = ("even", "odd")

    def __init__(
        self,
        num_spatial_dims: int,
        domain_extent: float,
        num_points: int,
        dt: float,
        *,
        diffusivity: float = 0.01,
        lambda_: float = 1.0,
        noise_type: Literal["additive", "multiplicative"] = "additive",
        sigma: float = 0.1,
        noise_alpha: float = 1.0,
        noise_spectrum: _Spectrum | None = None,
        noise_symmetry: _Parity | None = None,
        use_taming: bool | None = None,
        use_milstein: bool = False,
        order: int = 1,
        dealiasing_fraction: float = 2.0 / 3.0,
        scheme: Literal["etdrk", "lie", "strang"] = "etdrk",
        mean_noise: bool = True,
    ) -> None:
        if scheme not in ("etdrk", "lie", "strang"):
            raise ValueError("scheme must be 'etdrk', 'lie' or 'strang'.")
        if use_taming is None:
            use_taming = scheme == "etdrk"
        if scheme != "etdrk":
            if noise_type != "additive" or use_milstein:
                raise ValueError("Splitting requires additive noise without Milstein.")
            if order != 1:
                raise ValueError("Splitting requires order=1.")
            if use_taming:
                raise ValueError("Splitting requires use_taming=False or None.")
        if order not in (1, 2, 3, 4):
            raise ValueError("order must be one of 1, 2, 3 or 4.")

        parameters = (
            ("noise_alpha", noise_alpha),
            ("sigma", sigma),
            ("diffusivity", diffusivity),
        )
        concrete_noise_parameters = _validate_noise_parameters(parameters)
        spectrum = _resolve_spectrum(noise_alpha, noise_spectrum)
        decay = spectrum.decay_exponent
        if use_milstein and isinstance(decay, jax.core.Tracer):
            raise ValueError("Milstein requires a concrete spectral decay exponent.")
        if use_milstein and decay <= num_spatial_dims:
            raise ValueError(
                "Milstein requires trace-class noise (decay exponent > "
                "num_spatial_dims). "
                "See #8 for other noise regularity conditions."
            )

        if concrete_noise_parameters:
            if noise_type == "additive":
                message = (
                    "Additive noise with noise_alpha <= d/2 - 1 in d >= 2 has "
                    "divergent continuum point variance. The finite-grid model "
                    "is available. Continuum Allen–Cahn in this regime requires "
                    "a separate renormalisation treatment (#8)."
                )
            else:
                message = (
                    "Multiplicative noise with noise_alpha <= d/2 - 1 in d >= 2 "
                    "is too rough for the classical continuum pointwise product. "
                    "This stepper simulates the finite-grid collocation model (#8)."
                )
            _warn_for_rough_noise(num_spatial_dims, sigma, diffusivity, decay, message)
            _warn_for_taming(order, use_taming)

        # BaseStepper.__init__ immediately calls _build_linear_operator
        # and _build_nonlinear_fun, so every attribute must exist first.
        self.diffusivity = diffusivity
        self.lambda_ = lambda_
        self.noise_type = noise_type
        self.sigma = sigma
        self._set_noise_spectrum(spectrum)
        self.use_taming = use_taming
        self.scheme = scheme
        self.use_milstein = use_milstein
        self._dealiasing_fraction_stoch = dealiasing_fraction

        # ── Precompute noise spectral arrays ───────────────────────────
        # BaseStepper builds and discards derivative_operator locally;
        # we recompute it here via the same pure function.
        deriv_op = spectral.build_derivative_operator(
            num_spatial_dims, domain_extent, num_points
        )
        linear = self._build_linear_operator(deriv_op)
        linear_symbol = eqx.error_if(
            linear.real,
            jnp.any(linear.imag != 0),
            "The Allen–Cahn linear symbol must be real.",
        )
        self._prepare_noise(
            linear_symbol,
            deriv_op,
            num_spatial_dims,
            domain_extent,
            num_points,
            dt,
            mean_noise=mean_noise,
            noise_symmetry=noise_symmetry,
        )

        # ── BaseStepper.__init__ (confirmed signature) ─────────────────
        # Signature: (num_spatial_dims, domain_extent, num_points, dt,
        #             *, num_channels, order)
        # No dealiasing_fraction argument at the BaseStepper level.
        super().__init__(
            num_spatial_dims=num_spatial_dims,
            domain_extent=domain_extent,
            num_points=num_points,
            dt=dt,
            num_channels=1,
            order=order if scheme == "etdrk" else 0,
        )

    # ── Abstract methods required by BaseStepper ──────────────────────

    def _build_linear_operator(
        self,
        derivative_operator: Complex[Array, "D ... (N//2)+1"],
    ) -> Complex[Array, "1 ... (N//2)+1"]:
        """Linear operator L_k = ν Δ_k + λ.

        Matches ``exponax.stepper.reaction.AllenCahn`` exactly:

        - ``first_order_coefficient = λ``  → ETD (analytic)
        - ``third_order_coefficient = -λ`` → 𝒩(u) = -λu³ (explicit)

        Their sum recovers ``ν Δu + λu - λu³ = ν Δu + λ(u - u³)``. ✓
        """
        laplacian = jnp.sum(derivative_operator**2, axis=0, keepdims=True)
        if self.scheme != "etdrk":
            return self.diffusivity * laplacian
        return self.diffusivity * laplacian + self.lambda_

    def _build_nonlinear_fun(
        self,
        derivative_operator: Complex[Array, "D ... (N//2)+1"],
    ) -> TamedPolynomialNonlinearFun | ZeroNonlinearFun:
        """Nonlinear function 𝒩(u) = -λu³  (cubic part only).

        The complementary linear part ``+λu`` is handled by the ETD operator.
        We construct the cubic polynomial coefficients `[0, 0, 0, -λ]` and
        forward them to the tamed polynomial helper which handles dealiasing
        and optional Hutzenthaler-Jentzen taming.
        """
        if self.scheme != "etdrk":
            return ZeroNonlinearFun(self.num_spatial_dims, self.num_points)
        # Polynomial coefficients for -λ u³
        coeffs = [0.0, 0.0, 0.0, -float(self.lambda_)]
        return TamedPolynomialNonlinearFun(
            self.num_spatial_dims,
            self.num_points,
            dt=self.dt,
            coefficients=coeffs,
            dealiasing_fraction=self._dealiasing_fraction_stoch,
            use_taming=self.use_taming,
        )

    def step_with_increment(
        self,
        u_hat: Complex[Array, "1 ... (N//2)+1"],
        increment: Complex[Array, "1 ... (N//2)+1"],
    ) -> Complex[Array, "1 ... (N//2)+1"]:
        """Apply the ETDRK or exact-reaction split step with a supplied increment."""
        if self.scheme == "etdrk":
            return super().step_with_increment(u_hat, increment)

        d, n = self.num_spatial_dims, self.num_points
        t = self.lambda_ * self.dt
        if self.scheme == "strang":
            t = t / 2
        u = ifft(u_hat, num_spatial_dims=d, num_points=n)
        pre = fft(_reaction_flow(u, t), num_spatial_dims=d)
        advanced = super().step_with_increment(pre, increment)
        if self.scheme == "lie":
            return advanced
        u = ifft(advanced, num_spatial_dims=d, num_points=n)
        return fft(_reaction_flow(u, t), num_spatial_dims=d)
