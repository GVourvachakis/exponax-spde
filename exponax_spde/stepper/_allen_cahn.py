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

from .._increments import _validate_increment
from .._warnings import SchemeScopeWarning, _warn_at_caller
from ..noise import Spectrum, _resolve_spectrum
from ..nonlin_fun import TamedPolynomialNonlinearFun
from ..nonlin_fun._tamed_polynomial import _NormTamedPolynomialNonlinearFun
from ..symmetry import Parity
from ._base import (
    _validate_noise_parameters,
    _warn_for_rough_noise,
    _warn_for_taming,
)
from ._joint_noise import (
    _coarsen_wiener,
    _sample_wiener,
    _wiener_amplitude,
    _WienerPair,
)
from ._multiplicative_erkm import _erkm15_step
from ._multiplicative_ewp import _MultiplicativeEWP, _sparse_modes
from ._taylor import _TaylorStepper, _validate_taylor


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


class StochasticAllenCahn(_TaylorStepper):
    r"""Advance the Itô Allen–Cahn equation with a keyed stochastic increment.

    The model is $du=[\nu\Delta u+\lambda(u-u^3)]\,dt+\sigma G(u)\,dW_Q$.
    Additive noise uses $G(u)=1$ and multiplicative noise uses $G(u)=u$.
    For $\lambda>0$, the deterministic model coarsens phase domains with
    interfaces on the scale $\sqrt{\nu/\lambda}$. Use periodic states directly,
    or match the initial parity to additive reflected forcing. For native
    cell-centred grids, use
    [bounded Allen–Cahn][exponax_spde.bounded.StochasticAllenCahn].

    Args:
        num_spatial_dims: Number of spatial dimensions.
        domain_extent: Side length of the periodic domain on each axis.
        num_points: Points per axis, including the left boundary and excluding the
            right.
        dt: Time between consecutive states.
        diffusivity: Diffusion coefficient $\nu\geq 0$. At zero, this is a grid-level
            SDE.
        lambda_: Any real reaction rate. The Allen–Cahn regime has $\lambda\geq0$.
            In a split step with $\lambda<0$, states with $|u|>1$ can reach a
            finite-time
            reaction pole and return non-finite values.
        noise_type: Additive or pointwise multiplicative noise.
        sigma: Physical non-negative noise intensity. Zero recovers deterministic drift.
        noise_alpha: Non-negative Matérn exponent $\alpha$ when no spectrum is supplied.
        noise_spectrum: Explicit spectrum. Leave the Matérn exponent at its default
            when supplying one.
        noise_symmetry: Even or odd reflection for additive noise, or None.
        use_taming: Apply $\mathcal N(u)/(1+h|\mathcal N(u)|)$ to the cubic drift.
            None enables taming for ETDRK and disables it for the split schemes.
        taming: ``"pointwise"`` preserves the default. ``"norm"`` divides the
            projected cubic by one plus the time step times its physical grid
            L² norm. Available only for unreflected additive ETDRK1 with
            taming enabled.
        use_milstein: Add the multiplicative Milstein term. This needs trace-class
            noise. For a Matérn spectrum the threshold is $\alpha>d/2$.
        order: Order 1–4 of the exponential drift integrator. The noise treatment
            sets the stochastic order. Taming caps the drift accuracy at first order
            relative to the untamed model.
        scheme: ETDRK, Lie, Strang or corrected ETDRK. The correction
            requires order 2–4 and untamed, unreflected additive noise.
            Splitting requires order 1, additive noise and
            taming off. The reaction flow is pointwise and has no dealiasing.
            ``"ewp"`` selects the fixed Wagner–Platen stages with ``order=1``
            and requires untamed, unreflected multiplicative noise. Its replay
            takes intensity-scaled Wiener and integrated Wiener Fourier arrays.
            ERKM1.5 accepts the same options and increments and instead uses
            fixed derivative-free stages. Order 1.5 requires a pointwise
            reaction or mean-only noise, subject to regularity. A mask
            changes the mixed drift derivative and the projected trace.
            Use ``dealiasing_fraction=None`` or ``scheme="ewp"`` for
            spatially varying noise when higher order is needed.
        ewp_trace: EWP-only trace setting. None defaults to "exact".
            "increment" reuses the Wiener kick for an unbiased contraction.
        mean_noise: Include the constant mode in the forcing and Milstein centring.
            Reaction can change the spatial mean even when the noise does not force it.
        dealiasing_fraction: Fraction of modes retained by the ETDRK nonlinear
            evaluation. The periodic default is two thirds.

    Raises:
        ValueError: For unsupported schemes, orders or noise combinations, and for
            concrete negative diffusivity, intensity or Matérn exponent.

    ### Construction warnings

    For concrete positive intensity and diffusivity, in two or more dimensions,
    the additive and multiplicative Euler–Maruyama paths warn when the spectrum
    decay exponent is at most $d-2$. A traced noise parameter suppresses these
    checks. Higher-order tamed drift warns when the parameters are concrete.

    ### Keyed stepping

    Call the stepper with a field and keyword-only key. Use the Fourier stepping
    method for raw rFFT state. The experimental increment API supports replay and
    coupled coarsening. Multiplicative replay takes a $\sigma$-free Wiener increment.

    ### References

    [Allen & Cahn (1979)](https://doi.org/10.1016/0001-6160(79)90196-2) describe
    deterministic coarsening.
    [Jentzen & Kloeden (2009)](https://doi.org/10.1098/rspa.2008.0325) give exact
    treatment of additive convolution and
    [review the convergence theory](https://doi.org/10.1007/s00032-009-0100-0).
    Superlinear Euler divergence motivates taming
    ([Hutzenthaler, Jentzen & Kloeden](https://doi.org/10.1098/rspa.2010.0348)).
    [Funaki (1995)](https://doi.org/10.1007/BF01213390) studies stochastic
    phase separation.

    Restrictions
    Structural: Lie/Strang use an exact additive convolution and fixed substeps.
    Taylor corrections use the untamed additive drift. The trace option is
    specific to Wagner–Platen. Reaction-specific: the exact split flow and
    multiplicative higher stages use the untamed cubic. Wagner–Platen uses
    cubic derivatives, while ERKM 1.5 is derivative-free. Mathematical: Milstein
    needs a finite covariance trace. Not yet validated: reflection for higher
    multiplicative stages, or norm taming outside unreflected additive ETDRK1.
    """

    # ── Scalar hyperparameters ─────────────────────────────────────────
    diffusivity: float
    lambda_: float
    use_taming: bool
    _adaptive_order: int = eqx.field(static=True)
    taming: Literal["pointwise", "norm"] = eqx.field(static=True)
    _dealiasing_fraction_stoch: float
    _ewp: _MultiplicativeEWP | None
    _increment_trace: bool = eqx.field(static=True)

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
        noise_spectrum: Spectrum | None = None,
        noise_symmetry: Parity | None = None,
        use_taming: bool | None = None,
        use_milstein: bool = False,
        order: int = 1,
        dealiasing_fraction: float | None = 2.0 / 3.0,
        scheme: Literal[
            "etdrk", "lie", "strang", "etdrk_taylor", "ewp", "erkm15"
        ] = "etdrk",
        mean_noise: bool = True,
        ewp_trace: Literal["exact", "increment"] | None = None,
        taming: Literal["pointwise", "norm"] = "pointwise",
    ) -> None:
        if ewp_trace is not None and scheme != "ewp":
            raise ValueError(
                "ewp_trace is available only with scheme='ewp'. [structural] Only "
                "Wagner–Platen uses this trace stage. See "
                "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
            )
        if ewp_trace not in (None, "exact", "increment"):
            raise ValueError("ewp_trace must be 'exact' or 'increment'.")
        self._increment_trace = ewp_trace == "increment"
        if scheme not in ("etdrk", "lie", "strang", "etdrk_taylor", "ewp", "erkm15"):
            raise ValueError(
                "scheme must be 'etdrk', 'lie', 'strang', 'etdrk_taylor', "
                "'ewp' or 'erkm15'."
            )
        if use_taming is None:
            use_taming = scheme == "etdrk"
        if taming not in ("pointwise", "norm"):
            raise ValueError("taming must be 'pointwise' or 'norm'.")
        if taming == "norm" and (
            not use_taming
            or scheme != "etdrk"
            or order != 1
            or noise_type != "additive"
            or noise_symmetry is not None
            or use_milstein
        ):
            raise ValueError(
                "taming='norm' requires taming enabled and unreflected additive "
                "ETDRK1. [not yet validated] The norm-tamed cubic was validated only "
                "for unreflected additive ETDRK1 with taming enabled. See "
                "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
            )
        if scheme == "etdrk_taylor":
            _validate_taylor(order, noise_symmetry)
            if noise_type != "additive" or use_milstein or use_taming:
                raise ValueError(
                    "etdrk_taylor requires additive noise and no taming. [structural] "
                    "The Taylor corrections use the additive convolution and "
                    "derivatives of the untamed drift. See "
                    "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
                )
        if scheme in ("ewp", "erkm15"):
            if noise_type != "multiplicative" or use_taming or use_milstein:
                raise ValueError(
                    f"{scheme} requires multiplicative noise"
                    " without taming or Milstein."
                    " [reaction-specific] These stages use the untamed Allen–Cahn "
                    "cubic and their own multiplicative noise terms. See "
                    "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
                )
            if noise_symmetry is not None:
                raise ValueError(
                    f"{scheme} requires noise_symmetry=None."
                    " [not yet validated] The multiplicative higher-stage noise has "
                    "only been validated without reflection. See "
                    "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
                )
            if order != 1:
                raise ValueError(
                    (
                        f"{scheme} has fixed stages and requires order=1."
                        " [structural] The number and form of the stages are part of "
                        "the scheme. See "
                        "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
                    )
                    if scheme == "erkm15"
                    else (
                        "ewp has fixed Wagner–Platen stages and requires order=1. "
                        "[structural] The number and form of the stages are part of "
                        "the scheme. See "
                        "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
                    )
                )
        if scheme in ("lie", "strang"):
            if noise_type != "additive" or use_milstein:
                raise ValueError(
                    "Splitting requires additive noise without Milstein. [structural] "
                    "The split uses an exact additive convolution and has no exact "
                    "multiplicative linear substep. See "
                    "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
                )
            if order != 1:
                raise ValueError(
                    "Splitting requires order=1. [structural] These compositions have "
                    "fixed substeps and no ETDRK stage order to select. See "
                    "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
                )
            if use_taming:
                raise ValueError(
                    "Splitting requires use_taming=False or None. [reaction-specific] "
                    "The exact reaction flow is for the untamed Allen–Cahn cubic. See "
                    "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
                )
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
            raise ValueError(
                "Milstein requires a concrete spectral decay exponent. [structural] "
                "The trace-class spectral condition must be checked at construction. "
                "See "
                "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
            )
        if use_milstein and decay <= num_spatial_dims:
            raise ValueError(
                "Milstein requires trace-class noise (decay exponent > "
                "num_spatial_dims). See #8 for other noise regularity conditions. "
                "[mathematical] The pointwise Milstein correction needs a finite "
                "continuum covariance trace. See "
                "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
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
        self._adaptive_order = order
        self.taming = taming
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
            order=0 if scheme in ("lie", "strang", "ewp", "erkm15") else order,
        )

        self._prepare_taylor()
        self._ewp = None
        if scheme in ("ewp", "erkm15"):
            amplitude = _wiener_amplitude(self, deriv_op)
            nonlinear = self._build_nonlinear_fun(deriv_op)
            mask = nonlinear.dealiasing_mask
            if (
                scheme == "erkm15"
                and lambda_ != 0
                and mask is not None
                and not isinstance(mask, jax.core.Tracer)
                and not isinstance(amplitude, jax.core.Tracer)
                and not bool(jnp.all(mask))
                and bool(jnp.any(amplitude.at[(0,) * amplitude.ndim].set(0) != 0))
            ):
                _warn_at_caller(
                    "erkm15 with spatial noise and a non-identity drift mask may "
                    "lose order 1.5. Use dealiasing_fraction=None or scheme='ewp'.",
                    SchemeScopeWarning,
                )
            exact = scheme == "ewp" and not self._increment_trace
            modes = _sparse_modes(amplitude, num_points) if exact else None
            if exact and num_points**num_spatial_dims > 64:
                detail = (
                    "the dense cubic trace loops over every white-noise direction"
                    if modes is None
                    else f"the sparse Fourier trace uses {len(modes)} active directions"
                )
                _warn_at_caller(
                    f"ewp on more than 64 grid points has a grid-dependent cost: "
                    f"{detail}. Set ewp_trace='increment' to skip the basis sum.",
                    RuntimeWarning,
                )
            self._ewp = _MultiplicativeEWP(
                nonlinear,
                amplitude,
                ifft(
                    amplitude, num_spatial_dims=num_spatial_dims, num_points=num_points
                ),
                jnp.exp((dt / 2) * self._linear_symbol),
                modes,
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
        if self.scheme in ("lie", "strang"):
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
        if self.scheme in ("lie", "strang"):
            return ZeroNonlinearFun(self.num_spatial_dims, self.num_points)
        # Polynomial coefficients for -λ u³
        coeffs = [0.0, 0.0, 0.0, -float(self.lambda_)]
        if self.taming == "norm":
            return _NormTamedPolynomialNonlinearFun(
                self.num_spatial_dims,
                self.num_points,
                dt=self.dt,
                coefficients=coeffs,
                dealiasing_fraction=self._dealiasing_fraction_stoch,
                cell_volume=(self.domain_extent / self.num_points)
                ** self.num_spatial_dims,
            )
        return TamedPolynomialNonlinearFun(
            self.num_spatial_dims,
            self.num_points,
            dt=self.dt,
            coefficients=coeffs,
            dealiasing_fraction=self._dealiasing_fraction_stoch,
            use_taming=self.use_taming,
        )

    def _taylor_trace(self, nonlinear, u_hat, point_rate):
        state = u_hat if nonlinear.dealiasing_mask is None else nonlinear.dealias(u_hat)
        return (-6 * self.lambda_ * point_rate) * state

    def _increment_signature(self):
        leaf = super()._increment_signature()
        return _WienerPair(leaf, leaf) if self._ewp is not None else leaf

    def sample_increment(self, key):
        """Draw a Fourier kick or the selected scheme's joint increment."""
        if self._ewp is None:
            return super().sample_increment(key)
        pair_key = jax.random.split(key, 4 if self.scheme == "erkm15" else 3)[-1]
        return _sample_wiener(
            pair_key,
            self.num_spatial_dims,
            self.num_points,
            self.dt,
            self._ewp.amplitude,
        )

    def coarsen_increments(self, increments):
        """Coarsen the selected scheme's increments along the leading axis."""
        if self._ewp is None:
            return super().coarsen_increments(increments)
        _validate_increment(increments, self._increment_signature(), stacked=True)
        return _coarsen_wiener(increments, self.dt, self._propagator)

    def step_with_increment(
        self,
        u_hat: Complex[Array, "1 ... (N//2)+1"],
        increment: Complex[Array, "1 ... (N//2)+1"]
        | tuple[Array, Array, Array]
        | _WienerPair,
    ) -> Complex[Array, "1 ... (N//2)+1"]:
        """Apply the drift and a supplied increment.

        The corrected scheme takes a joint triple of Fourier arrays.
        EWP and ERKM1.5 take a Wiener pair. The other schemes take one Fourier array.
        """
        if self._ewp is not None:
            _validate_increment(increment, self._increment_signature())
            if self.scheme == "erkm15":
                return _erkm15_step(
                    u_hat,
                    increment,
                    self._drift_step(u_hat),
                    self._linear_symbol,
                    self.dt,
                    self.num_spatial_dims,
                    self.num_points,
                    self._ewp,
                )
            return self._ewp.advance(
                u_hat,
                increment,
                self._drift_step(u_hat),
                self._linear_symbol,
                self.dt,
                self.num_spatial_dims,
                self.num_points,
                increment_trace=self._increment_trace,
            )
        if self.scheme in ("etdrk", "etdrk_taylor"):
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
