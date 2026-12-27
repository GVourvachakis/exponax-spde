"""Shared scalar stochastic forcing for Fourier steppers."""

from __future__ import annotations

from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from exponax import BaseStepper, fft, ifft, spectral
from jaxtyping import Array, Complex, Float, PRNGKeyArray

from .._cutoff import _warn_periodic_cutoff
from .._increments import _validate_increment
from .._scope import _SCOPE_URL
from .._warnings import NoiseRegularityWarning, TamingOrderWarning, _warn_at_caller
from ..noise import Conservative, Matern, Modes, Spectrum
from ..symmetry import Parity, project


def _coarsen_additive(propagator, increments):
    def propagate(total, increment):
        return propagator * total + increment, None

    total, _ = jax.lax.scan(propagate, increments[0], increments[1:])
    return total


def _validate_noise_parameters(parameters: tuple[tuple[str, float], ...]) -> bool:
    concrete = True
    for name, value in parameters:
        if isinstance(value, jax.core.Tracer):
            concrete = False
        elif value < 0:
            raise ValueError(f"{name} must be non-negative, got {value}.")
    return concrete


def _validate_milstein_decay(decay, num_spatial_dims):
    if isinstance(decay, jax.core.Tracer):
        raise ValueError(
            "Milstein requires a concrete spectral decay exponent. [structural] "
            "The trace-class spectral condition must be checked at construction. "
            f"See {_SCOPE_URL}"
        )
    if decay <= num_spatial_dims:
        raise ValueError(
            "Milstein requires trace-class noise (decay exponent > "
            "num_spatial_dims). See #8 for other noise regularity conditions. "
            "[mathematical] The pointwise Milstein correction needs a finite "
            f"continuum covariance trace. See {_SCOPE_URL}"
        )


def _warn_for_rough_noise(
    num_spatial_dims, sigma, diffusivity, decay_exponent, message
):
    if (
        num_spatial_dims >= 2
        and sigma != 0
        and diffusivity > 0
        and not isinstance(decay_exponent, jax.core.Tracer)
        and decay_exponent <= num_spatial_dims - 2
    ):
        _warn_at_caller(message, NoiseRegularityWarning)


def _warn_for_taming(order, use_taming):
    if order > 1 and not isinstance(use_taming, jax.core.Tracer) and use_taming:
        _warn_at_caller(
            "Taming changes the drift by O(h), so accuracy stays first order "
            "relative to the untamed model.",
            TamingOrderWarning,
        )


def phi1(z: Array) -> Array:
    r"""Evaluate $\varphi_1(z)=(e^z-1)/z$ with its analytic zero limit.

    Args:
        z: Scalar or array of real or complex arguments.

    Returns:
        Values of $\varphi_1$, with $\varphi_1(0)=1$ and derivative $1/2$ at zero.
    """
    z = jnp.asarray(z, dtype=jnp.result_type(z, 1.0))
    # The degree-four series is within round-off on this interval.
    small = jnp.abs(z) < jnp.finfo(z.dtype).eps ** 0.25
    safe = jnp.where(small, 1, z)
    t = jnp.where(small, z, 0)
    series = 1 + t * (1 / 2 + t * (1 / 6 + t * (1 / 24 + t / 120)))
    return jnp.where(small, series, jnp.expm1(safe) / safe)


def _spatial_shape(num_spatial_dims: int, num_points: int) -> tuple[int, ...]:
    return (num_points,) * num_spatial_dims


class _BaseStochasticStepper(BaseStepper):
    """Scalar noise on a periodic grid with a diagonal linear symbol.

    **Restrictions.**
    An unkeyed step cannot draw noise. Reflection requires compatible drift parity and
    axis-symmetric covariance; reflected or complex-symbol multiplicative forcing is not
    validated.
    """

    _complex_symbol: ClassVar[bool] = False
    _gradient_noise: ClassVar[bool] = False
    _noise_parities: ClassVar[tuple[Parity, ...]] = ()

    sigma: float
    noise_alpha: float
    noise_spectrum: Spectrum

    # Choose the noise scheme before tracing.
    noise_type: str = eqx.field(static=True)
    use_milstein: bool = eqx.field(static=True)
    mean_noise: bool = eqx.field(static=True)
    noise_symmetry: Parity | None = eqx.field(static=True)

    _linear_symbol: Array
    _propagator: Array
    _increment_amplitude: Array
    _wiener_variance: Array | None

    def _set_noise_spectrum(self, noise_spectrum: Spectrum) -> None:
        self.noise_spectrum = noise_spectrum
        matern = (
            noise_spectrum.inner
            if isinstance(noise_spectrum, Conservative)
            else noise_spectrum
        )
        self.noise_alpha = matern.alpha if isinstance(matern, Matern) else 1.0

    def _prepare_additive_noise(
        self,
        sigma: float,
        noise_spectrum: Spectrum,
        *,
        mean_noise: bool = True,
        noise_symmetry: Parity | None = None,
        linear_symbol: Array | None = None,
        dealiasing_fraction: float | None = None,
    ) -> None:
        self.sigma = sigma
        self._set_noise_spectrum(noise_spectrum)
        self.noise_type = "additive"
        self.use_milstein = False
        d, extent, n = self.num_spatial_dims, self.domain_extent, self.num_points
        derivative = spectral.build_derivative_operator(d, extent, n)
        if linear_symbol is None:
            linear_symbol = self._build_linear_operator(derivative)
        self._prepare_noise(
            linear_symbol if self._complex_symbol else linear_symbol.real,
            derivative,
            d,
            extent,
            n,
            self.dt,
            mean_noise=mean_noise,
            noise_symmetry=noise_symmetry,
            dealiasing_fraction=dealiasing_fraction,
        )

    def _prepare_noise(
        self,
        linear_symbol: Array,
        deriv_op: Array,
        num_spatial_dims: int,
        domain_extent: float,
        num_points: int,
        dt: float,
        *,
        mean_noise: bool,
        noise_symmetry: Parity | None,
        dealiasing_fraction: float | None = None,
    ) -> None:
        if noise_symmetry is not None:
            if self.noise_type != "additive":
                raise ValueError(
                    "noise_symmetry requires additive noise. [not yet validated] No "
                    "reflected multiplicative covariance and replay path has been "
                    "validated. See "
                    f"{_SCOPE_URL}"
                )
            if (
                isinstance(self.noise_spectrum, Modes)
                and not self.noise_spectrum.reflect
            ):
                raise ValueError(
                    "Directional Modes are not compatible with reflection. "
                    "[structural] A directional pair is not generally invariant under "
                    "the independent axis reflections. See "
                    f"{_SCOPE_URL}"
                )
            if noise_symmetry not in self._noise_parities:
                raise ValueError(
                    f"{type(self).__name__} does not support"
                    f" noise_symmetry={noise_symmetry!r}."
                    " [structural] The stepper only advertises parities its drift can "
                    "preserve. See "
                    f"{_SCOPE_URL}"
                )
        self.noise_symmetry = noise_symmetry
        self.mean_noise = mean_noise
        self._linear_symbol = linear_symbol
        _warn_periodic_cutoff(
            linear_symbol,
            dealiasing_fraction,
            num_points,
            domain_extent,
            dt,
            self.sigma,
            self.noise_alpha,
            self.noise_spectrum,
        )
        noise_type = self.noise_type
        if self._complex_symbol and noise_type != "additive":
            raise ValueError(
                "Complex symbols support additive noise only. [not yet validated] "
                "Complex-symbol Wiener products and temporal coupling have not been "
                "validated. See "
                f"{_SCOPE_URL}"
            )
        self._propagator = jnp.exp(dt * self._linear_symbol)
        dx_d = (domain_extent / num_points) ** num_spatial_dims
        q = self._noise_weights(deriv_op, num_points)
        if noise_type == "additive":
            decay = linear_symbol.real if self._complex_symbol else linear_symbol
            variance_factor = dt * phi1(2 * dt * decay)
            self._increment_amplitude = self._additive_amplitude(
                q, dx_d, variance_factor, deriv_op, num_points
            )
            self._wiener_variance = None
        else:
            self._increment_amplitude = jnp.sqrt(q * dt / dx_d)
            # Only the last rFFT axis omits negative frequencies. DC and the
            # even-grid Nyquist plane occur once in the full spectrum.
            weights = jnp.full(q.shape[-1], 2, dtype=q.dtype).at[0].set(1)
            if num_points % 2 == 0:
                weights = weights.at[-1].set(1)
            self._wiener_variance = (
                dt / dx_d * jnp.sum(weights * q) / num_points**num_spatial_dims
            )

    def _noise_weights(self, deriv_op, num_points):
        num_spatial_dims = deriv_op.shape[0]
        linear_symbol = self._linear_symbol
        # Physical wavenumber squared: |k|²_phys = -∑ᵢ (∂/∂xᵢ)²_k (real part)
        k_sq = -jnp.sum(deriv_op**2, axis=0, keepdims=True).real  # (1, *wn)
        q = self.noise_spectrum(k_sq)
        if not self.mean_noise:
            q = q.at[(0,) * q.ndim].set(0)
        if self._complex_symbol:
            mirror = linear_symbol
            reverse = (-jnp.arange(num_points)) % num_points
            for axis in range(1, num_spatial_dims):
                mirror = jnp.take(mirror, reverse, axis=axis)
            last = jnp.arange(linear_symbol.shape[-1])
            boundary = last == 0
            if num_points % 2 == 0:
                boundary = boundary | (last == num_points // 2)
            # The other half of a non-boundary mode is implicit in the rFFT.
            q = jnp.where(boundary & (linear_symbol != jnp.conj(mirror)), 0, q)
        return q

    def _gradient_weights(self, deriv_op, num_points):
        return deriv_op.imag, spectral.oddball_filter_mask(
            deriv_op.shape[0], num_points
        )

    def _additive_amplitude(
        self, q, dx_d, variance_factor, deriv_op, num_points, *, potential=False
    ):
        # Keep the legacy order of operations when scaling the OU variance.
        amplitude = self.sigma * jnp.sqrt(q * variance_factor / dx_d)
        if self._gradient_noise and not potential:
            wavenumbers, mask = self._gradient_weights(deriv_op, num_points)
            amplitude = amplitude * wavenumbers * mask
        return amplitude

    def step(self, u: Float[Array, "1 * N"]) -> Float[Array, "1 * N"]:
        """Disabled: stochastic steppers require a PRNG key.

        Raises
        ------
        NotImplementedError
            Always.  Use ``stepper(u, key=key)`` or
            ``stepper.step_fourier(u_hat, key=key)`` instead.
        """
        raise NotImplementedError(
            f"{type(self).__name__}.step() is not available"
            " because a PRNG key is required for the noise increment.\n"
            "Use stepper(u, key=key) or stepper.step_fourier(u_hat, key=key)."
            " [structural] A stochastic step requires a key or a supplied increment. "
            "See "
            f"{_SCOPE_URL}"
        )

    def __call__(
        self,
        u: Float[Array, "1 * N"],
        *,
        key: PRNGKeyArray,
    ) -> Float[Array, "1 * N"]:
        """Perform one stochastic step in physical space.

        **Arguments:**

        - `u`: The current physical-space field, shape ``(1, N)`` for
            1-D, ``(1, N, N)`` for 2-D, etc.
        - `key`: A JAX PRNGKey consumed to draw the noise increment.
            Two calls with the same ``u`` but different keys produce
            independent outcomes.

        **Returns:**

        - `u_next`: Updated field, same shape as ``u``.

        !!! note
            For batched operation use ``jax.vmap``::

                u_batch = jax.vmap(lambda k: stepper(u0, key=k))(keys)
        """
        expected = (self.num_channels,) + _spatial_shape(
            self.num_spatial_dims, self.num_points
        )
        if u.shape != expected:
            raise ValueError(
                f"Expected shape {expected}, got {u.shape}. "
                "Use jax.vmap for batched operation."
            )
        u_hat = fft(u, num_spatial_dims=self.num_spatial_dims)
        u_hat_next = self.step_fourier(u_hat, key=key)
        return ifft(
            u_hat_next,
            num_spatial_dims=self.num_spatial_dims,
            num_points=self.num_points,
        ).real

    def sample_increment(self, key: PRNGKeyArray) -> Complex[Array, "1 ... (N//2)+1"]:
        """Draw an additive convolution or a σ-free Wiener increment as raw rFFT."""
        amplitude = self._increment_amplitude
        shape = (self.num_channels,) + _spatial_shape(
            self.num_spatial_dims, self.num_points
        )
        white = jax.random.normal(key, shape, dtype=amplitude.dtype)
        if self.noise_symmetry is not None:
            white = project(white, self.noise_symmetry)
        return amplitude * fft(white, num_spatial_dims=self.num_spatial_dims)

    def _increment_signature(self):
        amplitude = self._increment_amplitude
        return jax.ShapeDtypeStruct(amplitude.shape, jnp.result_type(amplitude, 1j))

    def _drift_step(self, u_hat):
        return super().step_fourier(u_hat)

    def step_with_increment(
        self,
        u_hat: Complex[Array, "1 ... (N//2)+1"],
        increment: Complex[Array, "1 ... (N//2)+1"],
    ) -> Complex[Array, "1 ... (N//2)+1"]:
        """Apply the selected ETDRK drift and the supplied increment."""
        _validate_increment(increment, self._increment_signature())
        drift = self._drift_step(u_hat)
        if self.noise_type == "additive":
            return drift + increment

        d, n = self.num_spatial_dims, self.num_points
        u = ifft(u_hat, num_spatial_dims=d, num_points=n)
        dw = ifft(increment, num_spatial_dims=d, num_points=n)
        kick = self.sigma * u * dw
        if self.use_milstein:
            kick = kick + 0.5 * self.sigma**2 * u * (dw**2 - self._wiener_variance)
        return drift + self._propagator * fft(kick, num_spatial_dims=d)

    def coarsen_increments(
        self, increments: Complex[Array, "r 1 ... (N//2)+1"]
    ) -> Complex[Array, "1 ... (N//2)+1"]:
        """Combine r consecutive fine increments into one increment of length r·dt.

        Weight additive convolutions by the propagator for the remaining fine
        steps. Sum plain multiplicative Wiener increments before applying the
        collocation product and optional Milstein correction at the coarse step.
        """
        _validate_increment(increments, self._increment_signature(), stacked=True)
        if self.noise_type != "additive":
            return jnp.sum(increments, axis=0)

        return _coarsen_additive(self._propagator, increments)

    def step_fourier(
        self,
        u_hat: Complex[Array, "1 ... (N//2)+1"],
        *,
        key: PRNGKeyArray,
    ) -> Complex[Array, "1 ... (N//2)+1"]:
        """Perform a stochastic step with Fourier-space input and output.

        The multiplicative kick is evaluated on the physical grid. Use this
        method when the caller already holds the Fourier representation. For long
        loops in two or more dimensions, see the increment API in the noise-model
        documentation.

        **Arguments:**

        - `u_hat`: The real-valued Fourier transform of the current field,
            shape ``(1, ..., (N//2)+1)``.
        - `key`: A JAX PRNGKey.

        **Returns:**

        - `u_next_hat`: Fourier transform of the updated field, same
            shape as ``u_hat``.
        """
        return self.step_with_increment(u_hat, self.sample_increment(key))
