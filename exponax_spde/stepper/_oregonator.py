"""Experimental stochastic two-variable Oregonator."""

from math import ceil
from operator import index

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from exponax import fft, ifft, spectral
from jaxtyping import Array, PRNGKeyArray

from .._increments import _validate_increment
from .._scope import _SCOPE_URL
from .._warnings import NoiseRegularityWarning, _warn_at_caller
from ..noise import _resolve_spectrum
from ._base import phi1
from ._block_reaction_diffusion import _apply, _BlockReactionDiffusion
from ._reaction_diffusion_system import _vector


def _equilibrium(f, q, phi):
    if phi == 0:
        b, c = f + q - 1, q * (1 + f)
        gap = np.hypot(b, 2 * np.sqrt(c))
        return 2 * c / (gap + b) if b >= 0 else (gap - b) / 2
    roots = np.roots((1, f + q - 1, phi - q * (1 + f), -phi * q))
    return np.max(roots.real[(roots.imag == 0) & (roots.real > 0)], initial=0)


def _frozen_rate_weights(z):
    """Return the decay, gain and averaging weights for loss times step z.

    The decay is the (2,4) Padé approximant of exp(-z), the gain is
    (1 - decay)/z and the average is the weight alpha of Mott, Oran and van
    Leer (2000), Eq. (39). The polynomials are homogeneous in s and t = z*s,
    which are bounded, and all terms are non-negative for z >= 0. Large
    rates therefore neither cancel nor overflow.
    """
    s = 1 / (1 + jnp.abs(z))
    t = z * s
    lower = t**3 + 12 * s * t**2 + 60 * s**2 * t + 360 * s**3
    upper = t**4 + 12 * s * t**3 + 72 * s**2 * t**2 + 240 * s**3 * t + 360 * s**4
    decay = 12 * s**2 * ((t - 5 * s) ** 2 + 5 * s**2) / upper
    average = (t**3 + 11 * s * t**2 + 60 * s**2 * t + 180 * s**3) / lower
    return decay, s * lower / upper, average


def _reaction_substep(state, tau, epsilon, f, q, phi):
    """Apply one predictor-corrector step of Mott, Oran and van Leer (2000).

    With g = (f*v + phi)/(u + q) the activator has production (u + q*g)/epsilon
    and loss rate (u + g)/epsilon. Both are non-negative for u, v >= 0, so u and
    v stay non-negative for every tau.
    """
    u, v = state

    def rates(x, z):
        valid = x > -q
        g = (f * z + phi) / jnp.where(valid, x + q, 1)
        return jnp.where(valid, (x + q * g) / epsilon, jnp.nan), (x + g) / epsilon

    production, loss = rates(u, v)
    decay, gain, _ = _frozen_rate_weights(tau * loss)
    first = decay * u + tau * gain * production
    decay_v, gain_v, average_v = _frozen_rate_weights(tau)
    next_production, next_loss = rates(first, decay_v * v + tau * gain_v * u)
    decay, gain, average = _frozen_rate_weights(tau * (loss + next_loss) / 2)
    production = average * next_production + (1 - average) * production
    activator = decay * u + tau * gain * production
    inhibitor = decay_v * v + tau * gain_v * (average_v * first + (1 - average_v) * u)
    return jnp.where(activator > -q, jnp.stack((activator, inhibitor)), jnp.nan)


class StochasticOregonator(_BlockReactionDiffusion):
    r"""Experimental periodic two-variable Tyson–Fife Oregonator.

    The physical state is $(u,v)$ with activator drift
    $[u-u^2-(fv+\phi)(u-q)/(u+q)]/\epsilon$ and recovery drift $u-v$.
    The homogeneous positive equilibrium $(s,s)$ centres the internal
    exponential Runge–Kutta step. The block at wavevector $k$ is the
    homogeneous Jacobian minus the diagonal diffusion $|k|^2D$.
    The nonlinear stages evaluate the remainder on the dealiased field.
    Additive forcing drives each field independently through a shared
    spatial spectrum and a separate amplitude.

    Args:
        num_spatial_dims (int): Spatial dimension, from one to three.
        domain_extent (float): Side length of the periodic box.
        num_points (int): Points along each axis.
        dt (float): Positive time step.
        epsilon (float): Positive ratio of kinetic time scales.
        f (float): Positive stoichiometric parameter.
        q (float): Positive pole parameter.
        phi (float): Non-negative constant photosensitive term.
        diffusivity (array-like): Non-negative diffusivities of u and v.
        order (int): Deterministic exponential Runge–Kutta order, one to four.
        dealiasing_fraction (float or None): Per-axis mask for the reaction.
        sigma (array-like): Independent non-negative noise amplitudes of u and v.
        mean_noise (bool): Whether to force the zero mode in both fields.
        noise_alpha (float): Matérn exponent if no spectrum is given.
        noise_spectrum (Spectrum or None): Shared spectrum for the two fields.
        scheme (str): "etdrk" or experimental "strang". The split scheme applies
            a pointwise production-loss solver around exact diffusion and its
            additive convolution.
        reaction_substeps (int or None): Substeps per split reaction half step.
            None uses at least four, with width at most epsilon/32. A traced dt or
            epsilon requires an explicit count.

    Attributes:
        equilibrium: The positive real equilibrium (s, s). The largest real
            root is chosen if the illuminated kinetics have several equilibria.

    **Restrictions.**
    An input, reaction stage or output at or below $u=-q$ produces NaN.
    The stepper applies no clipping or taming. The regularity warning in
    two and three dimensions screens for positive linear regularity.
    No renormalisation theory is established for this rational reaction.
    The regular step uses constant illumination. Supplied illumination is
    supported in one spatial dimension with ETDRK2.
    """

    equilibrium: tuple[float, float]
    dt: float
    scheme: str = eqx.field(static=True)
    _reaction_substeps: int | None = eqx.field(static=True)
    _reaction_parameters: Array | None
    _reaction_tau: Array | None
    _q: float | None = eqx.field(static=True)
    _phi: float = eqx.field(static=True)
    _centre: Array | None

    def __init__(
        self,
        num_spatial_dims,
        domain_extent,
        num_points,
        dt,
        *,
        epsilon=0.05,
        f=2.5,
        q=0.002,
        phi=0.0,
        diffusivity=(1.0, 1.0),
        order=2,
        dealiasing_fraction=0.5,
        sigma=(1e-4, 1e-4),
        mean_noise=False,
        noise_alpha=2.0,
        noise_spectrum=None,
        scheme="etdrk",
        reaction_substeps=None,
    ):
        if scheme not in ("etdrk", "strang"):
            raise ValueError('scheme must be "etdrk" or "strang".')
        self.scheme = scheme
        self._reaction_substeps = self._reaction_parameters = self._reaction_tau = None
        if scheme == "strang":
            self._init_strang(
                num_spatial_dims,
                domain_extent,
                num_points,
                dt,
                epsilon,
                f,
                q,
                phi,
                diffusivity,
                order,
                dealiasing_fraction,
                sigma,
                mean_noise,
                noise_alpha,
                noise_spectrum,
                reaction_substeps,
            )
            return
        if reaction_substeps is not None:
            raise ValueError('reaction_substeps is only used with scheme="strang".')

        epsilon, f, q, phi = _vector((epsilon, f, q, phi), 4, "kinetic parameters")
        if min(epsilon, f, q) <= 0 or phi < 0:
            raise ValueError("epsilon, f and q must be positive, and phi non-negative.")
        diffusion = _vector(diffusivity, 2, "diffusivity")
        sigma = _vector(sigma, 2, "sigma")
        if np.any(diffusion < 0) or np.any(sigma < 0):
            raise ValueError("diffusivity and sigma must be non-negative.")
        if not isinstance(mean_noise, (bool, np.bool_)):
            raise ValueError("mean_noise must be a bool.")

        epsilon, f, q, phi = map(float, (epsilon, f, q, phi))
        centre = float(_equilibrium(f, q, phi))
        if not (np.isfinite(centre) and centre > 0):
            raise ValueError("The positive equilibrium must be finite.")
        s_plus_q = centre + q
        inhibitor = f * centre + phi
        jacobian = np.array(
            [
                [
                    (1 - 2 * centre - 2 * q * inhibitor / s_plus_q**2) / epsilon,
                    -f * (centre - q) / (epsilon * s_plus_q),
                ],
                [1.0, -1.0],
            ]
        )
        spectrum = _resolve_spectrum(noise_alpha, noise_spectrum, default_alpha=2.0)

        power = np.diag(sigma.astype(float) ** 2)

        def coefficients(wave):
            blocks = jacobian - np.asarray(wave[0])[..., None, None] * np.diag(
                diffusion
            )
            weights = np.array(spectrum(wave)[0], dtype=float)
            if not np.isfinite(weights).all() or np.any(weights < 0):
                raise ValueError("noise_spectrum must have finite non-negative power.")
            if not mean_noise:
                weights[(0,) * num_spatial_dims] = 0
            return blocks, weights[..., None, None] * power

        def remainder(deviation, light=None):
            du, dv = deviation
            denominator = s_plus_q + du
            valid = denominator > 0
            safe = jnp.where(valid, denominator, 1)
            # Subtract the constant and linear terms algebraically. The result
            # vanishes to second order without cancellation near equilibrium.
            difference = 2 * q * du / (safe * s_plus_q)
            nonlinear = (
                -(du**2) + difference * (inhibitor * du / s_plus_q - f * dv)
            ) / epsilon
            if light is not None:
                nonlinear -= (light - phi) * (1 - 2 * q / safe) / epsilon
            return jnp.stack((jnp.where(valid, nonlinear, jnp.nan), jnp.zeros_like(du)))

        super().__init__(
            num_spatial_dims,
            domain_extent,
            num_points,
            dt,
            coefficients,
            remainder,
            order,
            dealiasing_fraction,
        )
        self.equilibrium = (centre, centre)
        self._q = q
        self._phi = phi
        spec = self._spec()
        dc = (slice(None),) + (0,) * self.num_spatial_dims
        self._centre = (
            jnp.zeros(spec.shape, spec.dtype)
            .at[dc]
            .set(centre * self.num_points**self.num_spatial_dims)
        )
        self._warn_regularity(diffusion, sigma, spectrum)

    def _init_strang(
        self,
        d,
        length,
        n,
        dt,
        epsilon,
        f,
        q,
        phi,
        diffusivity,
        order,
        fraction,
        sigma,
        mean_noise,
        alpha,
        spectrum,
        substeps,
    ):
        if order != 2:
            raise ValueError('scheme="strang" requires order=2.')
        if fraction not in (0.5, None):
            raise ValueError(
                'scheme="strang" requires default or None dealiasing_fraction.'
            )
        traced = any(isinstance(v, jax.core.Tracer) for v in (dt, epsilon))
        if substeps is None and traced:
            raise ValueError(
                "Supply explicit reaction_substeps without concrete dt and epsilon."
            )
        if substeps is not None:
            if isinstance(substeps, (bool, np.bool_)):
                raise ValueError("reaction_substeps must be a positive integer.")
            try:
                substeps = index(substeps)
            except TypeError as exc:
                raise ValueError(
                    "reaction_substeps must be a positive integer."
                ) from exc
            if substeps < 1:
                raise ValueError("reaction_substeps must be a positive integer.")

        d, n = index(d), index(n)
        if not (1 <= d <= 3 and n >= 2 and np.isfinite(length) and length > 0):
            raise ValueError(
                "Expected 1–3 dimensions, at least two points and positive extent."
            )
        for name, value in (("dt", dt), ("epsilon", epsilon), ("q", q)):
            if not isinstance(value, jax.core.Tracer) and not (
                np.isfinite(value) and value > 0
            ):
                raise ValueError(f"{name} must be finite and positive.")
        f, phi = map(float, _vector((f, phi), 2, "f and phi"))
        if f <= 0 or phi < 0:
            raise ValueError("f must be positive and phi non-negative.")
        diffusion, sigma = (
            _vector(diffusivity, 2, "diffusivity"),
            _vector(sigma, 2, "sigma"),
        )
        if np.any(diffusion < 0) or np.any(sigma < 0):
            raise ValueError("diffusivity and sigma must be non-negative.")
        if not isinstance(mean_noise, (bool, np.bool_)):
            raise ValueError("mean_noise must be a bool.")

        if substeps is None:
            substeps = max(4, ceil(16 * float(dt) / float(epsilon)))
        self._reaction_substeps = substeps
        self._reaction_tau = jnp.asarray(dt / (2 * substeps))
        self._reaction_parameters = jnp.asarray((epsilon, f, q, phi))
        self._phi = phi
        self._q = None if isinstance(q, jax.core.Tracer) else float(q)
        if self._q is None:
            if phi == 0:
                b, c = f + q - 1, q * (1 + f)
                gap = jnp.hypot(b, 2 * jnp.sqrt(c))
                centre = jnp.where(b >= 0, 2 * c / (gap + b), (gap - b) / 2)
            else:
                roots = jnp.roots(
                    jnp.stack((1.0, f + q - 1, phi - q * (1 + f), -phi * q)),
                    strip_zeros=False,
                )
                centre = jnp.max(jnp.where(roots.imag == 0, roots.real, 0), initial=0)
        else:
            centre = float(_equilibrium(f, self._q, phi))
            if not (np.isfinite(centre) and centre > 0):
                raise ValueError("The positive equilibrium must be finite.")
        self.equilibrium, self._centre = (centre, centre), None
        self.num_spatial_dims, self.num_points, self.num_channels = d, n, 2
        self.domain_extent, self.dt, self.dx = float(length), dt, float(length / n)
        self._order, self._weights, self._half_propagator, self._drift = (
            2,
            (),
            None,
            None,
        )
        self._zero_noise = not np.any(sigma)

        derivative = spectral.build_derivative_operator(d, length, n)
        k2 = -spectral.build_laplace_operator(derivative).real
        z = -dt * k2[0, ..., None] * diffusion
        spectrum = _resolve_spectrum(alpha, spectrum, default_alpha=2.0)
        power = jnp.asarray(spectrum(k2)[0])
        if not isinstance(power, jax.core.Tracer) and not (
            np.isfinite(power).all() and (np.asarray(power) >= 0).all()
        ):
            raise ValueError("noise_spectrum must have finite non-negative power.")
        if not mean_noise:
            power = power.at[(0,) * d].set(0)
        diagonal = jnp.eye(2, dtype=jnp.result_type(1j))
        self._propagator = jnp.exp(z)[..., None] * diagonal
        scale = np.divide(sigma, self.dx ** (d / 2))
        zero_power = power[..., None] == 0
        variance = dt * phi1(2 * z) * power[..., None]
        # A zero-power mode has zero tangent, including through the square root.
        factor = jnp.where(zero_power, 0, jnp.sqrt(jnp.where(zero_power, 1, variance)))
        factor = factor * scale
        self._factor = factor[..., None] * diagonal

        self._warn_regularity(diffusion, sigma, spectrum)

    def _warn_regularity(self, diffusion, sigma, spectrum):
        d = self.num_spatial_dims
        regularity = d - 2 * (diffusion > 0)
        if d >= 2 and np.any((sigma > 0) & (spectrum.decay_exponent <= regularity)):
            _warn_at_caller(
                "Oregonator forcing fails the continuum regularity screen. "
                "[mathematical] No renormalisation theory is established "
                f"for this rational reaction. See {_SCOPE_URL}",
                NoiseRegularityWarning,
            )

    def _strang_step(self, state, increment):
        d, n = self.num_spatial_dims, self.num_points
        q = self._reaction_parameters[2]

        def half_step(y):
            def react(_, pointwise):
                return _reaction_substep(
                    pointwise, self._reaction_tau, *self._reaction_parameters
                )

            return jax.lax.fori_loop(0, self._reaction_substeps, react, y)

        y = half_step(ifft(state, num_spatial_dims=d, num_points=n))
        middle = _apply(self._propagator, fft(y, num_spatial_dims=d)) + increment
        y = ifft(middle, num_spatial_dims=d, num_points=n)
        y = half_step(y)
        return jnp.where(jnp.all(y[0] > -q), fft(y, num_spatial_dims=d), jnp.nan)

    @property
    def phi(self) -> float:
        """The constant light used by the equilibrium and linear block."""
        return self._phi

    def _require_1d_light(self):
        if self.num_spatial_dims != 1:
            raise ValueError(
                "Oregonator supplied light requires one spatial dimension. "
                "[not yet validated] The log-normal light basis and its validation "
                f"are one-dimensional. See {_SCOPE_URL}"
            )

    def _require_etdrk2_light(self):
        if self.scheme == "strang":
            raise ValueError(
                f'Oregonator supplied light requires scheme="etdrk". See {_SCOPE_URL}'
            )
        if self._order != 2:
            raise ValueError(
                "Oregonator supplied light requires ETDRK order 2. "
                "[not yet validated] The left-point light rule is registered for "
                f"the two ETDRK2 stages. See {_SCOPE_URL}"
            )

    def _above_pole(self, state):
        activator = ifft(
            state[:1],
            num_spatial_dims=self.num_spatial_dims,
            num_points=self.num_points,
        )
        return jnp.all(activator > -self._q)

    def _advance(self, state, *, light=None):
        if self.scheme == "strang":
            return self._strang_step(state, jnp.zeros_like(state))
        reaction_args = () if light is None else (light,)
        result = super()._advance(state - self._centre, reaction_args=reaction_args)
        result = result + self._centre
        valid = self._above_pole(state) & self._above_pole(result)
        return jnp.where(valid, result, jnp.nan)

    def step_with_increment(self, u_hat: Array, increment: Array) -> Array:
        """Advance the Fourier state, invalidating a kick that crosses the pole."""
        if self.scheme == "strang":
            spec = self._spec()
            _validate_increment(u_hat, spec)
            _validate_increment(increment, spec)
            return self._strang_step(u_hat, increment)
        result = super().step_with_increment(u_hat, increment)
        return jnp.where(self._above_pole(result), result, jnp.nan)

    def step(self, u: Array, *, key: PRNGKeyArray) -> Array:
        """Advance the physical concentrations, checking the supplied grid."""
        result = super().step(u, key=key)
        q = self._reaction_parameters[2] if self.scheme == "strang" else self._q
        return jnp.where(jnp.all(u[0] > -q), result, jnp.nan)

    def step_with_light(self, u: Array, light: Array, *, key: PRNGKeyArray) -> Array:
        """Advance a 1-D state with a supplied non-negative light field.

        The same field enters both ETDRK2 stages. The linear part and
        equilibrium use the constant mean phi. A negative or non-finite
        light value or a pole crossing gives an all-NaN result.
        """
        self._require_1d_light()
        self._require_etdrk2_light()
        self._validate_state(u)
        light = jnp.asarray(light)
        if light.shape != (self.num_points,) or light.dtype.kind not in "iuf":
            raise ValueError(f"Expected real light with shape ({self.num_points},).")
        cast_light = light.astype(u.dtype)
        valid_light = jnp.all((light >= 0) & jnp.isfinite(cast_light))
        result = self._advance(fft(u, num_spatial_dims=1), light=cast_light)
        if not self._zero_noise:
            result = result + self.sample_increment(key)
            result = jnp.where(self._above_pole(result), result, jnp.nan)
        physical = ifft(result, num_spatial_dims=1, num_points=self.num_points)
        return jnp.where(valid_light & jnp.all(u[0] > -self._q), physical, jnp.nan)

    __call__ = step
