"""Experimental stochastic two-variable Oregonator."""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from exponax import fft, ifft
from jaxtyping import Array, PRNGKeyArray

from .._scope import _SCOPE_URL
from .._warnings import NoiseRegularityWarning, _warn_at_caller
from ..noise import _resolve_spectrum
from ._block_reaction_diffusion import _BlockReactionDiffusion
from ._reaction_diffusion_system import _vector


def _equilibrium(f, q, phi):
    if phi == 0:
        b, c = f + q - 1, q * (1 + f)
        gap = np.hypot(b, 2 * np.sqrt(c))
        return 2 * c / (gap + b) if b >= 0 else (gap - b) / 2
    roots = np.roots((1, f + q - 1, phi - q * (1 + f), -phi * q))
    return np.max(roots.real[(roots.imag == 0) & (roots.real > 0)], initial=0)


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

    Attributes:
        equilibrium: The positive real equilibrium (s, s). The largest real
            root is chosen if the illuminated kinetics have several equilibria.

    Restrictions
    An input, reaction stage or output at or below $u=-q$ produces NaN.
    The stepper applies no clipping or taming. The regularity warning in
    two and three dimensions screens for positive linear regularity.
    No renormalisation theory is established for this rational reaction.
    The regular step uses constant illumination. Supplied illumination is
    supported in one spatial dimension with ETDRK2.
    """

    equilibrium: tuple[float, float] = eqx.field(static=True)
    _q: float = eqx.field(static=True)
    _phi: float = eqx.field(static=True)
    _centre: Array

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
    ):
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
        regularity = self.num_spatial_dims - 2 * (diffusion > 0)
        if self.num_spatial_dims >= 2 and np.any(
            (sigma > 0) & (spectrum.decay_exponent <= regularity)
        ):
            _warn_at_caller(
                "Oregonator forcing fails the continuum regularity screen. "
                "[mathematical] No renormalisation theory is established "
                f"for this rational reaction. See {_SCOPE_URL}",
                NoiseRegularityWarning,
            )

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
        reaction_args = () if light is None else (light,)
        result = super()._advance(state - self._centre, reaction_args=reaction_args)
        result = result + self._centre
        valid = self._above_pole(state) & self._above_pole(result)
        return jnp.where(valid, result, jnp.nan)

    def step_with_increment(self, u_hat: Array, increment: Array) -> Array:
        """Advance the Fourier state, invalidating a kick that crosses the pole."""
        result = super().step_with_increment(u_hat, increment)
        return jnp.where(self._above_pole(result), result, jnp.nan)

    def step(self, u: Array, *, key: PRNGKeyArray) -> Array:
        """Advance the physical concentrations, checking the supplied grid."""
        result = super().step(u, key=key)
        return jnp.where(jnp.all(u[0] > -self._q), result, jnp.nan)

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
