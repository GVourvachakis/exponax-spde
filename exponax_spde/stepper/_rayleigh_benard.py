"""Free-slip Rayleigh–Bénard convection on a Fourier–sine mesh."""

from operator import index

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, PRNGKeyArray

from .. import bounded
from .._cutoff import _warn_unstable_modes
from .._increments import _validate_increment
from .._scope import _SCOPE_URL
from ..noise import Modes
from ._block_linear import _exponential, _kick_covariance, _kick_factor, _phi
from ._block_reaction_diffusion import _apply


def _vertical_transform(field, transform, boundary):
    # The bounded transform acts on every spatial axis. Flatten the leading
    # axes into its channel axis to keep this transform vertical.
    return transform(field.reshape(-1, field.shape[-1]), boundary).reshape(field.shape)


class StochasticRayleighBenard(eqx.Module):
    r"""Two-dimensional convection between free-slip, fixed-temperature plates.

    The physical state is (vorticity, temperature deviation). The horizontal
    grid is periodic on $[0,L_x)$ and the vertical grid is cell-centred on
    $[0,1]$. The horizontal mean vorticity can drive shear. Equal streamfunction
    values at the walls fix zero bulk horizontal momentum. Nonlinear drift uses
    ETDRK4 with the full coupled linear block and an alias-free quadratic mask.

    Args:
        num_spatial_dims (int): Must be two.
        domain_extent (float): Horizontal period in units of layer depth.
        num_points (int): Number of horizontal points.
        dt (float): Step in thermal-diffusion time units.
        num_vertical_points (int or None): Vertical points, defaulting to num_points.
        prandtl (float): Positive Prandtl number.
        rayleigh (float): Non-negative Rayleigh number.
        nonlinear (bool): Include the two advective Jacobians.
        sigma (float): Non-negative vorticity forcing amplitude.
        noise_spectrum (Modes or None): Forced positive horizontal and vertical
            mode pairs. The default forces (1, 1). Both horizontal harmonics
            receive rate $\sigma^2 q$ in orthonormal real coordinates.

    Restrictions
    Forcing is white in time on the named modes, with no direct thermal
    forcing. Horizontal mean and even-grid horizontal Nyquist forcing are
    excluded. The vertical sine basis imposes the plate conditions.
    """

    boundary: str = eqx.field(static=True)
    prandtl: float = eqx.field(static=True)
    rayleigh: float = eqx.field(static=True)
    sigma: float = eqx.field(static=True)
    noise_spectrum: Modes
    num_spatial_dims: int = eqx.field(static=True)
    num_channels: int = eqx.field(static=True)
    num_points: int = eqx.field(static=True)
    num_vertical_points: int = eqx.field(static=True)
    domain_extent: float = eqx.field(static=True)
    dt: float = eqx.field(static=True)
    _cell_scale: float = eqx.field(static=True)
    _zero_noise: bool = eqx.field(static=True)
    _laplace: Array
    _dx_symbol: Array
    _vertical_k: Array
    _mask: Array
    _linear: Array
    _propagator: Array
    _half_propagator: Array | None
    _weights: tuple[Array, ...]
    _factor: Array

    def __init__(
        self,
        num_spatial_dims,
        domain_extent,
        num_points,
        dt,
        *,
        num_vertical_points=None,
        prandtl=1.0,
        rayleigh=650.0,
        nonlinear=True,
        sigma=0.1,
        noise_spectrum=None,
    ):
        if index(num_spatial_dims) != 2:
            raise ValueError(
                "Rayleigh–Bénard requires two spatial dimensions. "
                "[not yet validated] The mixed basis and vorticity–temperature "
                f"system cover two dimensions. See {_SCOPE_URL}"
            )
        nx = index(num_points)
        nz = nx if num_vertical_points is None else index(num_vertical_points)
        if nx < 4 or nz < 2:
            raise ValueError(
                "Require at least four horizontal and two vertical points."
            )
        if not (np.isfinite(domain_extent) and domain_extent > 0):
            raise ValueError("domain_extent must be finite and positive.")
        if not (np.isfinite(dt) and dt > 0 and np.isfinite(prandtl) and prandtl > 0):
            raise ValueError("dt and prandtl must be finite and positive.")
        if not (
            np.isfinite(rayleigh)
            and rayleigh >= 0
            and np.isfinite(sigma)
            and sigma >= 0
        ):
            raise ValueError("rayleigh and sigma must be finite and non-negative.")
        spectrum = Modes([(1, 1)]) if noise_spectrum is None else noise_spectrum
        if not isinstance(spectrum, Modes) or not spectrum.reflect:
            raise ValueError(
                "Rayleigh–Bénard requires sign-reflected Modes. "
                "[not yet validated] Body forcing uses explicit real mode pairs "
                f"in a mixed Fourier–sine basis. See {_SCOPE_URL}"
            )
        for mode in spectrum.indices:
            if len(mode) != 2 or not (
                1 <= mode[0] <= (nx - 1) // 2 and 1 <= mode[1] <= nz
            ):
                raise ValueError(
                    "Expected nonzero horizontal modes below Nyquist and vertical "
                    f"sine indices in [1, {nz}]. [structural] The forcing uses "
                    "paired horizontal harmonics and vertical sine modes. "
                    f"See {_SCOPE_URL}"
                )

        self.boundary = "free-slip"
        self.prandtl, self.rayleigh, self.sigma = map(float, (prandtl, rayleigh, sigma))
        self.noise_spectrum = spectrum
        self.num_spatial_dims, self.num_channels = 2, 2
        self.num_points, self.num_vertical_points = nx, nz
        self.domain_extent, self.dt = float(domain_extent), float(dt)
        self._cell_scale = float(np.sqrt(domain_extent / (nx * nz)))
        j = np.arange(nx // 2 + 1)
        n = np.arange(1, nz + 1)
        kx = 2 * np.pi * j[:, None] / domain_extent
        kz = np.pi * n
        wave_sq = kx**2 + kz**2
        # The even-grid horizontal Nyquist mode has no sine partner.
        dx = 1j * np.where(2 * j[:, None] == nx, 0, kx)
        blocks = np.zeros((*wave_sq.shape, 2, 2), dtype=complex)
        blocks[..., 0, 0] = -prandtl * wave_sq
        blocks[..., 1, 1] = -wave_sq
        blocks[..., 0, 1] = prandtl * rayleigh * dx
        blocks[..., 1, 0] = -dx / wave_sq
        power = np.zeros_like(blocks)
        for (horizontal, vertical), weight in zip(
            spectrum.indices, spectrum.weights, strict=True
        ):
            power[horizontal, vertical - 1, 0, 0] = sigma**2 * weight

        dtype = jnp.result_type(1j)
        self._linear = jnp.asarray(blocks, dtype=dtype)
        self._laplace = jnp.asarray(wave_sq, dtype=self._linear.real.dtype)
        self._dx_symbol = jnp.asarray(dx, dtype=dtype)
        self._vertical_k = jnp.asarray(kz, dtype=self._laplace.dtype)
        self._mask = jnp.asarray((3 * j[:, None] < nx) & (3 * n < 2 * nz))
        scaled = dt * blocks
        self._propagator = jnp.asarray(_exponential(scaled), dtype=dtype)
        covariance = _kick_covariance(blocks, power, dt)
        if not np.isfinite(covariance).all() or not np.isfinite(self._propagator).all():
            raise ValueError(
                "The convolution covariance and propagator must be finite."
            )
        self._factor = jnp.asarray(_kick_factor(covariance), dtype=dtype)
        self._zero_noise = not np.any(power)
        self._half_propagator = None
        self._weights = ()
        if nonlinear:
            _warn_unstable_modes(
                np.linalg.eigvals(blocks).real.max(axis=-1),
                (j, n),
                ((nx - 1) // 3, (2 * nz - 1) // 3),
                (2 * np.pi / domain_extent, np.pi),
                lambda modes: f"{3 * modes[0] + 1} × {3 * modes[1] // 2 + 1} points",
            )
            self._half_propagator = jnp.asarray(_exponential(scaled / 2), dtype=dtype)
            phi1, phi2, phi3 = (_phi(scaled, j) for j in (1, 2, 3))
            weights = (
                _phi(scaled / 2, 1) / 2,
                phi1 - 3 * phi2 + 4 * phi3,
                2 * phi2 - 4 * phi3,
                4 * phi3 - phi2,
            )
            self._weights = tuple(jnp.asarray(dt * w, dtype=dtype) for w in weights)

    def _physical_spec(self):
        shape = (2, self.num_points, self.num_vertical_points)
        return jax.ShapeDtypeStruct(shape, self._laplace.dtype)

    def _fourier_spec(self):
        return jax.ShapeDtypeStruct((2, *self._laplace.shape), self._linear.dtype)

    def _forward(self, state):
        sine = _vertical_transform(state, bounded.to_coefficients, "dirichlet")
        return jnp.fft.rfft(sine, axis=-2, norm="ortho")

    def _inverse(self, coefficients, boundary):
        real = jnp.fft.irfft(coefficients, n=self.num_points, axis=-2, norm="ortho")
        return (
            _vertical_transform(real, bounded.to_physical, boundary) / self._cell_scale
        )

    def to_coefficients(self, state: Array) -> Array:
        """Map physical values to volume-normalised Fourier–sine coordinates."""
        _validate_increment(state, self._physical_spec())
        return self._cell_scale * self._forward(state)

    def to_physical(self, coefficients: Array) -> Array:
        """Invert the Fourier–sine transform on the cell-centred grid."""
        _validate_increment(coefficients, self._fourier_spec())
        return self._inverse(coefficients, "dirichlet")

    def _vertical_derivative(self, coefficients):
        # The derivative of sin(n*pi*z) is n*pi*cos(n*pi*z). Cosine
        # slot zero is unused and cos(Nz*pi*z) vanishes at cell centres.
        interior = (self._vertical_k * coefficients)[..., :-1]
        cosine = jnp.pad(interior, ((0, 0), (0, 0), (1, 0)))
        return self._inverse(cosine, "neumann")

    def velocity(self, state: Array) -> Array:
        """Return the horizontal and vertical velocity on the physical grid."""
        stream = -self.to_coefficients(state)[:1] / self._laplace
        return jnp.concatenate(
            (
                -self._vertical_derivative(stream),
                self._inverse(self._dx_symbol * stream, "dirichlet"),
            )
        )

    def _jacobians(self, coefficients):
        state = self._mask * coefficients
        stream = -state[:1] / self._laplace
        fields = jnp.concatenate((stream, state))
        dx = self._inverse(self._dx_symbol * fields, "dirichlet")
        dz = self._vertical_derivative(fields)
        advection = dz[:1] * dx[1:] - dx[:1] * dz[1:]
        return self._mask * (self._cell_scale * self._forward(advection))

    def fourier_tendency(self, coefficients: Array) -> Array:
        """Evaluate the deterministic semidiscrete tendency."""
        _validate_increment(coefficients, self._fourier_spec())
        linear = _apply(self._linear, coefficients)
        return (
            linear
            if self._half_propagator is None
            else linear + self._jacobians(coefficients)
        )

    def _advance(self, coefficients):
        propagated = _apply(self._propagator, coefficients)
        if self._half_propagator is None:
            return propagated
        half_weight, w0, wm, w1 = self._weights
        half = _apply(self._half_propagator, coefficients)
        initial = self._jacobians(coefficients)
        first = half + _apply(half_weight, initial)
        middle = self._jacobians(first)
        second = half + _apply(half_weight, middle)
        next_middle = self._jacobians(second)
        end = _apply(self._half_propagator, first) + _apply(
            half_weight, 2 * next_middle - initial
        )
        return (
            propagated
            + _apply(w0, initial)
            + _apply(wm, middle + next_middle)
            + _apply(w1, self._jacobians(end))
        )

    def increment_from_normals(self, normals: Array) -> Array:
        """Apply the exact kick factor to two grids of independent unit normals."""
        _validate_increment(normals, self._physical_spec())
        return _apply(self._factor, self._forward(normals))

    def sample_increment(self, key: PRNGKeyArray) -> Array:
        """Sample the joint end-of-step kick in Fourier–sine coordinates."""
        if self._zero_noise:
            spec = self._fourier_spec()
            return jnp.zeros(spec.shape, spec.dtype)
        spec = self._physical_spec()
        return self.increment_from_normals(
            jax.random.normal(key, spec.shape, dtype=spec.dtype)
        )

    def step_with_increment(self, coefficients: Array, increment: Array) -> Array:
        """Advance the Fourier–sine state with a supplied terminal kick."""
        spec = self._fourier_spec()
        _validate_increment(coefficients, spec)
        _validate_increment(increment, spec)
        return self._advance(coefficients) + increment

    def coarsen_increments(self, increments: Array) -> Array:
        """Combine fine kicks with the powers of the coupled propagator."""
        spec = self._fourier_spec()
        _validate_increment(increments, spec, stacked=True)

        def combine(total, kick):
            return _apply(self._propagator, total) + kick, None

        total, _ = jax.lax.scan(combine, jnp.zeros(spec.shape, spec.dtype), increments)
        return total

    def step_fourier(self, coefficients: Array, *, key: PRNGKeyArray) -> Array:
        """Advance the Fourier–sine state with a sampled terminal kick."""
        return self.step_with_increment(coefficients, self.sample_increment(key))

    def step(self, state: Array, *, key: PRNGKeyArray) -> Array:
        """Advance the physical vorticity and temperature fields."""
        return self.to_physical(self.step_fourier(self.to_coefficients(state), key=key))

    __call__ = step
