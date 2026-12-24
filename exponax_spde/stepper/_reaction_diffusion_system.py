"""Periodic reaction systems with joint additive stochastic convolutions."""

from __future__ import annotations

from collections.abc import Callable
from operator import index

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from exponax import etdrk, fft, ifft, spectral
from exponax.nonlin_fun import BaseNonlinearFun
from exponax.stepper.reaction import FisherKPP, GrayScott
from jaxtyping import Array, PRNGKeyArray

from .._cutoff import _warn_periodic_cutoff
from .._increments import _validate_increment
from .._scope import _SCOPE_URL
from .._warnings import NoiseRegularityWarning, _warn_at_caller
from .._wick import _validate_wick_variance
from ..noise import _resolve_spectrum
from ._base import _coarsen_additive

_ETDRK = (etdrk.ETDRK1, etdrk.ETDRK2, etdrk.ETDRK3, etdrk.ETDRK4)


class _SystemReaction(BaseNonlinearFun):
    reaction: Callable[..., Array] = eqx.field(static=True)

    def __init__(self, d, n, fraction, reaction):
        super().__init__(d, n, dealiasing_fraction=fraction)
        self.reaction = reaction

    def __call__(self, u_hat, *reaction_args):
        return self.fft(self.reaction(self.ifft(u_hat), *reaction_args))


def _vector(value, channels, name):
    vector = np.asarray(value)
    if vector.shape != (channels,) or vector.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a real vector of length {channels}.")
    if not np.isfinite(vector).all():
        raise ValueError(f"{name} must be finite.")
    return vector


def _eigenfactor(covariance, rank_one):
    """Factor normalised symmetric matrices without perturbing zero power."""
    c = covariance.shape[-1]
    scale = np.max(np.abs(covariance), axis=(-2, -1), keepdims=True)
    matrix = covariance / np.where(scale == 0, 1, scale)
    if c == 1:
        return np.sqrt(covariance)
    if c == 2:
        a, b, d = matrix[..., 0, 0], matrix[..., 0, 1], matrix[..., 1, 1]
        radius = np.hypot((a - d) / 2, b)
        high = (a + d) / 2 + radius
        low = np.where(rank_one, 0, (a + d) / 2 - radius)
        values = np.stack((high, low), axis=-1)
        angle = np.arctan2(2 * b, a - d) / 2
        u, v = np.cos(angle), np.sin(angle)
        vectors = np.stack(
            (np.stack((u, -v), axis=-1), np.stack((v, u), axis=-1)), axis=-2
        )
    else:
        values, vectors = np.linalg.eigh(matrix)
        values[..., :-1] = np.where(
            np.asarray(rank_one)[..., None], 0, values[..., :-1]
        )
    if np.any(values < -64 * c * np.finfo(matrix.dtype).eps):
        raise ValueError("The convolution covariance must be positive semidefinite.")
    factor = vectors * np.sqrt(np.maximum(values, 0))[..., None, :]
    if c == 2:
        diagonal = np.sqrt(np.diagonal(matrix, axis1=-2, axis2=-1))[..., None, :]
        factor = np.where((b == 0)[..., None, None], np.eye(c) * diagonal, factor)
    active = np.diagonal(matrix, axis1=-2, axis2=-1) != 0
    return np.where(active[..., :, None], factor, 0) * np.sqrt(scale)


def _noise_factor(
    symbol, diffusivity, dt, dx, mean, sigma, alpha, spectrum, mixing, wave
):
    c, d = symbol.shape[0], symbol.ndim - 1
    if mixing is None:
        sigma = _vector((0.1,) * c if sigma is None else sigma, c, "sigma")
        if np.any(sigma < 0):
            raise ValueError("sigma must be non-negative.")
        strength = np.diag(sigma.astype(float) ** 2)
        if spectrum is None:
            alphas = _vector((1.0,) * c if alpha is None else alpha, c, "noise_alpha")
            spectra = tuple(_resolve_spectrum(a, None) for a in alphas)
        else:
            if alpha is not None or not isinstance(spectrum, (tuple, list)):
                raise ValueError(
                    "Specify either per-channel noise_alpha or noise_spectrum. "
                    "[structural] Each channel needs one unambiguous spectral "
                    "specification. See "
                    f"{_SCOPE_URL}"
                )
            if len(spectrum) != c:
                raise ValueError(f"noise_spectrum must contain {c} spectra.")
            spectra = tuple(_resolve_spectrum(1.0, s) for s in spectrum)
    else:
        if sigma is not None or alpha is not None or spectrum is None:
            raise ValueError(
                "noise_factor requires one noise_spectrum and excludes sigma and "
                "noise_alpha. [structural] A shared spectrum and mixing factor define "
                "covariance without a separate per-channel amplitude. See "
                f"{_SCOPE_URL}"
            )
        mixing = np.asarray(mixing)
        if (
            mixing.ndim != 2
            or mixing.shape[0] != c
            or mixing.shape[1] == 0
            or mixing.dtype.kind not in "iuf"
            or not np.isfinite(mixing).all()
        ):
            raise ValueError(
                f"noise_factor must be a finite real matrix with {c} rows."
            )
        mixing = mixing.astype(float)
        strength = mixing @ mixing.T
        spectra = (_resolve_spectrum(1.0, spectrum),) * c

    for i, s in enumerate(spectra):
        margin = d - 2 * (diffusivity[i] > 0)
        if strength[i, i] > 0 and s.decay_exponent <= margin:
            _warn_at_caller(
                f"Channel {i} has no positive continuum regularity margin. "
                "Use smoother noise for the pointwise reaction; a finite grid "
                "does not establish a continuum limit.",
                NoiseRegularityWarning,
            )
    q = np.stack([np.asarray(s(wave)[0], dtype=float) for s in spectra], axis=-1)
    if not np.isfinite(q).all() or np.any(q < 0):
        raise ValueError("noise_spectrum must have finite non-negative power.")
    power = q[..., :, None] * strength
    power[(0,) * d] *= np.outer(mean, mean)
    lam = np.moveaxis(np.asarray(symbol.real, dtype=float), 0, -1)
    rates = lam[..., :, None] + lam[..., None, :]
    t = np.where(power != 0, dt * rates, 0)
    integral = np.ones_like(t)
    with np.errstate(over="ignore", invalid="ignore"):
        np.divide(np.expm1(t), t, out=integral, where=t != 0)
        covariance = (power / dx**d) * (dt * integral)
    if not np.isfinite(covariance).all():
        raise ValueError("The convolution covariance must be finite.")
    rank_one = (
        np.all(lam == lam[..., :1], axis=-1)
        if c > 1 and mixing is not None and np.linalg.matrix_rank(mixing) == 1
        else False
    )
    return jnp.asarray(_eigenfactor(covariance, rank_one), dtype=symbol.real.dtype)


class StochasticReactionDiffusionSystem(eqx.Module):
    r"""Experimental periodic channels with diagonal diffusion and pointwise reaction.

    The drift in channel $c$ is $\nu_c\Delta u_c+a_cu_c+F_c(u)$. Additive
    forcing is applied via the exact joint linear stochastic convolution at
    the end of each deterministic ETDRK step. This does not imply a higher
    stochastic order or preserve non-negative concentrations.

    Args:
        num_spatial_dims (int): Number of spatial dimensions, from 1 to 3.
        domain_extent (float): Periodic side length.
        num_points (int): Number of points per axis.
        dt (float): Positive step size.
        diffusivity (array-like): Non-negative diffusion coefficient per channel.
        reaction (Callable): Pure JAX pointwise map on channel-first arrays, with the
            same input and output shape and dtype. Construct outside JAX transforms.
        first_order_coefficient (array-like or None): Per-channel linear coefficients,
            zero if omitted.
        order (int): Deterministic ETDRK order, from 1 to 4.
        dealiasing_fraction (float or None): Mask for the reaction only.
        sigma (array-like or None): Independent amplitude per channel (0.1 each).
        mean_noise (bool or array-like): Whether to force DC in each channel.
            A bool applies to all channels.
        noise_alpha (array-like or None): Matérn exponent per channel (1 each).
        noise_spectrum (Spectrum, sequence or None): Per-channel spectra, or one with
            noise_factor. Excludes noise_alpha.
        noise_factor (array-like or None): Real channel-by-driver matrix with one
            shared spectrum. Excludes sigma and noise_alpha. May be rank deficient.

    Restrictions
    Validated for dimensions one through three and ETDRK orders one through four. Supply
    one spectrum specification per independent channel or one shared spectrum for
    correlated forcing, without mixing the two covariance forms.
    """

    _deterministic: eqx.Module
    _stock: bool = eqx.field(static=True)
    _zero_noise: bool = eqx.field(static=True)
    _propagator: Array
    _factor: Array
    num_spatial_dims: int = eqx.field(static=True)
    num_points: int = eqx.field(static=True)
    num_channels: int = eqx.field(static=True)
    domain_extent: float = eqx.field(static=True)
    dt: float = eqx.field(static=True)
    dx: float = eqx.field(static=True)
    mean_noise: tuple[bool, ...] = eqx.field(static=True)

    def __init__(
        self,
        num_spatial_dims,
        domain_extent,
        num_points,
        dt,
        *,
        diffusivity,
        reaction,
        first_order_coefficient=None,
        order=2,
        dealiasing_fraction=0.5,
        sigma=None,
        mean_noise=False,
        noise_alpha=None,
        noise_spectrum=None,
        noise_factor=None,
    ):
        self._initialise(
            num_spatial_dims,
            domain_extent,
            num_points,
            dt,
            diffusivity,
            first_order_coefficient,
            reaction,
            order,
            dealiasing_fraction,
            sigma,
            mean_noise,
            noise_alpha,
            noise_spectrum,
            noise_factor,
        )

    def _initialise(
        self,
        d,
        length,
        n,
        dt,
        diffusivity,
        shift,
        reaction,
        order,
        fraction,
        sigma,
        mean,
        alpha,
        spectrum,
        mixing,
        stock=None,
        *,
        nonlinear=True,
    ):
        d, n, order = index(d), index(n), index(order)
        if not (1 <= d <= 3 and n >= 2 and 1 <= order <= 4):
            raise ValueError(
                "Expected 1–3 spatial dimensions, at least two points and order 1–4. "
                "[not yet validated] The reaction-system integrator covers dimensions "
                "one through three and ETDRK orders one through four. See "
                f"{_SCOPE_URL}"
            )
        if not (np.isfinite(length) and length > 0 and np.isfinite(dt) and dt > 0):
            raise ValueError("domain_extent and dt must be finite and positive.")
        if fraction is not None and not (np.isfinite(fraction) and 0 < fraction <= 1):
            raise ValueError("dealiasing_fraction must be in (0, 1] or None.")
        c = np.size(diffusivity)
        nu = _vector(diffusivity, c, "diffusivity")
        a = _vector((0,) * c if shift is None else shift, c, "first_order_coefficient")
        if c == 0 or np.any(nu < 0):
            raise ValueError(
                "diffusivity must contain one or more non-negative values."
            )
        if isinstance(mean, (bool, np.bool_)):
            mean = (mean,) * c
        mean = np.asarray(mean)
        if mean.shape != (c,) or mean.dtype.kind != "b":
            raise ValueError(f"mean_noise must be a bool or {c} booleans.")

        self.num_spatial_dims, self.num_points, self.num_channels = d, n, c
        self.domain_extent, self.dt, self.dx = (
            float(length),
            float(dt),
            float(length / n),
        )
        self.mean_noise = tuple(map(bool, mean))
        derivative = spectral.build_derivative_operator(d, length, n)
        laplace = spectral.build_laplace_operator(derivative)
        expand = (c,) + (1,) * d
        symbol = jnp.asarray(nu, dtype=laplace.real.dtype).reshape(expand) * laplace
        symbol = symbol + jnp.asarray(a, dtype=laplace.real.dtype).reshape(expand)
        if not np.isfinite(symbol).all():
            raise ValueError("The linear symbol must be finite.")
        if nonlinear:
            _warn_periodic_cutoff(symbol, fraction, n, length)
        self._propagator = jnp.exp(dt * symbol)
        if not np.isfinite(self._propagator).all():
            raise ValueError("The linear propagator must be finite.")
        self._factor = _noise_factor(
            symbol,
            nu,
            dt,
            self.dx,
            mean,
            sigma,
            alpha,
            spectrum,
            mixing,
            -laplace.real,
        )
        self._zero_noise = not np.any(np.asarray(self._factor))
        self._stock = stock is not None
        if stock is None:
            if not callable(reaction):
                raise ValueError("reaction must be a pure pointwise callable.")
            rhs = _SystemReaction(d, n, fraction, reaction)
            shape = (c,) + (n,) * d
            value = jax.eval_shape(
                reaction, jax.ShapeDtypeStruct(shape, laplace.real.dtype)
            )
            if (
                getattr(value, "shape", None) != shape
                or value.dtype != laplace.real.dtype
            ):
                raise ValueError("reaction must preserve the state shape and dtype.")
            stock = _ETDRK[order - 1](dt, symbol, rhs)
        self._deterministic = stock

    def _spec(self):
        return jax.ShapeDtypeStruct(self._propagator.shape, self._propagator.dtype)

    def _shape(self):
        return (self.num_channels,) + (self.num_points,) * self.num_spatial_dims

    def _check_state(self, state, *, fourier):
        shape = self._propagator.shape if fourier else self._shape()
        dtype = self._propagator.dtype if fourier else self._factor.dtype
        if (
            getattr(state, "shape", None) != shape
            or getattr(state, "dtype", None) != dtype
        ):
            raise ValueError(f"Expected state with shape {shape} and dtype {dtype}.")

    def sample_increment(self, key: PRNGKeyArray) -> Array:
        """Draw jointly sampled raw rFFT convolution coefficients."""
        if self._zero_noise:
            return jnp.zeros_like(self._propagator)
        white = jax.random.normal(key, self._shape(), dtype=self._factor.dtype)
        return jnp.einsum(
            "...ij,j...->i...",
            self._factor,
            fft(white, num_spatial_dims=self.num_spatial_dims),
        )

    def step_with_increment(self, u_hat: Array, increment: Array) -> Array:
        """Advance a raw rFFT state with a supplied convolution at step end."""
        self._check_state(u_hat, fourier=True)
        _validate_increment(increment, self._spec())
        return self._deterministic.step_fourier(u_hat) + increment

    def coarsen_increments(self, increments: Array) -> Array:
        """Combine consecutive kicks using each channel's linear propagator."""
        _validate_increment(increments, self._spec(), stacked=True)
        return _coarsen_additive(self._propagator, increments)

    def step_fourier(self, u_hat: Array, *, key: PRNGKeyArray) -> Array:
        """Advance a raw rFFT state by one keyed step."""
        if self._zero_noise:
            self._check_state(u_hat, fourier=True)
            return self._deterministic.step_fourier(u_hat)
        return self.step_with_increment(u_hat, self.sample_increment(key))

    def step(self, u: Array, *, key: PRNGKeyArray) -> Array:
        """Advance a channel-first real state by one keyed step."""
        self._check_state(u, fourier=False)
        if self._stock and self._zero_noise:
            return self._deterministic.step(u)
        d = self.num_spatial_dims
        u_hat = self.step_fourier(fft(u, num_spatial_dims=d), key=key)
        return ifft(u_hat, num_spatial_dims=d, num_points=self.num_points)

    __call__ = step


class StochasticGrayScott(StochasticReactionDiffusionSystem):
    """Experimental Gray–Scott preset with stock feed, kill and cubic drift.

    Uses diffusion alone in the symbol, preserving exponax's split and
    half-rule default. Additive forcing takes the system's channel options.
    """

    def __init__(
        self,
        num_spatial_dims,
        domain_extent,
        num_points,
        dt,
        *,
        diffusivity_1=2e-5,
        diffusivity_2=1e-5,
        feed_rate=0.04,
        kill_rate=0.06,
        order=2,
        dealiasing_fraction=0.5,
        sigma=None,
        mean_noise=False,
        noise_alpha=None,
        noise_spectrum=None,
        noise_factor=None,
    ):
        if not np.isfinite([feed_rate, kill_rate]).all():
            raise ValueError("feed_rate and kill_rate must be finite.")
        stock = GrayScott(
            num_spatial_dims,
            domain_extent,
            num_points,
            dt,
            diffusivity_1=diffusivity_1,
            diffusivity_2=diffusivity_2,
            feed_rate=feed_rate,
            kill_rate=kill_rate,
            order=order,
            dealiasing_fraction=dealiasing_fraction,
        )
        self._initialise(
            num_spatial_dims,
            domain_extent,
            num_points,
            dt,
            (diffusivity_1, diffusivity_2),
            None,
            None,
            order,
            dealiasing_fraction,
            sigma,
            mean_noise,
            noise_alpha,
            noise_spectrum,
            noise_factor,
            stock,
        )


class StochasticFisherKPP(StochasticReactionDiffusionSystem):
    """Experimental Fisher–KPP preset with stock linear growth and saturation.

    The symbol includes the linear reactivity and the quadratic drift keeps
    exponax's two-thirds default. Pass length-one independent noise inputs.
    """

    def __init__(
        self,
        num_spatial_dims,
        domain_extent,
        num_points,
        dt,
        *,
        diffusivity=0.01,
        reactivity=1.0,
        order=2,
        dealiasing_fraction=2 / 3,
        sigma=None,
        mean_noise=False,
        noise_alpha=None,
        noise_spectrum=None,
        noise_factor=None,
    ):
        stock = FisherKPP(
            num_spatial_dims,
            domain_extent,
            num_points,
            dt,
            diffusivity=diffusivity,
            reactivity=reactivity,
            order=order,
            dealiasing_fraction=dealiasing_fraction,
        )
        self._initialise(
            num_spatial_dims,
            domain_extent,
            num_points,
            dt,
            (diffusivity,),
            (reactivity,),
            None,
            order,
            dealiasing_fraction,
            sigma,
            mean_noise,
            noise_alpha,
            noise_spectrum,
            noise_factor,
            stock,
            nonlinear=reactivity != 0,
        )


class StochasticBrusselator(StochasticReactionDiffusionSystem):
    r"""Experimental periodic Brusselator with additive forcing.

    The symbol contains only the two diffusion terms. The local reaction is
    $(a-(b+1)u+u^2v, bu-u^2v)$ with finite positive $a$ and $b$.
    Additive forcing does not preserve nonnegative concentrations.
    Noise arguments follow the multi-field system.
    """

    def __init__(
        self,
        num_spatial_dims,
        domain_extent,
        num_points,
        dt,
        *,
        diffusivity_1,
        diffusivity_2,
        a,
        b,
        order=2,
        dealiasing_fraction=0.5,
        sigma=None,
        mean_noise=False,
        noise_alpha=None,
        noise_spectrum=None,
        noise_factor=None,
    ):
        for name, value in (("a", a), ("b", b)):
            scalar = np.asarray(value)
            if (
                scalar.ndim != 0
                or scalar.dtype.kind not in "iuf"
                or not np.isfinite(scalar)
                or scalar <= 0
            ):
                raise ValueError(f"{name} must be a finite positive scalar.")
        a, b = float(a), float(b)

        def reaction(state):
            u, v = state
            cubic = u**2 * v
            return jnp.stack((a - (b + 1) * u + cubic, b * u - cubic))

        super().__init__(
            num_spatial_dims,
            domain_extent,
            num_points,
            dt,
            diffusivity=(diffusivity_1, diffusivity_2),
            reaction=reaction,
            order=order,
            dealiasing_fraction=dealiasing_fraction,
            sigma=sigma,
            mean_noise=mean_noise,
            noise_alpha=noise_alpha,
            noise_spectrum=noise_spectrum,
            noise_factor=noise_factor,
        )


class StochasticRealGinzburgLandau(StochasticReactionDiffusionSystem):
    r"""Experimental real-coefficient Ginzburg–Landau amplitude preset.

    Channels are $(\operatorname{Re} A,\operatorname{Im} A)$. Both use the
    symbol $\mu-D|k|^2$ and the reaction is $-g|A|^2 A$. The default
    `diffusivity=4` is $D$ and `g=3` follows the $-u^3$ Swift–Hohenberg
    convention. Use `g=0` for the linear control.

    Noise arguments follow the multi-field system. For circular forcing
    use a common spectrum and a scaled identity as `noise_factor`, with
    both mean switches equal. The complex rate is twice the rate in
    either real channel.

    In one and two dimensions, `wick_variance=c` subtracts $2cA$
    from $|A|^2A$ by moving $2gcA$ into the linear generator. Under
    circular forcing use $c=\mathbb E|A|^2$. The default is `None`.

    Restrictions
    The cubic must saturate or be absent. The diagonal kernel supports
    periodic grids in dimensions 1–3 and ETDRK orders 1–4. The
    Swift–Hohenberg reduction documented here is one-dimensional. The
    anisotropic two-dimensional roll operator needs a coupled symbol.
    """

    def __init__(
        self,
        num_spatial_dims,
        domain_extent,
        num_points,
        dt,
        *,
        mu=0.0,
        diffusivity=4.0,
        g=3.0,
        order=2,
        dealiasing_fraction=0.5,
        sigma=None,
        mean_noise=False,
        noise_alpha=None,
        noise_spectrum=None,
        noise_factor=None,
        wick_variance=None,
    ):
        wick_variance = _validate_wick_variance(wick_variance, num_spatial_dims)
        cubic = np.asarray(g)
        if cubic.ndim != 0 or cubic.dtype.kind not in "iuf" or not np.isfinite(cubic):
            raise ValueError("g must be a finite real scalar.")
        if cubic < 0:
            raise ValueError(
                "g must be non-negative. [reaction-specific] The amplitude preset "
                "uses cubic saturation or its linear limit. See "
                f"{_SCOPE_URL}"
            )
        g = float(cubic)
        if wick_variance:
            mu = mu + 2 * g * wick_variance

        def reaction(state):
            real, imag = state
            return (-g * (real**2 + imag**2)) * state

        self._initialise(
            num_spatial_dims,
            domain_extent,
            num_points,
            dt,
            (diffusivity, diffusivity),
            (mu, mu),
            reaction,
            order,
            dealiasing_fraction,
            sigma,
            mean_noise,
            noise_alpha,
            noise_spectrum,
            noise_factor,
            nonlinear=g != 0,
        )
