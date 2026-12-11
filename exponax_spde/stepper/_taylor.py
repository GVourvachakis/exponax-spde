"""Experimental stochastic Taylor correction to the periodic ETDRK drift."""

import equinox as eqx
import jax
import jax.numpy as jnp
from exponax import spectral
from exponax.nonlin_fun import BaseNonlinearFun

from .._increments import _validate_increment
from ._base import _BaseStochasticStepper
from ._joint_noise import (
    _coarsen_wiener,
    _ou_weights,
    _projected_point_rate,
    _sample_wiener,
    _wiener_amplitude,
    _WienerTriple,
)


def _validate_taylor(order, noise_symmetry):
    if order not in (2, 3, 4):
        raise ValueError(
            "etdrk_taylor requires order=2, 3 or 4. An order-one drift retains a "
            "first-order deterministic error. [mathematical] A first-order "
            "deterministic drift would still limit the combined order. See "
            "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
        )
    if noise_symmetry is not None:
        raise ValueError(
            "etdrk_taylor requires noise_symmetry=None. [not yet validated] The "
            "Taylor covariance and trace corrections are validated only without "
            "reflection. See "
            "https://gvourvachakis.github.io/exponax-spde/dev/capabilities/#supported-combinations-and-why"
        )


class _TaylorCorrection(eqx.Module):
    nonlinear: BaseNonlinearFun
    amplitude: jax.Array
    point_rate: jax.Array
    half_propagator: jax.Array
    regression: tuple[jax.Array, jax.Array, jax.Array]
    gradient: jax.Array | None


class _TaylorStepper(_BaseStochasticStepper):
    """Restrictions

    Taylor corrections need ETDRK2–4 and have not been validated with reflection.
    """

    scheme: str = eqx.field(static=True)
    _taylor: _TaylorCorrection | None

    def _set_taylor_scheme(self, scheme, order, noise_symmetry):
        if scheme not in ("etdrk", "etdrk_taylor"):
            raise ValueError("scheme must be 'etdrk' or 'etdrk_taylor'.")
        if scheme == "etdrk_taylor":
            _validate_taylor(order, noise_symmetry)
        self.scheme = scheme

    def _prepare_taylor(self):
        self._taylor = None
        if self.scheme == "etdrk_taylor":
            d, n, h = self.num_spatial_dims, self.num_points, self.dt
            derivative = spectral.build_derivative_operator(d, self.domain_extent, n)
            nonlinear = self._build_nonlinear_fun(derivative)
            amplitude = _wiener_amplitude(self, derivative)
            gradient = None
            if self._gradient_noise:
                wavenumbers, mask = self._gradient_weights(derivative, n)
                gradient = 1j * wavenumbers * mask
            self._taylor = _TaylorCorrection(
                nonlinear,
                amplitude,
                _projected_point_rate(amplitude, nonlinear, d, n),
                jnp.exp((h / 2) * self._linear_symbol),
                _ou_weights(h * self._linear_symbol),
                gradient,
            )

    def _increment_signature(self):
        leaf = super()._increment_signature()
        if self._taylor is None:
            return leaf
        return _WienerTriple(leaf, leaf, leaf)

    def sample_increment(self, key):
        """Draw the scheme's array or joint Wiener and OU increment."""
        if self._taylor is None:
            return super().sample_increment(key)

        _, taylor_key = jax.random.split(key)
        increment = _sample_wiener(
            taylor_key,
            self.num_spatial_dims,
            self.num_points,
            self.dt,
            self._taylor.amplitude,
            self._taylor.regression,
        )
        gradient = self._taylor.gradient
        if gradient is not None:
            return jax.tree.map(lambda value: gradient * value, increment)
        return increment

    def coarsen_increments(self, increments):
        """Coarsen the fine increments along each leaf's time axis."""
        if self._taylor is None:
            return super().coarsen_increments(increments)

        _validate_increment(increments, self._increment_signature(), stacked=True)
        return _coarsen_wiener(increments, self.dt, self._propagator)

    def _taylor_trace(self, nonlinear, u_hat, point_rate):
        # The stationary covariance kills the quadratic convection trace.
        return 0

    def step_with_increment(self, u_hat, increment):
        """Advance with the deterministic drift and the supplied stochastic terms."""
        taylor = self._taylor
        if taylor is None:
            return super().step_with_increment(u_hat, increment)

        _validate_increment(increment, self._increment_signature())
        _, tangent = jax.jvp(taylor.nonlinear, (u_hat,), (increment.time_integral,))
        trace = self._taylor_trace(taylor.nonlinear, u_hat, taylor.point_rate)
        correction = taylor.half_propagator * (tangent + (self.dt**2 / 4) * trace)
        return self._drift_step(u_hat) + increment.convolution + correction
