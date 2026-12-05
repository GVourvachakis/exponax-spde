from collections.abc import Sequence

import jax.numpy as jnp
from exponax.nonlin_fun import BaseNonlinearFun
from jaxtyping import Array, Complex


class TamedPolynomialNonlinearFun(BaseNonlinearFun):
    r"""Evaluate a polynomial with optional Hutzenthaler–Jentzen taming.

    The nonlinearity evaluates $p(u)=\sum_i c_i u^i$ on the pre-dealiased
    physical field. When taming is enabled, it applies
    $p(u)/(1+h|p(u)|)$ and returns the post-dealiased Fourier transform.
    The Allen–Cahn cubic uses coefficients [0, 0, 0, −λ].

    Args:
        num_spatial_dims: Number of spatial dimensions.
        num_points: Grid points per spatial axis.
        dealiasing_fraction: Fraction of modes retained by the nonlinear evaluation.
        coefficients: Polynomial coefficients in ascending order of power.
        dt: Time step used in the taming denominator.
        use_taming: Whether to tame the evaluated polynomial.
    """

    coefficients: Sequence[float]
    dt: float
    use_taming: bool

    def __init__(
        self,
        num_spatial_dims: int,
        num_points: int,
        *,
        dealiasing_fraction: float,
        coefficients: Sequence[float],
        dt: float,
        use_taming: bool = True,
    ):
        super().__init__(
            num_spatial_dims,
            num_points,
            dealiasing_fraction=dealiasing_fraction,
        )
        # keep python sequence for serialisation; convert to jnp array on use
        self.coefficients = tuple(float(c) for c in coefficients)
        self.dt = float(dt)
        self.use_taming = bool(use_taming)

    def __call__(
        self,
        u_hat: Complex[Array, "C ... (N//2)+1"],
    ) -> Complex[Array, "C ... (N//2)+1"]:
        # pre-dealias + to physical
        # physical-space real array (shape (C, ... , *spatial))
        u = self.ifft(u_hat)

        # evaluate polynomial p(u) = sum coeffs[i] * u**i
        # start with c0 (constant)
        nonlin = jnp.zeros_like(u)
        # compute powers progressively to keep cost smaller than repeated ** calls
        u_power = jnp.ones_like(u)  # u**0
        for c in self.coefficients:
            if c != 0.0:
                nonlin = nonlin + c * u_power
            u_power = u_power * u  # increment power for next iteration

        # apply taming if requested: N_tamed = N / (1 + dt * |N|)
        if self.use_taming:
            denom = 1.0 + self.dt * jnp.abs(nonlin)
            nonlin = nonlin / denom

        # forward transform and post-dealias
        return self.fft(nonlin)


class _NormTamedPolynomialNonlinearFun(TamedPolynomialNonlinearFun):
    """Rescale the post-dealiased drift by its physical grid norm."""

    cell_volume: float
    weights: Array

    def __init__(self, *args, cell_volume, **kwargs):
        super().__init__(*args, use_taming=False, **kwargs)
        self.cell_volume = cell_volume
        n = self.num_points
        weights = jnp.full(n // 2 + 1, 2).at[0].set(1)
        self.weights = weights if n % 2 else weights.at[-1].set(1)

    def __call__(self, u_hat):
        projected = super().__call__(u_hat)
        # Parseval for an unnormalised RFFT has one inverse grid-size factor.
        power = projected.real**2 + projected.imag**2
        scale = self.cell_volume / self.num_points**self.num_spatial_dims
        square = scale * jnp.sum(self.weights * power)
        # Avoid the singular derivative of sqrt at zero drift.
        norm = jnp.where(square == 0, 0, jnp.sqrt(jnp.where(square == 0, 1, square)))
        return projected / (1 + self.dt * norm)
