"""Scalar Exponax ETDRK stages with complex-symbol weights.

Stage updates and real contour weights adapted from Exponax 0.2.1.

MIT License

Copyright (c) 2024 Felix Koehler

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from collections.abc import Callable
from math import factorial

import equinox as eqx
import jax
import jax.numpy as jnp
from exponax.etdrk import ETDRK0, ETDRK1, ETDRK2, ETDRK3, ETDRK4
from jaxtyping import Array

_STOCK = (ETDRK0, ETDRK1, ETDRK2, ETDRK3, ETDRK4)


def _phis(z: Array) -> tuple[Array, Array, Array]:
    """Evaluate phi1–phi3, including finite inactive branches at zero."""
    z = jnp.asarray(z, dtype=jnp.result_type(z, 1.0))
    small = jnp.abs(z) <= 1
    series_arg = jnp.where(small, z, 0)
    closed_arg = jnp.where(small, 1, z)
    first = jnp.expm1(closed_arg) / closed_arg
    second = (first - 1) / closed_arg
    third = (second - 0.5) / closed_arg

    def series(order):
        value = 1 / factorial(20 + order)
        for degree in range(19, -1, -1):
            value = value * series_arg + 1 / factorial(degree + order)
        return value

    return tuple(
        jnp.where(small, series(order), closed)
        for order, closed in enumerate((first, second, third), start=1)
    )


def _contour_weights(order, z, dt, points, radius):
    """Retain the arithmetic and summation order of the stock real weights."""
    roots = jnp.exp(2j * jnp.pi * (jnp.arange(1, points + 1) - 0.5) / points)

    def evaluate(root):
        lr = radius * root + z
        exp_lr = jnp.exp(lr)
        if order == 1:
            return (((exp_lr - 1) / lr).real,)
        if order == 2:
            return ((exp_lr - 1) / lr).real, ((exp_lr - 1 - lr) / lr**2).real
        half = ((jnp.exp(lr / 2) - 1) / lr).real
        first = ((-4 - lr + exp_lr * (4 - 3 * lr + lr**2)) / lr**3).real
        last = ((-4 - 3 * lr - lr**2 + exp_lr * (4 - lr)) / lr**3).real
        if order == 3:
            full = ((exp_lr - 1) / lr).real
            middle = ((4.0 * (2.0 + lr + exp_lr * (-2 + lr))) / lr**3).real
            return half, full, first, middle, last
        middle = ((2 + lr + exp_lr * (-2 + lr)) / lr**3).real
        return half, first, middle, last

    def accumulate(total, root):
        return tuple(a + b for a, b in zip(total, evaluate(root), strict=True)), None

    zeros = (jnp.zeros_like(z.real),) * (1, 2, 5, 4)[order - 1]
    means, _ = jax.lax.scan(accumulate, zeros, roots)
    return tuple(dt * (value / points) for value in means)


def _complex_weights(order, z, dt):
    first, second, third = _phis(z)
    if order == 1:
        return (dt * first,)
    if order == 2:
        return dt * first, dt * second
    half = _phis(z / 2)[0] / 2
    weight_first = first - 3 * second + 4 * third
    weight_middle = second - 2 * third
    weight_last = 4 * third - second
    if order == 3:
        return tuple(
            dt * value
            for value in (half, first, weight_first, 4 * weight_middle, weight_last)
        )
    return tuple(
        dt * value for value in (half, weight_first, weight_middle, weight_last)
    )


class _ComplexETDRK(eqx.Module):
    _order: int = eqx.field(static=True)
    _nonlinear: Callable[[Array], Array]
    _exp: Array
    _half_exp: Array | None
    _real: Array
    _weights: tuple[Array, ...]

    def __init__(
        self, order, dt, linear, nonlinear, *, num_circle_points, circle_radius
    ):
        self._order = order
        self._nonlinear = nonlinear
        z = linear * dt
        self._exp = jnp.exp(z)
        self._half_exp = jnp.exp(0.5 * dt * linear) if order >= 3 else None
        self._real = linear.imag == 0
        # A nonreal operand can sit exactly opposite a contour node. Mask it
        # before computing any stock ratios, even in the unused branch.
        stock = _contour_weights(
            order, jnp.where(self._real, z, 0), dt, num_circle_points, circle_radius
        )
        corrected = _complex_weights(order, jnp.where(self._real, 0, z), dt)
        self._weights = tuple(
            jnp.where(self._real, real, complex_)
            for real, complex_ in zip(stock, corrected, strict=True)
        )

    def _multiply(self, weight, value):
        return jnp.where(self._real, weight.real * value, weight * value)

    def step_fourier(self, state):
        nonlinear, multiply = self._nonlinear, self._multiply
        initial = nonlinear(state)
        propagated = self._exp * state
        if self._order <= 2:
            early = propagated + multiply(self._weights[0], initial)
            if self._order == 1:
                return early
            return early + multiply(self._weights[1], nonlinear(early) - initial)

        half_weight = self._weights[0]
        half = self._half_exp * state
        early = half + multiply(half_weight, initial)
        middle = nonlinear(early)
        if self._order == 3:
            full_weight, w0, wm, w1 = self._weights[1:]
            end = propagated + multiply(full_weight, 2 * middle - initial)
            return (
                propagated
                + multiply(w0, initial)
                + multiply(wm, middle)
                + multiply(w1, nonlinear(end))
            )

        w0, wm, w1 = self._weights[1:]
        midpoint = half + multiply(half_weight, middle)
        second_middle = nonlinear(midpoint)
        end = self._half_exp * early + multiply(
            half_weight, 2 * second_middle - initial
        )
        return (
            propagated
            + multiply(w0, initial)
            + multiply(wm * 2, middle + second_middle)
            + multiply(w1, nonlinear(end))
        )


def _make_etdrk(
    order, dt, linear, nonlinear, *, num_circle_points=16, circle_radius=1.0
):
    """Use the stock object on real spectra and the corrected scalar path otherwise."""
    if order == 0:
        return ETDRK0(dt, linear)
    if order not in (1, 2, 3, 4):
        raise ValueError(f"Expected ETDRK order 0–4, got {order}.")
    settings = dict(num_circle_points=num_circle_points, circle_radius=circle_radius)
    if not jnp.iscomplexobj(linear) or (
        not isinstance(linear, jax.core.Tracer) and not bool(jnp.any(linear.imag != 0))
    ):
        return _STOCK[order](dt, linear, nonlinear, **settings)
    return _ComplexETDRK(order, dt, linear, nonlinear, **settings)
