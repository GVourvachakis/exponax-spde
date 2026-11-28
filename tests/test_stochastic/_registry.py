"""Public solver factories and independent Fourier symbols for the contracts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np

import exponax_spde as spde

DIFFUSIVITY = 0.05
BATCH = 64


@dataclass(frozen=True)
class Equation:
    name: str
    stepper: Callable
    drift: Callable
    orders: tuple[int, ...]
    linear_growth: float = 0.0

    def linear_symbol(self, n, extent):
        k = 2 * np.pi * np.fft.rfftfreq(n, d=extent / n)
        return self.linear_growth - DIFFUSIVITY * k**2


def _allen_cahn(n, h, *, extent=1.0, **params):
    return spde.StochasticAllenCahn(
        1,
        extent,
        n,
        h,
        diffusivity=DIFFUSIVITY,
        lambda_=1,
        use_taming=False,
        **params,
    )


def _allen_cahn_drift(n, h, order, extent=1.0):
    return ex.stepper.reaction.AllenCahn(
        1,
        extent,
        n,
        h,
        diffusivity=DIFFUSIVITY,
        first_order_coefficient=1,
        third_order_coefficient=-1,
        dealiasing_fraction=2 / 3,
        order=order,
    )


def _diffusion(n, h, *, extent=1.0, **params):
    return spde.StochasticDiffusion(1, extent, n, h, diffusivity=DIFFUSIVITY, **params)


def _diffusion_drift(n, h, order, extent=1.0):
    return ex.stepper.Diffusion(1, extent, n, h, diffusivity=DIFFUSIVITY)


def _burgers(n, h, *, extent=1.0, conservative=True, **params):
    return spde.StochasticBurgers(
        1,
        extent,
        n,
        h,
        diffusivity=DIFFUSIVITY,
        convection_scale=0.8,
        conservative=conservative,
        **params,
    )


def _burgers_drift(n, h, order, extent=1.0):
    return ex.stepper.Burgers(
        1,
        extent,
        n,
        h,
        diffusivity=DIFFUSIVITY,
        convection_scale=0.8,
        conservative=True,
        order=order,
    )


ALLEN_CAHN = Equation("Allen–Cahn", _allen_cahn, _allen_cahn_drift, (1, 2, 3, 4), 1.0)
DIFFUSION = Equation("Diffusion", _diffusion, _diffusion_drift, (0,))
BURGERS = Equation("Burgers", _burgers, _burgers_drift, (1, 2, 3, 4))
REGISTRY = (ALLEN_CAHN, DIFFUSION, BURGERS)


def initial(n):
    return (0.25 + 0.2 * jnp.sin(2 * jnp.pi * jnp.arange(n) / n))[None, :]


def chunks(run, paths, seed):
    keys = jax.random.split(jax.random.key(seed), paths // BATCH)
    return np.concatenate([np.asarray(run(key)) for key in keys])
