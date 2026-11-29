"""Public solver factories and independent Fourier symbols for the contracts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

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
    extent: float = 1.0
    second_order_scale: float = -DIFFUSIVITY
    fourth_order_scale: float = 0.0
    advection_speed: float = 0.0

    def linear_symbol(self, n, extent):
        k = 2 * np.pi * np.fft.rfftfreq(n, d=extent / n)
        symbol = (
            self.linear_growth
            + self.second_order_scale * k**2
            - self.fourth_order_scale * k**4
        )
        if self.advection_speed:
            return symbol - 1j * self.advection_speed * k
        return symbol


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

KS_EXTENT = 2 * np.pi
KS_SECOND, KS_FOURTH = 0.08, 0.05


def _ks_pair(stochastic, drift, scale_name):
    options = {
        scale_name: 0.6,
        "second_order_scale": KS_SECOND,
        "fourth_order_scale": KS_FOURTH,
    }

    def model(n, h, *, extent=KS_EXTENT, **params):
        return stochastic(1, extent, n, h, **options, **params)

    def reference(n, h, order, extent=KS_EXTENT):
        return drift(1, extent, n, h, **options, order=order)

    return model, reference


KS_HEIGHT = Equation(
    "KS-height",
    *_ks_pair(
        spde.StochasticKuramotoSivashinsky,
        ex.stepper.KuramotoSivashinsky,
        "gradient_norm_scale",
    ),
    (1, 2, 3, 4),
    extent=KS_EXTENT,
    second_order_scale=KS_SECOND,
    fourth_order_scale=KS_FOURTH,
)
KS_CONSERVATIVE = Equation(
    "KS-conservative",
    *_ks_pair(
        spde.StochasticKuramotoSivashinskyConservative,
        ex.stepper.KuramotoSivashinskyConservative,
        "convection_scale",
    ),
    (1, 2, 3, 4),
    extent=KS_EXTENT,
    second_order_scale=KS_SECOND,
    fourth_order_scale=KS_FOURTH,
)


def _advection_diffusion(n, h, *, extent=1.0, **params):
    return spde.StochasticAdvectionDiffusion(
        1,
        extent,
        n,
        h,
        velocity=0.7,
        diffusivity=DIFFUSIVITY,
        **params,
    )


def _advection_diffusion_drift(n, h, order, extent=1.0):
    return ex.stepper.AdvectionDiffusion(
        1,
        extent,
        n,
        h,
        velocity=0.7,
        diffusivity=DIFFUSIVITY,
    )


ADVECTION_DIFFUSION = Equation(
    "AdvectionDiffusion",
    _advection_diffusion,
    _advection_diffusion_drift,
    (0,),
    advection_speed=0.7,
)
POWER_CASES = (ALLEN_CAHN, DIFFUSION, BURGERS, KS_HEIGHT, KS_CONSERVATIVE)


def _cahn_hilliard(n, h, *, extent=2 * np.pi, **params):
    return spde.StochasticCahnHilliard(
        1, extent, n, h, diffusivity=0.2, gamma=0.025, **params
    )


def _cahn_hilliard_drift(n, h, order, extent=2 * np.pi):
    return ex.stepper.reaction.CahnHilliard(
        1, extent, n, h, diffusivity=0.2, gamma=0.025, order=order
    )


CAHN_HILLIARD = Equation(
    "Cahn–Hilliard",
    _cahn_hilliard,
    _cahn_hilliard_drift,
    (1, 2, 3, 4),
    linear_growth=0.0,
    extent=2 * np.pi,
    second_order_scale=0.2,
    fourth_order_scale=0.005000000000000001,
)


def _swift_hohenberg(n, h, *, extent=2 * np.pi, **params):
    return spde.StochasticSwiftHohenberg(
        1, extent, n, h, reactivity=0.7, critical_number=1.0, **params
    )


def _swift_hohenberg_drift(n, h, order, extent=2 * np.pi):
    return ex.stepper.reaction.SwiftHohenberg(
        1, extent, n, h, reactivity=0.7, critical_number=1.0, order=order
    )


SWIFT_HOHENBERG = Equation(
    "Swift–Hohenberg",
    _swift_hohenberg,
    _swift_hohenberg_drift,
    (1, 2, 3, 4),
    linear_growth=-0.30000000000000004,
    extent=2 * np.pi,
    second_order_scale=2.0,
    fourth_order_scale=1.0,
)

REGISTRY = (*POWER_CASES, ADVECTION_DIFFUSION, CAHN_HILLIARD, SWIFT_HOHENBERG)
SPLIT_TRANSFORMS = tuple(
    replace(
        ALLEN_CAHN,
        name=scheme,
        linear_growth=0.0,
        stepper=partial(ALLEN_CAHN.stepper, scheme=scheme),
    )
    for scheme in ("lie", "strang")
)


def initial(n):
    return (0.25 + 0.2 * jnp.sin(2 * jnp.pi * jnp.arange(n) / n))[None, :]


def chunks(run, paths, seed):
    keys = jax.random.split(jax.random.key(seed), paths // BATCH)
    return np.concatenate([np.asarray(run(key)) for key in keys])
