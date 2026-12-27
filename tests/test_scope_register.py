"""Every registered guard must preserve its reason, kind and documentation link."""

from functools import partial
from pathlib import Path
from types import SimpleNamespace

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import exponax_spde as spde
from exponax_spde import bounded, wrap_additive
from exponax_spde._adaptive import _output_ticks, _validate_stepper
from exponax_spde._diagnostics import _validate_richardson_pair
from exponax_spde._mlmc import _allocation, _Pilot
from exponax_spde._scope import _SCOPE_URL
from exponax_spde.noise import Conservative, Matern, Modes
from validation.scope_register import SCOPE_REGISTER

GEOMETRY = (1, 2 * np.pi, 8, 0.01)


def ac(**options):
    return spde.StochasticAllenCahn(*GEOMETRY, **options)


def rd(**options):
    return spde.StochasticReactionDiffusion(
        *GEOMETRY, **({"reaction": jnp.sin} | options)
    )


def lie(**options):
    return rd(
        **(
            dict(
                scheme="lie",
                reaction=None,
                reaction_flow=lambda x, t: x * jnp.exp(-t),
                first_order_coefficient=0,
                dealiasing_fraction=None,
            )
            | options
        )
    )


def richardson(**options):
    protocol = dict.fromkeys(
        ("sample_increment", "step_with_increment", "coarsen_increments"),
        lambda: None,
    )
    _validate_richardson_pair(
        SimpleNamespace(**(protocol | {"dt": 0.02} | options)),
        SimpleNamespace(**protocol, dt=0.01, num_points=8, noise_spectrum=Matern(1)),
    )


def wrapper(**options):
    return wrap_additive(
        ex.stepper.generic.GeneralLinearStepper(*GEOMETRY, **options),
        sigma=0,
        mean_noise=True,
    )


def wrapper_channels():
    # The stock constructor always creates a scalar. Exercise its metadata guard.
    stock = ex.stepper.generic.GeneralLinearStepper(*GEOMETRY)
    object.__setattr__(stock, "num_channels", 2)
    return wrap_additive(stock, sigma=0, mean_noise=True)


def mlmc_budget(**options):
    return spde.mlmc(
        lambda h: spde.StochasticDiffusion(*GEOMETRY[:3], h),
        lambda key: jnp.ones((1, 8)),
        jnp.mean,
        t_final=1.0,
        h0=1.0,
        key=jax.random.key(42),
        pilot_paths=2,
        batch=2,
        **({"target_rmse": 0.1} | options),
    )


def forbidden_complex_multiplicative(monkeypatch):
    # The generic guard is present even though no stock public constructor exposes
    # a complex-symbol, multiplicative combination.
    monkeypatch.setattr(spde.StochasticAllenCahn, "_complex_symbol", True)
    return ac(noise_type="multiplicative")


def light_step(d, order):
    stepper = spde.StochasticOregonator(d, *GEOMETRY[1:], order=order)
    return stepper.step_with_light(
        jnp.ones((2,) + (8,) * d),
        jnp.ones((8,) * d),
        key=jax.random.key(42),
    )


PROBES = {
    "isotropic-diffusion": partial(
        spde.StochasticDiffusion, 2, *GEOMETRY[1:], diffusivity=(0.2, 0.3)
    ),
    "mlmc-variance-range": partial(mlmc_budget, target_rmse=1e-200),
    "ewp-trace": partial(ac, ewp_trace="exact"),
    "norm-taming": partial(ac, taming="norm", order=2),
    "taylor-noise": partial(
        ac, scheme="etdrk_taylor", order=2, noise_type="multiplicative"
    ),
    "ac-higher-noise": partial(ac, scheme="ewp"),
    "ac-higher-parity": partial(
        ac, scheme="ewp", noise_type="multiplicative", noise_symmetry="even"
    ),
    "ac-higher-order": partial(
        ac, scheme="erkm15", noise_type="multiplicative", order=2
    ),
    "ac-split-noise": partial(ac, scheme="strang", noise_type="multiplicative"),
    "ac-split-order": partial(ac, scheme="strang", order=2),
    "ac-split-taming": partial(ac, scheme="lie", use_taming=True),
    "milstein-static": lambda: jax.eval_shape(
        lambda a: ac(noise_spectrum=Matern(a), use_milstein=True).dt, 1.0
    ),
    "milstein-trace": partial(ac, noise_alpha=0.5, use_milstein=True),
    "rd-higher-noise": partial(rd, scheme="ewp_ou", noise_type="multiplicative"),
    "rd-milstein-static": lambda: jax.eval_shape(
        lambda a: (
            rd(
                noise_spectrum=Matern(a), use_milstein=True, noise_type="multiplicative"
            ).dt
        ),
        1.0,
    ),
    "rd-milstein-trace": partial(
        rd, noise_alpha=0.5, use_milstein=True, noise_type="multiplicative"
    ),
    "rd-ewp-order": partial(rd, scheme="ewp", order=2),
    "rd-geometry": partial(rd, boundary="neumann"),
    "rd-lie-order": partial(lie, order=2),
    "rd-lie-dimension": lambda: spde.StochasticReactionDiffusion(
        3,
        *GEOMETRY[1:],
        scheme="lie",
        reaction_flow=lambda x, t: x,
        first_order_coefficient=0,
        dealiasing_fraction=None,
    ),
    "rd-lie-flow": partial(lie, reaction_flow=None),
    "rd-lie-symbol": partial(lie, first_order_coefficient=-1),
    "rd-lie-mask": partial(lie, dealiasing_fraction=0.5),
    "rd-flow-only": partial(rd, reaction_flow=lambda x, t: x),
    "reflection-multiplicative": partial(
        ac, noise_symmetry="even", noise_type="multiplicative"
    ),
    "directional-reflection": partial(
        ac, noise_symmetry="even", noise_spectrum=Modes([(1,)], reflect=False)
    ),
    "reflection-parity": lambda: spde.StochasticAdvectionDiffusion(
        *GEOMETRY, noise_symmetry="even"
    ),
    "unkeyed-step": lambda: ac().step(jnp.ones((1, 8))),
    "taylor-order": partial(ac, scheme="etdrk_taylor", order=1),
    "taylor-reflection": partial(
        ac, scheme="etdrk_taylor", order=2, noise_symmetry="even"
    ),
    "burgers-dimension": partial(spde.StochasticBurgers, 2, *GEOMETRY[1:]),
    "kdv-dimension": partial(spde.StochasticKortewegDeVries, 2, *GEOMETRY[1:]),
    "bbm-dimension": partial(spde.StochasticBenjaminBonaMahony, 2, *GEOMETRY[1:]),
    "ostrovsky-dimension": partial(spde.StochasticOstrovsky, 2, *GEOMETRY[1:]),
    "wave-dimension": partial(spde.StochasticWave, 2, *GEOMETRY[1:]),
    "vector-dimension": partial(spde.StochasticVectorBurgers, *GEOMETRY),
    "ks-height-dimension": partial(
        spde.StochasticKuramotoSivashinsky, 4, *GEOMETRY[1:]
    ),
    "ks-conservative-dimension": partial(
        spde.StochasticKuramotoSivashinskyConservative, 2, *GEOMETRY[1:]
    ),
    "ch-dimension": partial(spde.StochasticCahnHilliard, 4, *GEOMETRY[1:]),
    "sh-dimension": partial(spde.StochasticSwiftHohenberg, 4, *GEOMETRY[1:]),
    "sh-odd": partial(spde.StochasticSwiftHohenberg, *GEOMETRY, noise_symmetry="odd"),
    "convection-dimension": partial(spde.StochasticRayleighBenard, *GEOMETRY),
    "convection-spectrum": partial(
        spde.StochasticRayleighBenard, 2, *GEOMETRY[1:], noise_spectrum=Matern(1)
    ),
    "convection-mode": partial(
        spde.StochasticRayleighBenard, 2, *GEOMETRY[1:], noise_spectrum=Modes([(4, 1)])
    ),
    "vorticity-dimension": partial(spde.StochasticNavierStokesVorticity, *GEOMETRY),
    "bounded-directions": partial(
        bounded.StochasticDiffusion,
        *GEOMETRY,
        noise_spectrum=Modes([(1,)], reflect=False),
    ),
    "bounded-dimension": partial(bounded.StochasticDiffusion, 4, *GEOMETRY[1:]),
    "bounded-odd": partial(
        bounded.StochasticSwiftHohenberg, *GEOMETRY, boundary="dirichlet"
    ),
    "adaptive-model": lambda: _validate_stepper(rd()),
    "adaptive-option": lambda: _validate_stepper(ac(order=2, use_taming=False)),
    "adaptive-levels": partial(_output_ticks, (1.0,), 1.0, 32),
    "adaptive-static": lambda: jax.eval_shape(
        lambda x: _output_ticks(x, 1.0, 2), jnp.ones(1)
    ),
    "adaptive-alignment": partial(_output_ticks, (0.25,), 1.0, 2),
    "adaptive-range": partial(_output_ticks, (3.0,), 1.0, 31),
    "structure-factor": lambda: spde.stochastic_structure_factor(
        SimpleNamespace(boundary="neumann"), 2, 1
    ),
    "richardson-method": partial(richardson, sample_increment=None),
    "richardson-width": partial(richardson, dt=None),
    "richardson-ratio": partial(richardson, dt=0.03),
    "richardson-grid": partial(richardson, num_points=16),
    "richardson-reflection": partial(richardson, noise_symmetry="odd"),
    "richardson-spectrum": partial(richardson, noise_spectrum=Matern(2)),
    "wrapper-parity": partial(wrapper, linear_coefficients=(0.0, 1.0)),
    "wrapper-family": lambda: spde.experimental.wrap_additive(
        ac(), sigma=0, mean_noise=True
    ),
    "wrapper-core-family": lambda: wrap_additive(
        ex.stepper.generic.GeneralPolynomialStepper(*GEOMETRY),
        sigma=0,
        mean_noise=True,
    ),
    "wrapper-channels": wrapper_channels,
    "wrapper-symbol": lambda: wrap_additive(
        ex.stepper.generic.GeneralLinearStepper(
            *GEOMETRY, linear_coefficients=(0.0, 0.0, 0.01)
        ),
        linear_symbol=jnp.ones((1, 5)),
        sigma=0,
        mean_noise=True,
    ),
    "system-spectra": partial(
        spde.StochasticReactionDiffusionSystem,
        *GEOMETRY,
        diffusivity=(0.1,),
        reaction=jnp.sin,
        noise_alpha=(2.0,),
        noise_spectrum=(Matern(1),),
    ),
    "system-mixing": partial(
        spde.StochasticReactionDiffusionSystem,
        *GEOMETRY,
        diffusivity=(0.1,),
        reaction=jnp.sin,
        noise_factor=((1.0,),),
        sigma=(0.1,),
    ),
    "system-dimension-order": partial(
        spde.StochasticReactionDiffusionSystem,
        4,
        *GEOMETRY[1:],
        diffusivity=(0.1,),
        reaction=jnp.sin,
    ),
    "real-gl-cubic": partial(spde.StochasticRealGinzburgLandau, *GEOMETRY, g=-1),
    "cgl-cubic": partial(spde.StochasticComplexGinzburgLandau, *GEOMETRY, g=-1),
    "cgl-dimension-order": partial(
        spde.StochasticComplexGinzburgLandau, 4, *GEOMETRY[1:]
    ),
    "cgl-rough-noise": partial(
        spde.StochasticComplexGinzburgLandau, 2, *GEOMETRY[1:], noise_alpha=0
    ),
    "oregonator-dimension": partial(spde.StochasticOregonator, 4, *GEOMETRY[1:]),
    "oregonator-order": partial(spde.StochasticOregonator, *GEOMETRY, order=5),
    "oregonator-light-dimension": partial(light_step, 2, 2),
    "oregonator-light-order": partial(light_step, 1, 3),
    "oregonator-rough-noise": partial(
        spde.StochasticOregonator, 2, *GEOMETRY[1:], noise_alpha=0.0
    ),
    "nws-dimension": partial(spde.StochasticNewellWhiteheadSegel, *GEOMETRY),
    "nws-cubic": partial(spde.StochasticNewellWhiteheadSegel, 2, *GEOMETRY[1:], g=-1),
    "nws-order": partial(
        spde.StochasticNewellWhiteheadSegel, 2, *GEOMETRY[1:], order=5
    ),
    "nws-rough-noise": partial(
        spde.StochasticNewellWhiteheadSegel, 2, *GEOMETRY[1:], noise_alpha=0.25
    ),
    "ac-wick-dimension": partial(
        spde.StochasticAllenCahn, 3, *GEOMETRY[1:], wick_variance=0.1
    ),
    "rgl-wick-dimension": partial(
        spde.StochasticRealGinzburgLandau, 3, *GEOMETRY[1:], wick_variance=0.1
    ),
    "cgl-wick-dimension": partial(
        spde.StochasticComplexGinzburgLandau, 3, *GEOMETRY[1:], wick_variance=0.1
    ),
    "ac-wick-scheme": partial(ac, wick_variance=0.1, use_taming=True),
    "nws-wick": partial(
        spde.StochasticNewellWhiteheadSegel, 2, *GEOMETRY[1:], wick_variance=0.1
    ),
    "counterterm-stepper": partial(
        spde.lattice_counterterm, object(), diffusivity=1, mass=1
    ),
    "counterterm-duplicate": lambda: spde.lattice_counterterm(
        spde.StochasticDiffusion(*GEOMETRY), diffusivity=1, mass=1, sigma=0.2
    ),
    "counterterm-spectrum": partial(
        spde.lattice_counterterm,
        num_spatial_dims=2,
        domain_extent=1,
        num_points=8,
        diffusivity=1,
        mass=1,
        sigma=1,
        noise_spectrum=Conservative(Matern(0)),
    ),
    "real-gl-mixing": partial(
        spde.StochasticRealGinzburgLandau,
        *GEOMETRY,
        noise_factor=((1.0, 0), (0, 1.0)),
        noise_spectrum=Matern(1),
        sigma=(0.1, 0.1),
    ),
    "noise-conservative": partial(Conservative, Modes([(1,)])),
    "noise-alias": lambda: Modes([(1, -4), (1, 4)], reflect=False)(
        jnp.zeros((1, 8, 5))
    ),
    "noise-duplicate-source": partial(ac, noise_alpha=2, noise_spectrum=Matern(1)),
    "reflection-grid": lambda: spde.symmetry.restrict(jnp.zeros((1, 5)), "even"),
    "mlmc-allocation": partial(_allocation, np.ones(2), np.ones(2), 1e-6, 2, 4),
    "mlmc-ticks": partial(mlmc_budget, finest_level=32),
    "mlmc-auto-bias": mlmc_budget,
    "mlmc-fixed-bias": partial(mlmc_budget, finest_level=3),
    "bounded-multiplicative": partial(
        bounded.StochasticAllenCahn, *GEOMETRY, noise_type="multiplicative"
    ),
    "rd-additive-milstein": partial(rd, use_milstein=True),
    "generic-taming": partial(rd, use_taming=True),
}
IMPLICIT = {
    "bounded-multiplicative": "noise_type",
    "generic-taming": "use_taming",
}


def test_scope_url_points_to_capabilities_heading():
    docs = Path(__file__).resolve().parents[1] / "docs"
    page, anchor = _SCOPE_URL.split("#", 1)
    assert page == "https://gvourvachakis.github.io/exponax-spde/capabilities/"
    headings = (docs / "capabilities.md").read_text().splitlines()
    assert any(
        line.startswith("## ") and line.endswith(f" {{#{anchor}}}") for line in headings
    )


def test_scope_register_has_one_probe_per_row():
    ids = {row[0] for row in SCOPE_REGISTER}
    assert len(ids) == len(SCOPE_REGISTER)
    assert ids == PROBES.keys() | {"complex-multiplicative"}


@pytest.mark.parametrize("row", SCOPE_REGISTER, ids=[row[0] for row in SCOPE_REGISTER])
def test_registered_rejection(row, monkeypatch):
    name, _, _, kind, reason, _ = row
    if name.startswith("mlmc-") and name != "mlmc-allocation":
        # No random paths are needed to drive these host-side decision guards.
        monkeypatch.setattr("exponax_spde._mlmc._moments", lambda *args: (1.0, 0.0))
        monkeypatch.setattr(
            "exponax_spde._mlmc._pilot",
            lambda *args: _Pilot(
                *((1.0, 0.0),) * 3, spread=1.0, kurtosis=0.0, round_off=0.0
            ),
        )
    probe = (
        partial(forbidden_complex_multiplicative, monkeypatch)
        if name == "complex-multiplicative"
        else PROBES[name]
    )
    if name in IMPLICIT:
        with pytest.raises(TypeError, match=IMPLICIT[name]):
            probe()
        return
    if name in {"cgl-rough-noise", "nws-rough-noise", "oregonator-rough-noise"}:
        with pytest.warns(spde.NoiseRegularityWarning) as warnings:
            probe()
        message = str(warnings[0].message)
    else:
        with pytest.raises((ValueError, TypeError, NotImplementedError)) as caught:
            probe()
        message = str(caught.value)
    assert f"[{kind}] {reason}" in message
    assert _SCOPE_URL in message
