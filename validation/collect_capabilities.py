"""Render the release capability matrix from its executable test cases."""

import csv
from pathlib import Path

import jax.numpy as jnp

import exponax_spde as spde
from exponax_spde.noise import Band, Conservative, Matern, Modes
from validation.scope_register import SCOPE_REGISTER

CIRCULAR_PRESETS = {
    spde.StochasticComplexGinzburgLandau,
    spde.StochasticNewellWhiteheadSegel,
}
SHARED_SPECTRUM = CIRCULAR_PRESETS | {spde.StochasticOregonator, spde.StochasticWave}
WICK_DRIFT = {
    spde.StochasticAllenCahn,
    spde.StochasticRealGinzburgLandau,
    spde.StochasticComplexGinzburgLandau,
}
SYSTEM_CHANNELS = {
    spde.StochasticBrusselator: 2,
    spde.StochasticComplexGinzburgLandau: 2,
    spde.StochasticReactionDiffusionSystem: 2,
    spde.StochasticGrayScott: 2,
    spde.StochasticFisherKPP: 1,
    spde.StochasticNewellWhiteheadSegel: 2,
    spde.StochasticOregonator: 2,
    spde.StochasticRealGinzburgLandau: 2,
    spde.StochasticWave: 2,
}

STEPPERS = (
    (spde.StochasticAllenCahn, 1),
    (spde.StochasticDiffusion, 1),
    (spde.StochasticWave, 1),
    (spde.StochasticAdvectionDiffusion, 1),
    (spde.StochasticKortewegDeVries, 1),
    (spde.StochasticBenjaminBonaMahony, 1),
    (spde.StochasticOstrovsky, 1),
    (spde.StochasticBurgers, 1),
    (spde.StochasticVectorBurgers, 2),
    (spde.StochasticKuramotoSivashinsky, 1),
    (spde.StochasticKuramotoSivashinskyConservative, 1),
    (spde.StochasticReactionDiffusion, 1),
    (spde.StochasticReactionDiffusionSystem, 1),
    (spde.StochasticGrayScott, 1),
    (spde.StochasticFisherKPP, 1),
    (spde.StochasticBrusselator, 1),
    (spde.StochasticRealGinzburgLandau, 1),
    (spde.StochasticComplexGinzburgLandau, 1),
    (spde.StochasticNewellWhiteheadSegel, 2),
    (spde.StochasticOregonator, 1),
    (spde.StochasticCahnHilliard, 1),
    (spde.StochasticSwiftHohenberg, 1),
    (spde.StochasticNavierStokesVorticity, 2),
    (spde.StochasticKolmogorovFlowVorticity, 2),
    (spde.StochasticQuasiGeostrophic, 2),
    (spde.StochasticRayleighBenard, 2),
)

EXACT_LINEAR = {
    spde.StochasticDiffusion,
    spde.StochasticAdvectionDiffusion,
    spde.StochasticWave,
}
FIXED_DC = {
    spde.StochasticOstrovsky,
    spde.StochasticRayleighBenard,
    spde.StochasticVectorBurgers,
    spde.StochasticCahnHilliard,
    spde.StochasticQuasiGeostrophic,
    spde.StochasticNavierStokesVorticity,
    spde.StochasticKolmogorovFlowVorticity,
}
TAYLOR = {
    spde.StochasticReactionDiffusion,
    spde.StochasticAllenCahn,
    spde.StochasticBurgers,
    spde.StochasticKuramotoSivashinskyConservative,
    spde.StochasticNavierStokesVorticity,
    spde.StochasticKolmogorovFlowVorticity,
    spde.StochasticCahnHilliard,
    spde.StochasticSwiftHohenberg,
    spde.StochasticVectorBurgers,
    spde.StochasticKuramotoSivashinsky,
}
EVEN = {
    spde.StochasticAllenCahn,
    spde.StochasticDiffusion,
    spde.StochasticKuramotoSivashinsky,
    spde.StochasticCahnHilliard,
    spde.StochasticSwiftHohenberg,
}
ODD = {
    spde.StochasticAllenCahn,
    spde.StochasticDiffusion,
    spde.StochasticBurgers,
    spde.StochasticKuramotoSivashinskyConservative,
    spde.StochasticCahnHilliard,
    spde.StochasticSwiftHohenberg,
}

DRIFT_FEATURES = (
    "Order 1",
    "Order 2",
    "Order 3",
    "Order 4",
    "Taming",
    "Lie",
    "Strang",
    "Complex symbol",
    "ETDRK Taylor",
    "Wick drift",
)
NOISE_FEATURES = (
    "Additive",
    "Multiplicative EM",
    "Milstein",
    "Multiplicative Wagner–Platen",
    "ERKM 1.5",
    "Matérn",
    "Band",
    "Conservative",
    "Modes",
    "Mean switch",
    "Even",
    "Odd",
)
FEATURES = (*DRIFT_FEATURES, *NOISE_FEATURES)
DOMAINS = (
    "Periodic",
    "Reflected",
    "Bounded Neumann",
    "Bounded Dirichlet",
    "Free-slip plates",
)


def domain_case(cls, domain):
    """Return the constructor and options for the selected domain probe."""
    if domain == "Free-slip plates":
        return (cls, {}) if cls is spde.StochasticRayleighBenard else (None, {})
    if cls is spde.StochasticRayleighBenard:
        return None, {}
    if domain == "Periodic":
        return cls, {}
    if domain == "Reflected":
        if cls in EVEN:
            return cls, {"noise_symmetry": "even"}
        return (cls, {"noise_symmetry": "odd"}) if cls in ODD else (None, {})
    constructor = getattr(spde.bounded, cls.__name__, None)
    boundary = domain.split()[-1].lower()
    options = {"boundary": boundary}
    if cls is spde.StochasticSwiftHohenberg and boundary == "dirichlet":
        options["polynomial_coefficients"] = (0.0, 0.0, 0.0, -1.0)
    return constructor, options


def feature_case(cls, d, feature):
    """Return the declared outcome and concrete constructor probe."""
    if feature.startswith("Order "):
        order = int(feature[-1])
        if cls in (spde.StochasticQuasiGeostrophic, spde.StochasticRayleighBenard):
            return (True, {}) if order == 4 else (False, {"order": order})
        return cls not in EXACT_LINEAR, {"order": order}
    if feature == "Wick drift":
        options = {"wick_variance": 0.1}
        if cls is spde.StochasticAllenCahn:
            options["use_taming"] = False
        return cls in WICK_DRIFT, options
    if feature in ("Multiplicative Wagner–Platen", "ERKM 1.5"):
        scheme = "ewp" if feature.startswith("Multiplicative") else "erkm15"
        return cls is spde.StochasticAllenCahn, {
            "scheme": scheme,
            "noise_type": "multiplicative",
        }
    if cls is spde.StochasticReactionDiffusion and feature == "Multiplicative EM":
        return True, {"noise_type": "multiplicative"}
    if cls is spde.StochasticReactionDiffusion and feature == "Milstein":
        return True, {
            "noise_type": "multiplicative",
            "use_milstein": True,
            "noise_alpha": 2.0,
        }
    if cls is spde.StochasticReactionDiffusion and feature == "Lie":
        return d in (1, 2), {
            "scheme": "lie",
            "reaction": None,
            "reaction_flow": lambda u, h: jnp.exp(-h) * u,
            "first_order_coefficient": 0,
            "dealiasing_fraction": None,
        }
    if feature in ("Taming", "Lie", "Strang", "Multiplicative EM", "Milstein"):
        options = {
            "Taming": {"use_taming": True},
            "Lie": {"scheme": "lie"},
            "Strang": {"scheme": "strang"},
            "Multiplicative EM": {"noise_type": "multiplicative"},
            "Milstein": {"noise_type": "multiplicative", "use_milstein": True},
        }
        return cls is spde.StochasticAllenCahn, options[feature]
    if feature == "ETDRK Taylor":
        return cls in TAYLOR, {"scheme": "etdrk_taylor", "order": 2}
    if feature == "Complex symbol":
        if cls in (
            spde.StochasticKortewegDeVries,
            spde.StochasticBenjaminBonaMahony,
            spde.StochasticOstrovsky,
            spde.StochasticQuasiGeostrophic,
            spde.StochasticRayleighBenard,
            spde.StochasticNewellWhiteheadSegel,
        ):
            return True, {}
        return cls is spde.StochasticAdvectionDiffusion, {"velocity": 0.5}
    if feature == "Mean switch":
        return cls not in FIXED_DC, {"mean_noise": False}
    if feature in ("Even", "Odd"):
        kwargs = {"noise_symmetry": feature.lower()}
        if cls is spde.StochasticSwiftHohenberg and feature == "Odd":
            kwargs["polynomial_coefficients"] = (0.0, 0.0, 0.0, -1.0)
        return cls in (EVEN if feature == "Even" else ODD), kwargs
    if feature == "Additive":
        return True, {
            "noise_type": "additive"
        } if cls is spde.StochasticAllenCahn else {}
    vector = cls is spde.StochasticVectorBurgers
    spectra = {
        "Matérn": Matern(7.0 if vector else 2.0),
        "Band": Band(1.0, 3.0),
        "Conservative": Conservative(Matern(8.0 if vector else 2.0)),
        "Modes": Modes([(1,) * d]),
    }
    spectrum = spectra[feature]
    if cls is spde.StochasticRayleighBenard:
        return feature == "Modes", {"noise_spectrum": spectrum}
    if cls in SYSTEM_CHANNELS and cls not in SHARED_SPECTRUM:
        spectrum = (spectrum,) * SYSTEM_CHANNELS[cls]
    return True, {"noise_spectrum": spectrum}


def render():
    periodic = [(cls, d) for cls, d in STEPPERS if domain_case(cls, "Periodic")[0]]
    common = [
        feature
        for feature in NOISE_FEATURES
        if all(feature_case(cls, d, feature)[0] for cls, d in periodic)
    ]
    convection_noise = [
        feature
        for feature in NOISE_FEATURES
        if feature_case(spde.StochasticRayleighBenard, 2, feature)[0]
    ]
    lines = [
        "# Stepper capabilities",
        "",
        "[Probe matrix (CSV)](capabilities.csv).",
        "",
        "## Supported everywhere",
        "",
        "- Explicit JAX keys.",
        "- Periodic steppers: " + ", ".join(common) + " noise.",
        "- Rayleigh–Bénard: "
        + " ".join(convection_noise).replace("Additive", "additive")
        + " noise.",
        "- Replay, coarsening, rollouts, ensembles.",
        "",
        "## Exceptions and extensions",
        "",
        '<div class="stepper-table"></div>',
        "",
        "| Stepper | Drift | Special domains | Noise options |",
        "| --- | --- | --- | --- |",
    ]
    for cls, d in STEPPERS:
        available = {f for f in FEATURES if feature_case(cls, d, f)[0]}
        drift = "Exact linear" if cls in EXACT_LINEAR else "ETDRK 1–4"
        if cls in (spde.StochasticQuasiGeostrophic, spde.StochasticRayleighBenard):
            drift = "ETDRK 4"
        if cls is spde.StochasticAllenCahn:
            drift += ", taming, Lie and Strang"
        if cls is spde.StochasticReactionDiffusion:
            drift += ", experimental EWP and EWP OU, additive Lie (1-D and 2-D)"
        if cls is spde.StochasticWave:
            drift += " (1-D)"
        elif cls in SYSTEM_CHANNELS:
            drift += " (experimental)"
        if "ETDRK Taylor" in available:
            drift += ", experimental ETDRK Taylor 2–4"
        if "Complex symbol" in available:
            drift += ", complex symbol"
        if "Wick drift" in available:
            drift += ", Wick drift (1-D and 2-D)"
        domains = [domain for domain in DOMAINS[1:] if domain_case(cls, domain)[0]]
        if "Reflected" in domains:
            parities = "/".join(p.lower() for p in ("Even", "Odd") if p in available)
            domains[0] = f"Reflected ({parities})"
        noise = "Switchable mean" if "Mean switch" in available else "DC unforced"
        if "Multiplicative EM" in available:
            noise += ", multiplicative Euler–Maruyama"
            noise += " and Milstein" if "Milstein" in available else " (order 1)"
        if cls is spde.StochasticReactionDiffusion:
            noise += " (ETDRK drift orders 1–4)"
        if "Multiplicative Wagner–Platen" in available:
            noise += ", Wagner–Platen, ERKM 1.5"
        if cls is spde.StochasticVectorBurgers:
            noise += ", potential forcing"
        if cls is spde.StochasticRayleighBenard:
            noise = "Vorticity mode pairs"
        elif cls in CIRCULAR_PRESETS:
            noise += ", circular forcing"
        elif cls is spde.StochasticOregonator:
            noise += ", independent channels"
        elif cls is spde.StochasticWave:
            noise += ", velocity forcing"
        elif SYSTEM_CHANNELS.get(cls, 0) > 1:
            noise += ", independent or correlated channels"
        lines.append(
            f"| {cls.__name__} | {drift} | {', '.join(domains) or '—'} | {noise} |"
        )
    lines.extend(
        (
            "",
            '??? info "Core utilities"',
            "",
            "    | Utility | Accepted inputs | Result |",
            "    | --- | --- | --- |",
            "    | [wrap_additive](steppers/linear.md#wrap-additive) | Stock scalar "
            "`GeneralLinearStepper` | `StochasticGenericStepper`, exact OU kicks |",
            "    | [lattice_counterterm]"
            "(steppers/reaction.md#exponax_spde.lattice_counterterm) "
            "| Periodic unreflected additive Allen–Cahn or diffusion, or explicit "
            "stable reference | `LatticeCounterterm`, full-grid point variance |",
            "",
            "## Supported combinations and why {#supported-combinations-and-why}",
            "",
            '??? info "Scope register"',
            "",
            "    Signature exclusions use the usual unexpected-keyword error.",
            "",
            "    | Stepper or function | Rejected combination | Kind | "
            "Reason | Evidence |",
            "    | --- | --- | --- | --- | --- |",
        )
    )
    for _, owner, condition, kind, reason, issue in SCOPE_REGISTER:
        lines.append(
            f"    | {owner} | {condition} | {kind} | {reason} | "
            f"[{issue}](https://github.com/GVourvachakis/exponax-spde/"
            f"issues/{issue[1:]}) |"
        )
    lines.extend(
        (
            "",
            '??? info "Estimator compatibility (D70)"',
            "",
            "    | Stepper | Ensemble | Structure factor | "
            "Independent Richardson | Coupled Richardson |",
            "    | --- | --- | --- | --- | --- |",
            "    | Periodic stepper presets | Supported | Supported | "
            "Supported | Supported |",
            "    | StochasticRayleighBenard | Supported | "
            "Rejected: periodic basis required | Supported | Supported |",
            "",
            "    Coupled paths use matching grids, forcing and basis. "
            "The free-slip stepper supplies its Fourier–sine transforms.",
            "",
        )
    )
    return "\n".join(lines)


def write_csv(path):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("Stepper", "Probe", "Feature", "Supported"))
        for cls, d in STEPPERS:
            for feature in FEATURES:
                writer.writerow(
                    (cls.__name__, "Feature", feature, feature_case(cls, d, feature)[0])
                )
            for domain in DOMAINS:
                writer.writerow(
                    (
                        cls.__name__,
                        "Domain",
                        domain,
                        domain_case(cls, domain)[0] is not None,
                    )
                )
        writer.writerows(
            (
                ("wrap_additive", "Input", "Stock scalar GeneralLinearStepper", True),
                ("wrap_additive", "Input", "GeneralPolynomialStepper", False),
                ("lattice_counterterm", "Input", "Periodic additive Allen–Cahn", True),
                ("lattice_counterterm", "Input", "Periodic additive diffusion", True),
                ("lattice_counterterm", "Input", "Explicit stable reference", True),
            )
        )


if __name__ == "__main__":
    docs = Path(__file__).resolve().parents[1] / "docs"
    (docs / "capabilities.md").write_text(render(), encoding="utf-8")
    write_csv(docs / "capabilities.csv")
