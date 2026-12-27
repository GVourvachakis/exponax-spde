# Validation summary

[Download evidence (CSV)](validation_evidence.csv).

| Area | PASS | DIAGNOSTIC | INCONCLUSIVE | FAIL |
| --- | --- | --- | --- | --- |
| Allen–Cahn notebook | 49 | 2 | 0 | 0 |
| Frozen tests | 1023 | 83 | 0 | 0 |
| Gallery smoke | 0 | 10 | 0 | 0 |
| Amplitude ladder | 7 | 12 | 0 | 0 |
| Oregonator light calibration | 0 | 1 | 0 | 0 |
| Oregonator light studies | 0 | 9 | 0 | 0 |
| Korteweg–de Vries study | 1 | 2 | 0 | 1 |
| β-plane study | 4 | 7 | 0 | 1 |
| Ostrovsky study | 5 | 0 | 0 | 2 |
| Water-wave helpers | 5 | 0 | 0 | 0 |
| Preconditioned sampler | 4 | 1 | 0 | 0 |
| Oregonator split | 8 | 1 | 0 | 0 |
| MLMC bias and coverage | 10 | 6 | 0 | 1 |

**PASS** meets the gate. **DIAGNOSTIC** is descriptive. **INCONCLUSIVE** means unresolved. **FAIL** misses the gate.

## How order claims are judged

Strong orders use path RMS. Mean absolute errors can lower slopes.

??? info "Acceptance rule"

    Archived Korteweg–de Vries FAIL: stock real-part weights before stochastic sampling. The corrected drift passed.

    Archived β-plane FAIL: sampled enstrophy before the exact covariance gate and single confirmatory pass.

    Archived Ostrovsky O3 FAIL: superseded by the PASS with more accurate references.

    Archived MLMC M1 FAIL: superseded by M1 · Corrected deterministic reference and bias rule (PASS).

    Bootstrap resampling preserves shared paths. [Higham (2001)](https://doi.org/10.1137/S0036144500378302) and [Giles (2008)](https://doi.org/10.1287/opre.1070.0496) cover discretisation. [physverify 0.10](https://github.com/rcgiri-physics/physverify/issues/120) cross-checks coupled references at independent levels.

    An opt-in option may merge with only **DIAGNOSTIC** stochastic-order evidence if defaults and all 86 fingerprints are unchanged, the exact implementation and exact-limit gates pass, a deterministic order gate against a closed form passes, and the documentation states that no theorem gives the option's stochastic rate.

    Upstream bit-parity contracts, including the zero-noise contract in AGENTS.md, deliberately call the same upstream code and add an exact zero or bypass the noise. Keep these checks bitwise.

    New comparisons of independently assembled computations use a pre-registered round-off bound. Existing exact comparisons of distinct implementations are grandfathered while they pass. If one fails after a dependency or compiler change, use its pre-registered fallback from the [exact-gate audit](https://github.com/GVourvachakis/exponax-spde/blob/main/validation/exact_gate_audit.csv) and record the old miss as **DIAGNOSTIC** `FAIL, specification error`, not a regression. The fallback itself must pass.

    At equal path count and confidence, coupling narrowed additive Allen–Cahn intervals roughly 3×. Other intervals changed little. [Three order rows](validation_evidence.csv)

## Allen–Cahn notebook

[Methods and reproducible code](validation/validate_stochastic_allen_cahn.ipynb).

§ numbers identify notebook sections with numerical checks.

??? info "Notebook provenance"

    Executed commit `1103a73ab464bf3c4fafee035c42e86afabf0434` · executed library tree `2807c0a9d22cf4253d606adfd9e332ba484e1f40` · library clean · notebook source commit `1103a73ab464bf3c4fafee035c42e86afabf0434` · 2026-11-30 · Python 3.13.18, jax 0.12.1, jaxlib 0.12.1, numpy 2.5.5, exponax 0.2.1, exponax-spde 0.5.0.dev0 · CPU float64.

??? example "§1 · Deterministic parity"

    | Check | Verdict | Evidence |
    | --- | --- | --- |
    | §1 deterministic parity | PASS | bit-exact physical=True, Fourier=True, 1–50 steps |

??? example "§2 · Stationary spectrum in 1-D"

    | Check | Verdict | Evidence |
    | --- | --- | --- |
    | §2 h=0.001 | PASS | 90 groups. all 3 comparisons agree; largest: §2 h=0.001 mode (3,) = 2.1041e-06 +- 1.5e-08, exact 2.0923e-06 (Bonferroni over 3, false-alarm rate 0.001) |
    | §2 h=0.002 | PASS | 77 groups. all 3 comparisons agree; largest: §2 h=0.002 mode (3,) = 2.1056e-06 +- 1.4e-08, exact 2.0923e-06 (Bonferroni over 3, false-alarm rate 0.001) |

??? example "§3 · Stationary spectrum in 2-D"

    | Check | Verdict | Evidence |
    | --- | --- | --- |
    | §3 axes and interior | PASS | 142 groups. all 4 comparisons agree; largest: §3 axes and interior mode (1, 0) = 0.00051031 +- 9.9e-06, exact 0.00049178 (Bonferroni over 4, false-alarm rate 0.001) |

??? example "§4 · Noise colour"

    | Check | Verdict | Evidence |
    | --- | --- | --- |
    | §4 alpha=0 | PASS | 178 groups. all 3 comparisons agree; largest: §4 alpha=0 mode (16,) = 0.00036372 +- 6.4e-06, exact 0.00035621 (Bonferroni over 3, false-alarm rate 0.001) |
    | §4 alpha=1 | PASS | 124 groups. all 3 comparisons agree; largest: §4 alpha=1 mode (4,) = 9.1709e-06 +- 2.1e-07, exact 9.0086e-06 (Bonferroni over 3, false-alarm rate 0.001) |
    | §4 alpha=2 | PASS | 143 groups. all 3 comparisons agree; largest: §4 alpha=2 mode (1,) = 5.5334e-05 +- 1.1e-06, exact 5.5505e-05 (Bonferroni over 3, false-alarm rate 0.001) |
    | §4 alpha=3 | PASS | 147 groups. all 3 comparisons agree; largest: §4 alpha=3 mode (1,) = 1.3595e-06 +- 2.3e-08, exact 1.3712e-06 (Bonferroni over 3, false-alarm rate 0.001) |

??? example "§5 · Conditional kick laws"

    | Check | Verdict | Evidence |
    | --- | --- | --- |
    | §5 conditional kick moments | PASS | worst 0.308 SE, five-SE two-sided band |

??? example "§8 · Radial power spectrum"

    | Check | Verdict | Evidence |
    | --- | --- | --- |
    | §8 radial PSD normalisation | PASS | max Parseval residual 2.22e-16 |

??? example "§10 · Additive strong order"

    | Check | Verdict | Evidence |
    | --- | --- | --- |
    | §10 exact OU coupling | PASS | max Fourier difference 9.93e-16 |
    | §10 additive fixed-grid order | PASS | order 0.9797, paired 95% [0.9577, 0.9996], band [0.75, 1.25], physverify PASS |

??? example "§11 · Multiplicative strong orders"

    | Check | Verdict | Evidence |
    | --- | --- | --- |
    | §11 N=64 Euler–Maruyama | DIAGNOSTIC | order 0.4914, paired 95% [0.4614, 0.5231] |
    | §11 N=64 Milstein | DIAGNOSTIC | order 0.9835, paired 95% [0.9789, 0.9884] |
    | §11 #20 N=32 Euler–Maruyama | PASS | order 0.5170, paired 95% [0.5071, 0.5277], band [0.35, 0.7], physverify PASS |
    | §11 #20 N=32 Milstein | PASS | order 1.0082, paired 95% [0.9980, 1.0190], band [0.8, 1.25], physverify PASS |
    | §11 geometric Brownian Euler–Maruyama | PASS | order 0.5185, paired 95% [0.4936, 0.5448], band [0.4, 0.65], physverify PASS |
    | §11 geometric Brownian Milstein | PASS | order 0.9949, paired 95% [0.9670, 1.0225], band [0.85, 1.2], physverify PASS |
    | §11 independent GBM Milstein | PASS | M=6912/level, p=0.99727, 99% CI [0.97207, 1.02246], MC PASS, max RMS RSE=3.001%, agreement z=0.418 |
    | §11 independent Allen–Cahn Euler–Maruyama | PASS | M=4096/level, p=0.51117, 99% CI [0.49630, 0.52605], MC PASS, max RMS RSE=1.324%, agreement z=0.739 |

??? example "Schemes"

    | Check | Verdict | Evidence |
    | --- | --- | --- |
    | Schemes untamed order 1 | PASS | observed order 1.03 (expected 1) |
    | Schemes tamed order 1 | PASS | observed order 1.02 (expected 1) |
    | Schemes upstream ETDRK1 parity | PASS | one and 20 steps |
    | Schemes untamed order 2 | PASS | observed order 2.07 (expected 2) |
    | Schemes tamed order 2 | PASS | observed order 0.91 (expected 1) |
    | Schemes upstream ETDRK2 parity | PASS | one and 20 steps |
    | Schemes untamed order 3 | PASS | observed order 3.04 (expected 3) |
    | Schemes tamed order 3 | PASS | observed order 1.00 (expected 1) |
    | Schemes upstream ETDRK3 parity | PASS | one and 20 steps |
    | Schemes untamed order 4 | PASS | observed order 4.06 (expected 4) |
    | Schemes tamed order 4 | PASS | observed order 0.99 (expected 1) |
    | Schemes upstream ETDRK4 parity | PASS | one and 20 steps |
    | Schemes small-noise crossover | PASS | order-4 h*=0.02872452, largest MSE deviation 1.27 SE, slope bands ±0.2 |
    | Schemes additive k=1 | PASS | order 1.0248, paired 95% [1.0026, 1.0459], band [0.8, 1.2], physverify PASS |
    | Schemes additive k=2 | PASS | order 1.0243, paired 95% [1.0040, 1.0452], band [0.8, 1.2], physverify PASS |
    | Schemes additive k=3 | PASS | order 1.0226, paired 95% [1.0021, 1.0437], band [0.8, 1.2], physverify PASS |
    | Schemes additive k=4 | PASS | order 1.0227, paired 95% [1.0022, 1.0437], band [0.8, 1.2], physverify PASS |
    | Schemes Euler–Maruyama k=2 | PASS | order 0.6024, paired 95% [0.5778, 0.6261], band [0.35, 0.65], physverify PASS |
    | Schemes Euler–Maruyama k=4 | PASS | order 0.6019, paired 95% [0.5771, 0.6256], band [0.35, 0.65], physverify PASS |
    | Schemes Milstein k=2 | PASS | order 1.0220, paired 95% [1.0119, 1.0323], band [0.8, 1.2], physverify PASS |
    | Schemes Milstein k=4 | PASS | order 1.0205, paired 95% [1.0103, 1.0309], band [0.8, 1.2], physverify PASS |

??? example "§12 · Nonlinear weak Richardson comparison"

    | Check | Verdict | Evidence |
    | --- | --- | --- |
    | §12 coupled weak signal, coarse 8 | PASS | coarse–fine 245.97 SE, fine–reference 8.22 SE |
    | §12 independent weak signal, coarse 8 | PASS | coarse–fine 6.42 SE, fine–reference 8.96 SE |
    | §12 coupled weak signal, coarse 16 | PASS | coarse–fine 490.89 SE, fine–reference 7.19 SE |
    | §12 independent weak signal, coarse 16 | PASS | coarse–fine 5.21 SE, fine–reference 7.73 SE |
    | §12 exact Gaussian null | PASS | coupled gap 0, max discrepancy 1.21 SE |
    | §12 exact four-level Gaussian marginals | PASS | largest relative Fourier gap 6.42e-15, marginal discrepancy 0.73 SE |
    | §12 coupled four-level residual c=8 | PASS | mean -0.000245444639, SE 1.94e-05, predicted -0.00024968, agreement 0.22 SE, detection 12.64 SE, M=1024 |
    | §12 coupled four-level residual c=16 | PASS | mean -6.46527335e-05, SE 4.65e-06, predicted -6.0416e-05, agreement 0.91 SE, detection 13.90 SE, M=4160 |

??? example "§13 · Hybrid SSA–SPDE scaffold"

    | Check | Verdict | Evidence |
    | --- | --- | --- |
    | §13 split composition | PASS | max error 1.67e-16 |
    | §13 exact OU half-step | PASS | mean=0.29924859 (target 0.29925047), var=5.6321e-06 (target 5.618e-06), max 0.16 SE |

## Frozen test evidence

??? info "Test provenance"

    Executed commit `008ba144d9ddfe34807e47f631e88c9ab6d24060` · executed library tree `7af5be3b3795ea9cbf0f0263ac892a5bd9dd41bf` · library clean · Python 3.13.18, jax 0.12.1, jaxlib 0.12.1, numpy 2.5.5, exponax 0.2.1, exponax-spde 0.5.0rc1, equinox 0.13.8, physverify 0.10.0 · CPU, x64 enabled.

    The appended multi-field reaction–diffusion rows were executed separately.

    Executed commit `319b9af5bb95df854c475dda2fbbce5ad970269e` · executed library tree `5d2bfceee3cfca97c904846a643042bb052c341a` · library clean · Python 3.13.18, jax 0.12.1, jaxlib 0.12.1, numpy 2.5.5, exponax 0.2.1, exponax-spde 0.5.0, equinox 0.13.8, physverify 0.10.0 · CPU, x64 enabled.

    The appended Brusselator rows were executed separately.

    Executed commit `3d948411e60e7e60b15fc54f8d4955c51f0cfcc8` · executed library tree `f37a7192241fb20e21758756b866ab70b075391a` · library clean · Python 3.13.18, jax 0.12.1, jaxlib 0.12.1, numpy 2.5.5, exponax 0.2.1, exponax-spde 0.5.0, equinox 0.13.8, physverify 0.10.0 · CPU, x64 enabled.

    The appended scalar additive Lie rows were executed separately.

    Executed commit `ae4b42c32192a30420c77b67f36a3ee3e0625403` · executed library tree `3d23ec8ca6711cf1e1ccf6734ee21df201e9da48` · library clean · Python 3.13.18, jax 0.12.1, jaxlib 0.12.1, numpy 2.5.5, exponax 0.2.1, exponax-spde 0.5.0, equinox 0.13.8, physverify 0.10.0 · CPU, x64 enabled.

    The appended scalar multiplicative Euler–Maruyama rows were executed separately.

    Executed commit `1fb3221c9492f876c22cae7f12e666cb30bfb8dd` · executed library tree `6614cfec3e4d8bce0a4baff00af55c43b0ea10fa` · library clean · Python 3.13.18, jax 0.12.1, jaxlib 0.12.1, numpy 2.5.5, exponax 0.2.1, exponax-spde 0.5.0, equinox 0.13.8, physverify 0.10.0 · CPU, x64 enabled.

    The appended smooth-noise Cole–Hopf rows were executed separately.

    Executed commit `f747e05af8a6388eaa6b5d630bfbecb813677a40` · executed library tree `6614cfec3e4d8bce0a4baff00af55c43b0ea10fa` · library clean · Python 3.13.18, jax 0.12.1, jaxlib 0.12.1, numpy 2.5.5, exponax 0.2.1, exponax-spde 0.5.0, equinox 0.13.8, physverify 0.10.0 · CPU, x64 enabled.

    The appended scalar multiplicative Milstein and drift parity rows ran separately.

    Executed commit `6b7f0f53fe00a443f9f3c72dffeffc63fbc474fe` · executed library tree `30551aab85340b648a1f4a0eee90eed0b982c8ec` · library clean · Python 3.13.18, jax 0.12.1, jaxlib 0.12.1, numpy 2.5.5, exponax 0.2.1, exponax-spde 0.5.0, equinox 0.13.8, physverify 0.10.0 · CPU, x64 enabled.

    The appended real Ginzburg–Landau gates and envelope diagnostics ran separately.

    Executed commit `3c255eecff99e5cdd502cd6a55da563219015a13` · executed library tree `bea34d83d7c30628de3d257cfd288178f5e36e9c` · library clean · Python 3.13.18, jax 0.12.1, jaxlib 0.12.1, numpy 2.5.5, exponax 0.2.1, exponax-spde 0.6.0, equinox 0.13.8, physverify 0.10.0 · CPU, x64 enabled.

    The appended block and complex Ginzburg–Landau tests ran separately.

    Executed commit `d4ce3b73863b717a2000ceaf9b92ca06947855c2` · executed library tree `47e1b7f73a56aff82bac6ba701af1eff4d8582a7` · library clean · Python 3.13.18, jax 0.12.1, jaxlib 0.12.1, numpy 2.5.5, exponax 0.2.1, exponax-spde 0.6.0, equinox 0.13.8, physverify 0.10.0 · CPU, x64 enabled.

    The appended two-dimensional roll gates ran separately.

    Executed commit `d9afb19ab700e0b359d6830aae7085eeb8531f88` · executed library tree `c55352dd1f0ca94e0c0b8abbe11dacce9a6198ef` · library clean · Python 3.13.18, jax 0.12.1, jaxlib 0.12.1, numpy 2.5.5, exponax 0.2.1, exponax-spde 0.6.0, equinox 0.13.8, physverify 0.10.0 · CPU, x64 enabled.

    The appended lattice counterterm and Wick gates ran separately.

    Executed commit `4f6b61f3f63f36e2e9bc37915e23a7c688fd241b` · executed library tree `4c83453fd27abec52000a67aee751e5d489d15fb` · library clean · Python 3.13.18, jax 0.12.1, jaxlib 0.12.1, numpy 2.5.5, exponax 0.2.1, exponax-spde 0.6.0, equinox 0.13.8, physverify 0.10.0 · CPU, x64 enabled.

    The adjacent-grid Wick diagnostic lines were re-collected separately.

    Executed commit `8d064d1d6d771c0b6c4139900ab312a6d28bc98c` · executed library tree `4c83453fd27abec52000a67aee751e5d489d15fb` · library clean · Python 3.13.18, jax 0.12.1, jaxlib 0.12.1, numpy 2.5.5, exponax 0.2.1, exponax-spde 0.6.0, equinox 0.13.8, physverify 0.10.0 · CPU, x64 enabled.

    The appended Oregonator checks ran separately.

    Executed commit `dcbab0f884721709d740799b2ed2fe90b603e0df` · executed library tree `585f62a4a5aa20d3417eb483c0319cbf731e79d1` · library clean · Python 3.13.18, jax 0.12.1, jaxlib 0.12.1, numpy 2.5.5, exponax 0.2.1, exponax-spde 0.6.0, equinox 0.13.8, physverify 0.10.0 · CPU, x64 enabled.

    S0 exact propagator run.

    Executed commit `a96fcccfb21f05c4c504cb519731b717b6e8383e` · executed library tree `585f62a4a5aa20d3417eb483c0319cbf731e79d1` · library clean · Python 3.13.18, jax 0.12.1, jaxlib 0.12.1, numpy 2.5.5, exponax 0.2.1, exponax-spde 0.6.0, equinox 0.13.8, physverify 0.10.0 · CPU, x64 enabled.

    C1 exact coupling re-run.

    Executed commit `7a6ec12f52b3c5be8a09085380d8f9dc55cc79f8` · executed library tree `585f62a4a5aa20d3417eb483c0319cbf731e79d1` · library clean · Python 3.13.18, jax 0.12.1, jaxlib 0.12.1, numpy 2.5.5, exponax 0.2.1, exponax-spde 0.6.0, equinox 0.13.8, physverify 0.10.0 · CPU, x64 enabled.

    Stage B ladder production run.

    Executed commit `a96fcccfb21f05c4c504cb519731b717b6e8383e` · executed library tree `585f62a4a5aa20d3417eb483c0319cbf731e79d1` · library clean · Python 3.13.18, jax 0.12.1, jaxlib 0.12.1, numpy 2.5.5, exponax 0.2.1, exponax-spde 0.6.0, equinox 0.13.8, physverify 0.10.0 · CPU, x64 enabled.

??? example "Frozen tests by module"

    | Module | PASS | DIAGNOSTIC | INCONCLUSIVE | FAIL |
    | --- | --- | --- | --- | --- |
    | test_contracts | 48 | 0 | 0 | 0 |
    | test_equation_physics | 15 | 0 | 0 | 0 |
    | test_kuramoto_sivashinsky | 12 | 0 | 0 | 0 |
    | test_complex_advection_diffusion | 24 | 0 | 0 | 0 |
    | test_exact_splitting | 32 | 2 | 0 | 0 |
    | test_ks_and_allen_cahn_splitting | 10 | 2 | 0 | 0 |
    | test_noise_spectra | 18 | 0 | 0 | 0 |
    | test_stochastic_vorticity | 21 | 1 | 0 | 0 |
    | test_fourth_order_equations | 27 | 0 | 0 | 0 |
    | test_reflection_symmetry | 31 | 0 | 0 | 0 |
    | test_reflection_followups | 18 | 0 | 0 | 0 |
    | test_energy_functionals | 10 | 7 | 0 | 0 |
    | test_bounded | 136 | 0 | 0 | 0 |
    | test_bounded_convergence | 1 | 1 | 0 | 0 |
    | test_vector_burgers | 20 | 0 | 0 | 0 |
    | test_independent_order | 8 | 0 | 0 | 0 |
    | test_reaction_diffusion | 44 | 0 | 0 | 0 |
    | test_wagner_platen_order | 11 | 1 | 0 | 0 |
    | test_galilean_reference | 13 | 0 | 0 | 0 |
    | test_directional_modes | 4 | 0 | 0 | 0 |
    | test_taylor_correction | 46 | 0 | 0 | 0 |
    | test_taylor_order | 12 | 10 | 0 | 0 |
    | test_additive_amplitudes | 5 | 0 | 0 | 0 |
    | test_taylor_extension | 49 | 0 | 0 | 0 |
    | test_exact_multiplicative_reference | 5 | 0 | 0 | 0 |
    | test_multiplicative_wagner_platen | 13 | 1 | 0 | 0 |
    | test_multiplicative_erkm | 12 | 3 | 0 | 0 |
    | test_increment_trace | 16 | 4 | 0 | 0 |
    | test_gaussian_laws | 8 | 0 | 0 | 0 |
    | test_gaussian_mixing | 2 | 0 | 0 | 0 |
    | test_allen_cahn_gibbs | 7 | 1 | 0 | 0 |
    | test_gibbs_families | 4 | 13 | 0 | 0 |
    | test_burgers_stationary_bias | 0 | 3 | 0 | 0 |
    | test_mlmc | 2 | 2 | 0 | 0 |
    | test_adaptive | 4 | 0 | 0 | 0 |
    | test_adaptive_gather | 8 | 0 | 0 | 0 |
    | test_adaptive_direct | 10 | 5 | 0 | 0 |
    | test_allen_cahn_norm_taming | 17 | 0 | 0 | 0 |
    | test_generic_linear | 15 | 0 | 0 | 0 |
    | test_generic_polynomial | 16 | 1 | 0 | 0 |
    | test_cole_hopf | 6 | 0 | 0 | 0 |
    | test_reaction_diffusion_system | 25 | 1 | 0 | 0 |
    | test_brusselator | 7 | 4 | 0 | 0 |
    | test_reaction_diffusion_lie | 15 | 1 | 0 | 0 |
    | test_reaction_diffusion_multiplicative | 16 | 0 | 0 | 0 |
    | test_cole_hopf_spatial_noise | 2 | 1 | 0 | 0 |
    | test_reaction_diffusion_milstein | 14 | 0 | 0 | 0 |
    | test_real_ginzburg_landau | 10 | 2 | 0 | 0 |
    | test_block_linear | 5 | 0 | 0 | 0 |
    | test_complex_ginzburg_landau | 15 | 1 | 0 | 0 |
    | test_newell_whitehead_segel | 19 | 0 | 0 | 0 |
    | test_wick | 40 | 4 | 0 | 0 |
    | test_oregonator | 13 | 2 | 0 | 0 |
    | test_sh_gl_coupling | 8 | 0 | 0 | 0 |
    | test_stochastic_wave | 9 | 1 | 0 | 0 |
    | test_oregonator_light | 19 | 0 | 0 | 0 |
    | test_korteweg_de_vries | 10 | 0 | 0 | 0 |
    | test_complex_etdrk | 19 | 4 | 0 | 0 |
    | test_complex_etdrk_space_time | 5 | 5 | 0 | 0 |
    | test_quasi_geostrophic | 12 | 0 | 0 | 0 |

Dashes mark empty output.
