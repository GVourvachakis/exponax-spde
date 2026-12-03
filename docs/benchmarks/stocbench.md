# Chen–StocBench forced Navier–Stokes pilot

## Settings · DIAGNOSTIC

??? example "Exact model and protocol"

    | Setting | Value |
    | --- | --- |
    | Domain and drift | Periodic square, side $2\pi$, $N=64$ per axis. Viscosity 0.001, drag −0.1, convection scale 1. |
    | Fourier projection | Exponax's 2/3 rule retains Cartesian indices through magnitude 20 on each axis (1,681 full modes). The StocBench box cut at $N/3$ retains through 21 (1,849). Every pilot solver uses the exponax projection. |
    | Forcing | Intensity 1, directional pairs at (6,0), (7,0), (5,5), (8,8), weights $(2\pi)^2/2$. Mean zero and no deterministic forcing. |
    | Spin-up | 64 paths from zero, corrected ETDRK4 at $2^{-9}$, 100 frames of 0.5. |
    | Work–precision | Each candidate and reference starts from its path's spin-up endpoint. One frame uses common fine Wiener triples, coarsened exactly. RMS is the physical vorticity $L^2$ norm over 64 paths. |
    | Candidate steps | ETDRK1/2 exact OU, corrected ETDRK2/4, $h=0.5/2^m$, $m=2,\ldots,9$. Explicit Euler–Maruyama uses the summed Wiener kicks at $0.5/4096$. The StocBench paper uses $10^{-4}$. |
    | Reference | Corrected ETDRK4 at $0.5/8192$. |
    | Brownian coupling | Sample the exact Gaussian triple on the four independent directional pairs. The raw rFFT factor for a unit real sine or cosine coefficient is $N^2/2$. Coarsen the Wiener sum, time integral with elapsed-time weights, and OU integral with exponential weights. |
    | Stability screen | Over 20 frames and 64 paths, finite at every frame with peak vorticity below ten times the spin-up maximum. The sweep descends until the first passing step. |
    | Timing | AMD Ryzen 7 5800H, JAX 0.12.1, exponax 0.2.1, CPU float64, eight logical CPU devices. Median and IQR over seven interleaved eight-path frames. Timed replay includes kick expansion and solver advancement, with the shared draws and coarsening prepared before timing. |
    | Stationary budgets | First eight paths, 200 intervals of 0.5, right endpoints. Batch-means SE uses ten 10-unit blocks from each path. The time column includes the first non-finite frame if there is one. Budget means and spectra require all 200 finite frames. |
    | Budget conventions | Energy $E=\langle u^2+v^2\rangle/2$, enstrophy $Z=\langle\omega^2\rangle/2$, palinstrophy $P=\langle(\partial_x\omega)^2+(\partial_y\omega)^2\rangle/2$. Subtract injection from $2\alpha\langle E\rangle+2\nu\langle Z\rangle$ and $2\alpha\langle Z\rangle+2\nu\langle P\rangle$, with $\alpha=0.1$. |
    | Injection | Energy 0.03799922052 and enstrophy 2 per unit area. Parseval weights include the rFFT multiplicities. |
    | Radial bins | Width-one shells centred at integer radii. Ratios compare mean shell enstrophy with the fine reference over the same stationary interval. |
    | Seeds | Typed Threefry roots 4801, 4802, 4803 and 4804 for spin-up, one-frame error and timing, stability and budgets, respectively. Fold by path then frame. |
    | Model sources | [Chen et al., Appendix C.2, Eq. 106](https://proceedings.mlr.press/v235/chen24n.html) · [Pfister, Holzschuh and Thuerey, §3.1 and Appendix A](https://doi.org/10.48550/arXiv.2608.22309) |
    | Reproduce | [Pilot driver](../../validation/stocbench_pilot.py) · [Complete summary CSV](../../validation/stocbench_pilot.csv) |

## Spin-up

| Time | Energy | Enstrophy | Peak vorticity |
| --- | --- | --- | --- |
| 0.0 | 0 | 0 | 0 |
| 10.0 | 0.125217 | 5.2137 | 16.7274 |
| 20.0 | 0.1371 | 5.15166 | 15.3418 |
| 30.0 | 0.136772 | 4.89424 | 15.9864 |
| 40.0 | 0.147104 | 5.29237 | 17.5024 |
| 50.0 | 0.142039 | 5.1535 | 15.2768 |

## Work–precision

??? example "One-frame results · eight-path timing"

    | Method | m | L² RMS | RSE | Median ms | IQR ms |
    | --- | --- | --- | --- | --- | --- |
    | ETDRK1 | 2 | 22.24413 | 4.313%* | — | — |
    | ETDRK1 | 3 | 11.82199 | 5.472%* | — | — |
    | ETDRK1 | 4 | 4.012254 | 4.778%* | — | — |
    | ETDRK1 | 5 | 1.504998 | 3.856% | — | — |
    | ETDRK1 | 6 | 0.6608944 | 3.510% | — | — |
    | ETDRK1 | 7 | 0.3114323 | 3.396% | 17.39 | 1.251 |
    | ETDRK1 | 8 | 0.1514144 | 3.353% | 34 | 8.979 |
    | ETDRK1 | 9 | 0.07479505 | 3.325% | 60.93 | 9.664 |
    | ETDRK2 | 2 | 16.24676 | 9.824%* | — | — |
    | ETDRK2 | 3 | 1.567142 | 5.254%* | — | — |
    | ETDRK2 | 4 | 0.4878275 | 3.052% | 5.1 | 0.3631 |
    | ETDRK2 | 5 | 0.2136172 | 2.988% | 8.696 | 1.151 |
    | ETDRK2 | 6 | 0.1058443 | 2.873% | 16.93 | 5.375 |
    | ETDRK2 | 7 | 0.05202957 | 2.848% | 34.67 | 3.77 |
    | ETDRK2 | 8 | 0.02590925 | 3.208% | 64.76 | 13.5 |
    | ETDRK2 | 9 | 0.01343968 | 2.916% | 102.4 | 23.51 |
    | Taylor2 | 2 | 16.55511 | 10.064%* | — | — |
    | Taylor2 | 3 | 1.404728 | 6.452%* | — | — |
    | Taylor2 | 4 | 0.2719203 | 4.434%* | 8.661 | 0.2857 |
    | Taylor2 | 5 | 0.06636887 | 4.312%* | 15.61 | 0.5829 |
    | Taylor2 | 6 | 0.0165967 | 4.260%* | 33.14 | 3.146 |
    | Taylor2 | 7 | 0.004153808 | 4.217%* | 58.46 | 4.165 |
    | Taylor2 | 8 | 0.001047096 | 4.183%* | 115.1 | 7.258 |
    | Taylor2 | 9 | 0.0002659687 | 4.074%* | 226.4 | 22.12 |
    | Taylor4 | 2 | 0.7480027 | 4.602%* | — | — |
    | Taylor4 | 3 | 0.1718602 | 4.091%* | 7.105 | 0.2936 |
    | Taylor4 | 4 | 0.04420103 | 3.465% | 12.55 | 0.5457 |
    | Taylor4 | 5 | 0.01111124 | 3.368% | 26.45 | 3.578 |
    | Taylor4 | 6 | 0.002986107 | 2.724% | 46.79 | 3.898 |
    | Taylor4 | 7 | 0.000811452 | 2.277% | 89.95 | 6.803 |
    | Taylor4 | 8 | 0.0002454413 | 2.369% | 172.4 | 11.55 |
    | Taylor4 | 9 | 7.679899e-05 | 2.419% | 329.8 | 42.41 |
    | EM | 12 | 0.009233501 | 3.302% | 351.1 | 79.79 |

* marks RMS RSE above 4%.

## Interpretation · DIAGNOSTIC

??? example "Local slopes and equal accuracy"

    This is the 64² CPU float64 pilot, with eight paths per timed frame.
    Stepping and expanding the prepared kicks are timed. Random-number
    generation and coarsening are outside the timed interval.

    | Method | Levels m | Adjacent RMS slopes, coarse to fine |
    | --- | --- | --- |
    | ETDRK1 | 7–9 | 1.040, 1.017 |
    | ETDRK2 | 4–9 | 1.191, 1.013, 1.025, 1.006, 0.947 |
    | Corrected ETDRK2 | 4–9 | 2.035, 2.000, 1.998, 1.988, 1.977 |
    | Corrected ETDRK4 | 3–9 | 1.959, 1.992, 1.896, 1.880, 1.725, 1.676 |

    Plain ETDRK1 and ETDRK2 approach slope one. Corrected ETDRK2 stays near
    two, consistent with its deterministic second-order error dominating
    here. At $m=6$, its RMS is 5.56× corrected ETDRK4's at the same step.
    Corrected ETDRK4's local slope decreases from 1.96 to 1.68.

    At the measured Euler–Maruyama RMS of 0.009233501, interpolate log step
    and log median time against log RMS using adjacent timed levels.
    When the target lies below the measured errors, extrapolate from the
    finest two. The time ratio uses measured Euler–Maruyama time in the numerator.

    | Method | Levels | Estimate | Step h | Median ms | EM time / time |
    | --- | --- | --- | --- | --- | --- |
    | ETDRK1 | 8–9 | Extrapolation | 0.00012497085 | 343.676 | 1.022× |
    | ETDRK2 | 8–9 | Extrapolation | 0.00065697397 | 133.064 | 2.639× |
    | Corrected ETDRK2 | 6–7 | Interpolation | 0.0058258562 | 42.138 | 8.333× |
    | Corrected ETDRK4 | 5–6 | Interpolation | 0.014171308 | 28.662 | 12.251× |
    | Euler–Maruyama | 12 | Measured | 0.00012207031 | 351.147 | 1.000× |

??? example "Advection stability heuristic"

    In the zero-linear-operator limit, the ETDRK stages reduce to the
    corresponding explicit Runge–Kutta stages. Write the frozen advection
    eigenvalue times step as $iy$. Euler amplifies imaginary modes, and
    weak viscous damping gives the small-step estimate $h\lesssim 2\nu/u^2$
    for constant advective speed $u$. This also motivates the restriction
    for exponential Euler and explicit Euler–Maruyama.
    RK2 has squared amplification $1+y^4/4$. The RK3 and RK4 stability
    polynomials include imaginary-axis intervals of radii $\sqrt{3}$ and
    $2\sqrt{2}$, respectively. Corrected ETDRK2 uses the same deterministic
    stages as ETDRK2. For advection-dominated, low-viscosity flows, start
    with order 3 or 4 and leave a safety margin in the tested step.
    The largest tested step passing the screens applies to the specific
    grid, initial states, forcing and horizon. These frozen-mode estimates
    provide a heuristic for the nonlinear stochastic problem.
    [Cox–Matthews](https://doi.org/10.1006/jcph.2002.6995) ·
    [Kassam–Trefethen](https://doi.org/10.1137/S1064827502410633)

??? example "Spectral uncertainty"

    The SEs use the same 80 batch means as the budgets. For a ratio, pair
    numerator and reference blocks by trajectory and time. The delta
    method takes the SE of the block contrast divided by the reference mean.
    These are pointwise diagnostics. Shell zero contains round-off enstrophy
    and is omitted from the ratio tables.

    Corrected ETDRK2 at $m=4$ puts about 5–7% more enstrophy in shells 18–24.
    The largest departure there is 2.997 SE. Across all nonzero shells,
    shells 5 and 16 exceed 3 SE. Corrected ETDRK4 at $m=3$ exceeds 3 SE in
    shells 3, 13–22 and 24, including six of shells 18–24. The 3-SE rule is
    descriptive for this set of correlated shells.

## Stability

A pass is the largest tested step passing the 20-frame screen for each method.

| Method | m | Step h | Last time | Peak vorticity | Screen |
| --- | --- | --- | --- | --- | --- |
| ETDRK1 | 2 | 0.125 | 1.0 | 1.40704e+06 | Fail |
| ETDRK1 | 3 | 0.0625 | 1.0 | 9.17531e+09 | Fail |
| ETDRK1 | 4 | 0.03125 | 1.0 | 551.158 | Fail |
| ETDRK1 | 5 | 0.015625 | 2.0 | inf | Fail |
| ETDRK1 | 6 | 0.0078125 | 4.5 | inf | Fail |
| ETDRK1 | 7 | 0.00390625 | 10.0 | 20.317 | Pass |
| ETDRK2 | 2 | 0.125 | 1.0 | 1.58524e+80 | Fail |
| ETDRK2 | 3 | 0.0625 | 1.0 | 2678.03 | Fail |
| ETDRK2 | 4 | 0.03125 | 10.0 | 18.1745 | Pass |
| Taylor2 | 2 | 0.125 | 1.0 | 4.48318e+77 | Fail |
| Taylor2 | 3 | 0.0625 | 1.0 | 1161.08 | Fail |
| Taylor2 | 4 | 0.03125 | 10.0 | 18.984 | Pass |
| Taylor4 | 2 | 0.125 | 1.0 | 446.93 | Fail |
| Taylor4 | 3 | 0.0625 | 10.0 | 19.2772 | Pass |
| EM | 12 | 0.0001220703125 | 10.0 | 18.9373 | Pass |

## Stationary Itô budgets

| Method | m | Last sampled time | Energy residual ± SE | Enstrophy residual ± SE |
| --- | --- | --- | --- | --- |
| EM | 12 | 100.0 | 0.00044656 ± 0.000772 | 0.0454885 ± 0.0386 |
| ETDRK1 | 7 | 12.0 | — | — |
| ETDRK1 | 12 | 100.0 | 9.48206e-05 ± 0.000719 | 0.0243195 ± 0.0358 |
| ETDRK2 | 4 | 75.5 | — | — |
| ETDRK2 | 12 | 100.0 | 0.000331733 ± 0.000717 | 0.0338977 ± 0.0358 |
| Taylor2 | 4 | 100.0 | 0.000320766 ± 0.000732 | 0.0639482 ± 0.0404 |
| Taylor2 | 12 | 100.0 | 8.00348e-05 ± 0.000721 | 0.0233537 ± 0.0358 |
| Taylor4 | 3 | 100.0 | 0.000721567 ± 0.000747 | 0.0616426 ± 0.037 |
| Taylor4 | 12 | 100.0 | 6.07581e-05 ± 0.000682 | 0.0295886 ± 0.0344 |
| Taylor4 | 13 | 100.0 | 0.000417573 ± 0.000703 | 0.0378588 ± 0.0344 |

??? example "Stationary means and batch-means SEs"

    | Method | m | Mean E ± SE | Mean Z ± SE | Mean P ± SE |
    | --- | --- | --- | --- | --- |
    | EM | 12 | 0.141191 ± 0.00295 | 5.10381 ± 0.0935 | 512.363 ± 10.1 |
    | ETDRK1 | 7 | — | — | — |
    | ETDRK1 | 12 | 0.139844 ± 0.00275 | 5.0626 ± 0.0873 | 505.9 ± 9.34 |
    | ETDRK2 | 4 | — | — | — |
    | ETDRK2 | 12 | 0.140786 ± 0.00275 | 5.08685 ± 0.087 | 508.264 ± 9.38 |
    | Taylor2 | 4 | 0.140489 ± 0.00278 | 5.11105 ± 0.0909 | 520.869 ± 11.5 |
    | Taylor2 | 12 | 0.139759 ± 0.00277 | 5.06373 ± 0.0868 | 505.304 ± 9.38 |
    | Taylor4 | 3 | 0.142293 ± 0.00286 | 5.13112 ± 0.0901 | 517.709 ± 9.67 |
    | Taylor4 | 12 | 0.139588 ± 0.00261 | 5.07122 ± 0.0834 | 507.672 ± 9.02 |
    | Taylor4 | 13 | 0.141059 ± 0.00271 | 5.1025 ± 0.0836 | 508.68 ± 9.05 |

## Statistics at equal strong accuracy · DIAGNOSTIC

On 64², only corrected ETDRK2 and corrected ETDRK4 met the
measured Euler–Maruyama RMS at tested steps. Use the coarsest
qualifying measured step rather than the interpolated timing estimate.
The 100-unit budgets reuse the same eight initial states and forcing
keys. Differences beyond three paired batch-means SEs are pointwise
diagnostics, not simultaneous statistical gates.

??? example "Selection, budgets and spectrum contrasts"

    | Method | Qualifying m | Step h | Strong RMS | RMS RSE |
    | --- | ---: | ---: | ---: | ---: |
    | EM | 12 | 0.00012207031 | 0.00923350121 | 3.302% |
    | ETDRK1 | None | — | 0.0747950457 (finest) | 3.325% |
    | ETDRK2 | None | — | 0.0134396775 (finest) | 2.916% |
    | Taylor2 | 7 | 0.00390625 | 0.00415380758 | 4.217%* |
    | Taylor4 | 6 | 0.0078125 | 0.00298610713 | 2.724% |

    * marks RMS RSE above 4%.

    | Method | m | Energy residual ± SE | Enstrophy residual ± SE |
    | --- | ---: | ---: | ---: |
    | EM | 12 | 0.0004465599 ± 0.00077157 | 0.04548854 ± 0.038566 |
    | Taylor2 | 7 | 0.0005042443 ± 0.00075053 | 0.04359661 ± 0.037212 |
    | Taylor4 | 6 | 0.0001384575 ± 0.00072967 | 0.02822989 ± 0.036345 |
    | Taylor4 | 13 | 0.000417573 ± 0.00070258 | 0.0378588 ± 0.03444 |

    Taylor2 m=7 exceeds 3 SE in shells none versus the fine reference and none versus EM.

    Taylor4 m=6 exceeds 3 SE in shells none versus the fine reference and none versus EM.

    At its screened step of 1/16, Taylor4's shell 13–22 excess was
    2.45–4.09%, with each of those shells beyond 3 SE.
    The coarser screen did not control spectral accuracy.

    #### Taylor2 at m=7

    | Shell | Enstrophy ± SE | Ratio to fine reference ± SE | Ratio to EM ± SE |
    | ---: | ---: | ---: | ---: |
    | 1 | 0.0083871128 ± 0.00043226 | 0.96002849 ± 0.042769 | 0.99899101 ± 0.054238 |
    | 2 | 0.063579102 ± 0.002592 | 0.935733 ± 0.029452 | 1.0035067 ± 0.03395 |
    | 3 | 0.18032046 ± 0.0061415 | 1.0684462 ± 0.031872 | 0.97052162 ± 0.029538 |
    | 4 | 0.44997912 ± 0.013731 | 1.015246 ± 0.021907 | 0.99512517 ± 0.018881 |
    | 5 | 0.40513584 ± 0.010967 | 0.98755468 ± 0.019071 | 1.0311642 ± 0.01777 |
    | 6 | 0.83311336 ± 0.017995 | 0.99865582 ± 0.014129 | 1.0204382 ± 0.0113 |
    | 7 | 0.94344899 ± 0.016095 | 0.99817355 ± 0.0088266 | 1.0091797 ± 0.008197 |
    | 8 | 0.35519609 ± 0.0079356 | 1.0066817 ± 0.012624 | 0.99141411 ± 0.010734 |
    | 9 | 0.33667278 ± 0.0063943 | 1.0092315 ± 0.0092968 | 0.99483296 ± 0.0091967 |
    | 10 | 0.19113864 ± 0.0036091 | 1.0111536 ± 0.0075874 | 1.0088021 ± 0.0097511 |
    | 11 | 0.3172449 ± 0.0052097 | 0.99187115 ± 0.0064971 | 0.99051098 ± 0.0060084 |
    | 12 | 0.13701035 ± 0.0025424 | 1.003379 ± 0.0095025 | 0.98818487 ± 0.0094492 |
    | 13 | 0.13808322 ± 0.0027642 | 1.0067335 ± 0.0086671 | 0.99253939 ± 0.0087163 |
    | 14 | 0.10727799 ± 0.002301 | 0.99973738 ± 0.0081459 | 0.98493481 ± 0.0084613 |
    | 15 | 0.083009474 ± 0.0017795 | 1.0011641 ± 0.0074928 | 0.98614426 ± 0.0085922 |
    | 16 | 0.093424143 ± 0.0020269 | 1.0039665 ± 0.007357 | 0.99221043 ± 0.0090614 |
    | 17 | 0.080479755 ± 0.0018337 | 1.0051447 ± 0.0079481 | 0.98996106 ± 0.0090615 |
    | 18 | 0.072183275 ± 0.0016654 | 1.0046269 ± 0.0084424 | 0.99156216 ± 0.0089045 |
    | 19 | 0.071056572 ± 0.0016805 | 1.0079133 ± 0.0093622 | 1.0040293 ± 0.0088155 |
    | 20 | 0.067279835 ± 0.0016686 | 0.99781553 ± 0.0085935 | 0.98366045 ± 0.008863 |
    | 21 | 0.058502376 ± 0.001404 | 1.009961 ± 0.008128 | 0.98871382 ± 0.0094917 |
    | 22 | 0.036761559 ± 0.00092828 | 1.007821 ± 0.0098712 | 0.98636374 ± 0.010605 |
    | 23 | 0.028514607 ± 0.00073545 | 0.99936099 ± 0.0094042 | 0.99215981 ± 0.011165 |
    | 24 | 0.020362663 ± 0.00054913 | 1.0154998 ± 0.010151 | 0.98999363 ± 0.011298 |
    | 25 | 0.01680201 ± 0.00042825 | 0.99754371 ± 0.011189 | 0.99647803 ± 0.01253 |
    | 26 | 0.01112247 ± 0.00029996 | 1.0063653 ± 0.011529 | 0.99054636 ± 0.013827 |
    | 27 | 0.0056324008 ± 0.00017111 | 0.99921042 ± 0.017211 | 0.98376941 ± 0.016393 |
    | 28 | 0.0055091971 ± 0.00016796 | 0.99814507 ± 0.016389 | 0.98440371 ± 0.017272 |

    #### Taylor4 at m=6

    | Shell | Enstrophy ± SE | Ratio to fine reference ± SE | Ratio to EM ± SE |
    | ---: | ---: | ---: | ---: |
    | 1 | 0.0084279226 ± 0.0003897 | 0.96469977 ± 0.04305 | 1.0038519 ± 0.047764 |
    | 2 | 0.066126888 ± 0.0026308 | 0.97323034 ± 0.034422 | 1.0437199 ± 0.039798 |
    | 3 | 0.18155871 ± 0.0061793 | 1.0757831 ± 0.030855 | 0.97718609 ± 0.027655 |
    | 4 | 0.43784754 ± 0.012723 | 0.9878746 ± 0.017593 | 0.96829628 ± 0.01817 |
    | 5 | 0.39180649 ± 0.010637 | 0.95506319 ± 0.017051 | 0.99723788 ± 0.017952 |
    | 6 | 0.81893362 ± 0.019238 | 0.98165853 ± 0.012915 | 1.0030701 ± 0.011338 |
    | 7 | 0.93107748 ± 0.015936 | 0.98508444 ± 0.0087525 | 0.99594621 ± 0.0083917 |
    | 8 | 0.35211182 ± 0.0070208 | 0.99794037 ± 0.010537 | 0.98280539 ± 0.0096602 |
    | 9 | 0.33287764 ± 0.0062686 | 0.99785491 ± 0.0087607 | 0.9836187 ± 0.0089002 |
    | 10 | 0.18868201 ± 0.003729 | 0.99815762 ± 0.0075759 | 0.99583637 ± 0.010601 |
    | 11 | 0.31968251 ± 0.0051655 | 0.99949238 ± 0.0062747 | 0.99812176 ± 0.005976 |
    | 12 | 0.13537956 ± 0.0025392 | 0.99143604 ± 0.0092365 | 0.9764228 ± 0.0085499 |
    | 13 | 0.13898229 ± 0.0026119 | 1.0132884 ± 0.0074723 | 0.99900187 ± 0.0093875 |
    | 14 | 0.10762923 ± 0.0021878 | 1.0030106 ± 0.0077847 | 0.98815958 ± 0.007533 |
    | 15 | 0.083030823 ± 0.0018695 | 1.0014216 ± 0.0073095 | 0.98639789 ± 0.0085198 |
    | 16 | 0.093879911 ± 0.0019248 | 1.0088644 ± 0.0070551 | 0.99705091 ± 0.0084552 |
    | 17 | 0.080377353 ± 0.0017573 | 1.0038658 ± 0.0078617 | 0.98870144 ± 0.01027 |
    | 18 | 0.072013574 ± 0.0016259 | 1.002265 ± 0.0080461 | 0.98923103 ± 0.0090593 |
    | 19 | 0.070018675 ± 0.0015897 | 0.99319111 ± 0.0077327 | 0.98936379 ± 0.0087239 |
    | 20 | 0.067229372 ± 0.0015921 | 0.99706712 ± 0.0080339 | 0.98292265 ± 0.010068 |
    | 21 | 0.058549077 ± 0.0013923 | 1.0107673 ± 0.0076576 | 0.98950307 ± 0.0085357 |
    | 22 | 0.036775442 ± 0.00089993 | 1.0082017 ± 0.0082472 | 0.98673626 ± 0.0089241 |
    | 23 | 0.028648884 ± 0.00071873 | 1.0040671 ± 0.0085944 | 0.99683198 ± 0.011128 |
    | 24 | 0.020455314 ± 0.00054021 | 1.0201204 ± 0.0087684 | 0.99449817 ± 0.0098977 |
    | 25 | 0.016919614 ± 0.0004486 | 1.0045259 ± 0.010563 | 1.0034528 ± 0.011999 |
    | 26 | 0.011143703 ± 0.00029076 | 1.0082865 ± 0.01209 | 0.99243734 ± 0.014037 |
    | 27 | 0.0056708983 ± 0.00016479 | 1.00604 ± 0.01664 | 0.99049349 ± 0.020066 |
    | 28 | 0.0055787194 ± 0.00016845 | 1.010741 ± 0.017656 | 0.9968262 ± 0.017375 |

## Radial enstrophy spectra

??? example "EM at m=12"

    | Shell | Enstrophy | SE | Ratio to reference | Ratio SE |
    | --- | --- | --- | --- | --- |
    | 1 | 0.008395584 | 0.0004775 | 0.9609981 | 0.05008 |
    | 2 | 0.06335693 | 0.002693 | 0.9324632 | 0.0357 |
    | 3 | 0.1857975 | 0.005806 | 1.100899 | 0.03144 |
    | 4 | 0.4521834 | 0.01266 | 1.020219 | 0.02159 |
    | 5 | 0.3928917 | 0.01096 | 0.9577085 | 0.01752 |
    | 6 | 0.8164271 | 0.01982 | 0.9786539 | 0.0125 |
    | 7 | 0.9348672 | 0.01701 | 0.989094 | 0.008946 |
    | 8 | 0.3582722 | 0.007291 | 1.0154 | 0.01105 |
    | 9 | 0.3384214 | 0.006647 | 1.014473 | 0.008331 |
    | 10 | 0.1894709 | 0.003667 | 1.002331 | 0.008743 |
    | 11 | 0.3202841 | 0.005125 | 1.001373 | 0.005965 |
    | 12 | 0.1386485 | 0.00244 | 1.015376 | 0.008891 |
    | 13 | 0.1391212 | 0.002828 | 1.014301 | 0.00944 |
    | 14 | 0.1089189 | 0.002246 | 1.015029 | 0.008804 |
    | 15 | 0.08417579 | 0.001815 | 1.015231 | 0.007925 |
    | 16 | 0.09415759 | 0.002017 | 1.011848 | 0.00844 |
    | 17 | 0.08129588 | 0.001868 | 1.015338 | 0.008245 |
    | 18 | 0.07279753 | 0.001767 | 1.013176 | 0.009031 |
    | 19 | 0.07077141 | 0.001691 | 1.003868 | 0.009702 |
    | 20 | 0.06839742 | 0.001752 | 1.01439 | 0.009481 |
    | 21 | 0.05917018 | 0.001435 | 1.02149 | 0.009093 |
    | 22 | 0.03726978 | 0.0009307 | 1.021754 | 0.009446 |
    | 23 | 0.02873993 | 0.0007361 | 1.007258 | 0.01065 |
    | 24 | 0.02056848 | 0.0005861 | 1.025764 | 0.01219 |
    | 25 | 0.0168614 | 0.0004445 | 1.001069 | 0.01136 |
    | 26 | 0.01122862 | 0.0003158 | 1.01597 | 0.01367 |
    | 27 | 0.005725326 | 0.0001684 | 1.015696 | 0.01608 |
    | 28 | 0.005596481 | 0.0001789 | 1.013959 | 0.01916 |

??? example "ETDRK1 at m=12"

    | Shell | Enstrophy | SE | Ratio to reference | Ratio SE |
    | --- | --- | --- | --- | --- |
    | 1 | 0.008280893 | 0.000414 | 0.9478701 | 0.04588 |
    | 2 | 0.062739 | 0.002301 | 0.9233687 | 0.02896 |
    | 3 | 0.1793481 | 0.005468 | 1.062685 | 0.02659 |
    | 4 | 0.4507875 | 0.01272 | 1.01707 | 0.02007 |
    | 5 | 0.3922665 | 0.01064 | 0.9561846 | 0.01855 |
    | 6 | 0.82042 | 0.01928 | 0.9834403 | 0.01363 |
    | 7 | 0.9346172 | 0.01541 | 0.9888294 | 0.00805 |
    | 8 | 0.3495768 | 0.006365 | 0.9907556 | 0.01 |
    | 9 | 0.3325785 | 0.006304 | 0.9969582 | 0.008892 |
    | 10 | 0.1876853 | 0.00359 | 0.9928847 | 0.00853 |
    | 11 | 0.3169167 | 0.004921 | 0.9908451 | 0.006208 |
    | 12 | 0.1369668 | 0.002563 | 1.00306 | 0.00976 |
    | 13 | 0.1366509 | 0.002662 | 0.9962909 | 0.008665 |
    | 14 | 0.1077686 | 0.002162 | 1.004309 | 0.007646 |
    | 15 | 0.08263382 | 0.001741 | 0.9966334 | 0.007282 |
    | 16 | 0.09328685 | 0.001942 | 1.002491 | 0.006503 |
    | 17 | 0.07953622 | 0.001721 | 0.9933605 | 0.007723 |
    | 18 | 0.07178754 | 0.001599 | 0.9991192 | 0.007415 |
    | 19 | 0.0696283 | 0.001566 | 0.9876538 | 0.008561 |
    | 20 | 0.06724864 | 0.001614 | 0.9973529 | 0.008276 |
    | 21 | 0.05834164 | 0.001368 | 1.007186 | 0.007946 |
    | 22 | 0.03662182 | 0.0008813 | 1.00399 | 0.00848 |
    | 23 | 0.02812366 | 0.0006716 | 0.9856593 | 0.008396 |
    | 24 | 0.02020013 | 0.0004836 | 1.007394 | 0.008621 |
    | 25 | 0.01658274 | 0.0004027 | 0.9845256 | 0.01123 |
    | 26 | 0.01100165 | 0.0002851 | 0.9954332 | 0.01135 |
    | 27 | 0.00559763 | 0.0001589 | 0.9930419 | 0.01502 |
    | 28 | 0.00540855 | 0.0001585 | 0.9799101 | 0.01875 |

??? example "ETDRK2 at m=12"

    | Shell | Enstrophy | SE | Ratio to reference | Ratio SE |
    | --- | --- | --- | --- | --- |
    | 1 | 0.008642482 | 0.0004502 | 0.9892592 | 0.06478 |
    | 2 | 0.06452546 | 0.002842 | 0.9496612 | 0.03383 |
    | 3 | 0.1797029 | 0.004981 | 1.064787 | 0.02806 |
    | 4 | 0.4485933 | 0.01339 | 1.012119 | 0.02285 |
    | 5 | 0.3920989 | 0.01078 | 0.9557761 | 0.01896 |
    | 6 | 0.8281294 | 0.01899 | 0.9926816 | 0.01274 |
    | 7 | 0.9377744 | 0.01544 | 0.9921699 | 0.007604 |
    | 8 | 0.3491207 | 0.006875 | 0.989463 | 0.01119 |
    | 9 | 0.3372392 | 0.006273 | 1.010929 | 0.009091 |
    | 10 | 0.1909619 | 0.003719 | 1.010218 | 0.009848 |
    | 11 | 0.3175308 | 0.005209 | 0.992765 | 0.006153 |
    | 12 | 0.1379819 | 0.00243 | 1.010494 | 0.008959 |
    | 13 | 0.1384285 | 0.00247 | 1.009251 | 0.007211 |
    | 14 | 0.1084029 | 0.002158 | 1.010221 | 0.008064 |
    | 15 | 0.08298291 | 0.001722 | 1.000844 | 0.007049 |
    | 16 | 0.09301307 | 0.001894 | 0.999549 | 0.00624 |
    | 17 | 0.08035716 | 0.001747 | 1.003614 | 0.008402 |
    | 18 | 0.07192115 | 0.001639 | 1.000979 | 0.007787 |
    | 19 | 0.0700411 | 0.001632 | 0.9935092 | 0.008564 |
    | 20 | 0.06731707 | 0.001604 | 0.9983678 | 0.008086 |
    | 21 | 0.05813097 | 0.001324 | 1.003549 | 0.008737 |
    | 22 | 0.03636808 | 0.0008949 | 0.9970339 | 0.007708 |
    | 23 | 0.02830407 | 0.0006853 | 0.9919824 | 0.008365 |
    | 24 | 0.02038003 | 0.0005136 | 1.016366 | 0.01039 |
    | 25 | 0.01672684 | 0.0004357 | 0.9930809 | 0.01196 |
    | 26 | 0.01094276 | 0.0002793 | 0.9901054 | 0.01005 |
    | 27 | 0.005671925 | 0.0001606 | 1.006222 | 0.01746 |
    | 28 | 0.005557023 | 0.0001613 | 1.00681 | 0.01387 |

??? example "Taylor2 at m=4"

    | Shell | Enstrophy | SE | Ratio to reference | Ratio SE |
    | --- | --- | --- | --- | --- |
    | 1 | 0.008966035 | 0.0005364 | 1.026295 | 0.06904 |
    | 2 | 0.06594924 | 0.00259 | 0.9706158 | 0.0376 |
    | 3 | 0.175777 | 0.005599 | 1.041525 | 0.03315 |
    | 4 | 0.4465032 | 0.0135 | 1.007404 | 0.022 |
    | 5 | 0.3848245 | 0.009128 | 0.938044 | 0.02064 |
    | 6 | 0.8300227 | 0.01874 | 0.994951 | 0.01305 |
    | 7 | 0.9354949 | 0.01619 | 0.9897581 | 0.008959 |
    | 8 | 0.3538452 | 0.007089 | 1.002853 | 0.01143 |
    | 9 | 0.332754 | 0.006412 | 0.9974844 | 0.009601 |
    | 10 | 0.1906789 | 0.003571 | 1.008722 | 0.008838 |
    | 11 | 0.3207318 | 0.005409 | 1.002773 | 0.007071 |
    | 12 | 0.137666 | 0.002626 | 1.008181 | 0.01024 |
    | 13 | 0.1395838 | 0.002939 | 1.017674 | 0.009429 |
    | 14 | 0.1092425 | 0.002378 | 1.018045 | 0.01003 |
    | 15 | 0.08467347 | 0.001983 | 1.021233 | 0.009601 |
    | 16 | 0.09684495 | 0.002395 | 1.040728 | 0.01088 |
    | 17 | 0.08308564 | 0.002245 | 1.037691 | 0.0136 |
    | 18 | 0.07552539 | 0.002325 | 1.051142 | 0.01894 |
    | 19 | 0.07401374 | 0.002463 | 1.04986 | 0.02131 |
    | 20 | 0.07090934 | 0.002301 | 1.051644 | 0.02052 |
    | 21 | 0.06220508 | 0.002221 | 1.073883 | 0.02466 |
    | 22 | 0.03914328 | 0.00144 | 1.073116 | 0.0249 |
    | 23 | 0.03064487 | 0.00117 | 1.074021 | 0.02732 |
    | 24 | 0.02153926 | 0.0007657 | 1.074178 | 0.02526 |
    | 25 | 0.01764552 | 0.0006037 | 1.047623 | 0.02271 |
    | 26 | 0.01151125 | 0.0003544 | 1.041542 | 0.01938 |
    | 27 | 0.005718562 | 0.000169 | 1.014496 | 0.01882 |
    | 28 | 0.005548601 | 0.0001824 | 1.005284 | 0.01897 |

??? example "Taylor2 at m=12"

    | Shell | Enstrophy | SE | Ratio to reference | Ratio SE |
    | --- | --- | --- | --- | --- |
    | 1 | 0.008494005 | 0.0004913 | 0.9722639 | 0.04174 |
    | 2 | 0.06596939 | 0.00289 | 0.9709123 | 0.0289 |
    | 3 | 0.1732834 | 0.005336 | 1.02675 | 0.0236 |
    | 4 | 0.4370077 | 0.01335 | 0.9859797 | 0.01485 |
    | 5 | 0.399317 | 0.01054 | 0.9733708 | 0.01647 |
    | 6 | 0.8237115 | 0.01839 | 0.9873857 | 0.01232 |
    | 7 | 0.9381268 | 0.01582 | 0.9925427 | 0.007822 |
    | 8 | 0.3569959 | 0.007614 | 1.011783 | 0.01128 |
    | 9 | 0.3328254 | 0.006026 | 0.9976982 | 0.008603 |
    | 10 | 0.1864997 | 0.003418 | 0.9866131 | 0.006766 |
    | 11 | 0.3189475 | 0.005009 | 0.9971944 | 0.005356 |
    | 12 | 0.1353986 | 0.002491 | 0.9915753 | 0.0075 |
    | 13 | 0.137911 | 0.002644 | 1.005478 | 0.006384 |
    | 14 | 0.1064925 | 0.002171 | 0.9924173 | 0.007978 |
    | 15 | 0.08288442 | 0.001728 | 0.9996559 | 0.005177 |
    | 16 | 0.09272207 | 0.001937 | 0.9964218 | 0.005601 |
    | 17 | 0.07878339 | 0.001749 | 0.9839581 | 0.005738 |
    | 18 | 0.07108803 | 0.001562 | 0.9893835 | 0.006707 |
    | 19 | 0.06962811 | 0.001624 | 0.9876511 | 0.006476 |
    | 20 | 0.06655635 | 0.00157 | 0.9870857 | 0.006767 |
    | 21 | 0.05764816 | 0.001301 | 0.9952142 | 0.005844 |
    | 22 | 0.03624915 | 0.0009193 | 0.9937732 | 0.007347 |
    | 23 | 0.02827541 | 0.0006818 | 0.9909778 | 0.008636 |
    | 24 | 0.02013286 | 0.0005102 | 1.004039 | 0.008566 |
    | 25 | 0.0167044 | 0.0004418 | 0.9917487 | 0.01176 |
    | 26 | 0.01098511 | 0.0002822 | 0.9939369 | 0.01066 |
    | 27 | 0.0055929 | 0.0001574 | 0.9922029 | 0.01494 |
    | 28 | 0.005501682 | 0.0001759 | 0.9967835 | 0.01504 |

??? example "Taylor4 at m=3"

    | Shell | Enstrophy | SE | Ratio to reference | Ratio SE |
    | --- | --- | --- | --- | --- |
    | 1 | 0.008673066 | 0.0005244 | 0.9927601 | 0.05214 |
    | 2 | 0.06740798 | 0.002849 | 0.9920849 | 0.0373 |
    | 3 | 0.1845407 | 0.005588 | 1.093452 | 0.03053 |
    | 4 | 0.4507185 | 0.0129 | 1.016914 | 0.0214 |
    | 5 | 0.3965858 | 0.01135 | 0.9667132 | 0.01701 |
    | 6 | 0.8198241 | 0.01972 | 0.9827259 | 0.01398 |
    | 7 | 0.9336299 | 0.0156 | 0.9877849 | 0.007975 |
    | 8 | 0.3597552 | 0.00729 | 1.019603 | 0.01173 |
    | 9 | 0.3366774 | 0.006268 | 1.009245 | 0.009135 |
    | 10 | 0.1925323 | 0.003566 | 1.018526 | 0.01 |
    | 11 | 0.3212074 | 0.00505 | 1.00426 | 0.006786 |
    | 12 | 0.1400418 | 0.002737 | 1.025579 | 0.009312 |
    | 13 | 0.1412422 | 0.002708 | 1.029765 | 0.008298 |
    | 14 | 0.1107356 | 0.002197 | 1.03196 | 0.007993 |
    | 15 | 0.08499039 | 0.001715 | 1.025056 | 0.007249 |
    | 16 | 0.0953325 | 0.001947 | 1.024474 | 0.007002 |
    | 17 | 0.08264501 | 0.001778 | 1.032187 | 0.007423 |
    | 18 | 0.07461809 | 0.001666 | 1.038514 | 0.008156 |
    | 19 | 0.07275008 | 0.001656 | 1.031935 | 0.007785 |
    | 20 | 0.06923575 | 0.001637 | 1.026823 | 0.007595 |
    | 21 | 0.0602952 | 0.001409 | 1.040912 | 0.008474 |
    | 22 | 0.03786106 | 0.0009115 | 1.037964 | 0.008645 |
    | 23 | 0.02928103 | 0.000729 | 1.026222 | 0.009927 |
    | 24 | 0.02091173 | 0.0005079 | 1.042882 | 0.01168 |
    | 25 | 0.01707542 | 0.000434 | 1.013776 | 0.01185 |
    | 26 | 0.01139107 | 0.0002995 | 1.030668 | 0.0122 |
    | 27 | 0.005696085 | 0.0001552 | 1.010508 | 0.01784 |
    | 28 | 0.005466072 | 0.0001659 | 0.9903318 | 0.01799 |

??? example "Taylor4 at m=12"

    | Shell | Enstrophy | SE | Ratio to reference | Ratio SE |
    | --- | --- | --- | --- | --- |
    | 1 | 0.009110794 | 0.0005007 | 1.042864 | 0.04712 |
    | 2 | 0.06701063 | 0.002524 | 0.986237 | 0.02956 |
    | 3 | 0.1667921 | 0.005178 | 0.9882868 | 0.02383 |
    | 4 | 0.4378985 | 0.01188 | 0.9879896 | 0.01634 |
    | 5 | 0.392123 | 0.009477 | 0.9558346 | 0.01632 |
    | 6 | 0.8218818 | 0.01838 | 0.9851926 | 0.01087 |
    | 7 | 0.9451809 | 0.01579 | 1.000006 | 0.006717 |
    | 8 | 0.3569031 | 0.007037 | 1.01152 | 0.009617 |
    | 9 | 0.3340866 | 0.006306 | 1.001479 | 0.007053 |
    | 10 | 0.1885942 | 0.003642 | 0.9976931 | 0.006947 |
    | 11 | 0.3226159 | 0.00488 | 1.008664 | 0.004784 |
    | 12 | 0.1375282 | 0.00247 | 1.007171 | 0.009 |
    | 13 | 0.1385739 | 0.002566 | 1.010311 | 0.007988 |
    | 14 | 0.1068108 | 0.00208 | 0.9953838 | 0.006437 |
    | 15 | 0.0831342 | 0.001629 | 1.002668 | 0.00643 |
    | 16 | 0.09303778 | 0.001748 | 0.9998146 | 0.006843 |
    | 17 | 0.08001179 | 0.001646 | 0.9993001 | 0.007524 |
    | 18 | 0.07130697 | 0.001469 | 0.9924308 | 0.006246 |
    | 19 | 0.07004028 | 0.001546 | 0.9934975 | 0.006525 |
    | 20 | 0.06738784 | 0.001522 | 0.9994173 | 0.006956 |
    | 21 | 0.05794214 | 0.001281 | 1.000289 | 0.007029 |
    | 22 | 0.03640996 | 0.0008541 | 0.9981819 | 0.007118 |
    | 23 | 0.02817149 | 0.0006615 | 0.9873356 | 0.007791 |
    | 24 | 0.02012398 | 0.0004875 | 1.003596 | 0.008598 |
    | 25 | 0.01651093 | 0.000391 | 0.9802622 | 0.01044 |
    | 26 | 0.01093935 | 0.0002681 | 0.9897966 | 0.01019 |
    | 27 | 0.005569338 | 0.0001524 | 0.9880228 | 0.01257 |
    | 28 | 0.005527171 | 0.0001674 | 1.001402 | 0.01755 |

??? example "Taylor4 at m=13"

    | Shell | Enstrophy | SE | Ratio to reference | Ratio SE |
    | --- | --- | --- | --- | --- |
    | 1 | 0.008736317 | 0.0004784 | 1 | 0 |
    | 2 | 0.06794577 | 0.002821 | 1 | 0 |
    | 3 | 0.1687689 | 0.005608 | 1 | 0 |
    | 4 | 0.4432218 | 0.01281 | 1 | 0 |
    | 5 | 0.4102414 | 0.01154 | 1 | 0 |
    | 6 | 0.8342347 | 0.01911 | 1 | 0 |
    | 7 | 0.9451753 | 0.01391 | 1 | 0 |
    | 8 | 0.3528385 | 0.006632 | 1 | 0 |
    | 9 | 0.3335932 | 0.00607 | 1 | 0 |
    | 10 | 0.1890303 | 0.003475 | 1 | 0 |
    | 11 | 0.3198449 | 0.005037 | 1 | 0 |
    | 12 | 0.136549 | 0.002379 | 1 | 0 |
    | 13 | 0.1371597 | 0.002569 | 1 | 0 |
    | 14 | 0.1073062 | 0.002085 | 1 | 0 |
    | 15 | 0.08291295 | 0.001672 | 1 | 0 |
    | 16 | 0.09305504 | 0.001843 | 1 | 0 |
    | 17 | 0.08006783 | 0.001712 | 1 | 0 |
    | 18 | 0.07185083 | 0.001526 | 1 | 0 |
    | 19 | 0.07049869 | 0.001548 | 1 | 0 |
    | 20 | 0.06742713 | 0.001572 | 1 | 0 |
    | 21 | 0.05792538 | 0.001301 | 1 | 0 |
    | 22 | 0.03647628 | 0.0008725 | 1 | 0 |
    | 23 | 0.02853284 | 0.0007002 | 1 | 0 |
    | 24 | 0.02005186 | 0.0004886 | 1 | 0 |
    | 25 | 0.01684338 | 0.0004258 | 1 | 0 |
    | 26 | 0.01105212 | 0.0002757 | 1 | 0 |
    | 27 | 0.005636852 | 0.0001547 | 1 | 0 |
    | 28 | 0.005519435 | 0.0001753 | 1 | 0 |

## 256² Chen–StocBench · DIAGNOSTIC

The ten-unit stability screen did not guarantee stability at 100 time
units. At its screened step of 1/64, corrected ETDRK4 first became
non-finite at frame 75, time 37.5. The 256² fine-reference stationary
statistics were not run to completion or used.

The measured Euler–Maruyama RMS target was 0.009558. The coarsest
tested qualifying points were corrected ETDRK2 at m=7 (0.007025)
and corrected ETDRK4 at m=6 (0.003784). This selection is not an
interpolated equal-accuracy timing estimate.

??? example "Strong, stability, timing and budget tables"

    The strong comparison uses 64 paths, in batches of eight, and the
    archived corrected ETDRK4 m=13 one-frame reference. The long
    stationary comparison has no such fine reference.

    Screening and replay timings use an NVIDIA T4 GPU in float64
    with driver 580.82.07.
    JAX and jaxlib are 0.12.1. New budget runs use an AMD Ryzen 7 5800H
    in float64. Paired batch means compare eight trajectories against
    Euler–Maruyama m=12, not a fine reference. Cached budget wall times
    were not supplied. CPU durations exclude time suspended for tests.

    | Method | m | Strong RMS or finite paths | RSE | Median ms [Q1, Q3] |
    | --- | ---: | ---: | ---: | ---: |
    | ETDRK1 | 2 | 162.556 | 33.804%* | — |
    | ETDRK1 | 3 | 1.0207e+11 | 50.000%* | — |
    | ETDRK1 | 4 | 63/64 finite | — | — |
    | ETDRK1 | 5 | 38/64 finite | — | — |
    | ETDRK1 | 6 | 49/64 finite | — | — |
    | ETDRK1 | 7 | 62/64 finite | — | — |
    | ETDRK1 | 8 | 0.189537 | 10.574%* | — |
    | ETDRK1 | 9 | 0.0790688 | 3.484% | 1079.7 [1075.6, 1080] |
    | ETDRK2 | 2 | 2.14525e+20 | 50.000%* | — |
    | ETDRK2 | 3 | 57/64 finite | — | — |
    | ETDRK2 | 4 | 3/64 finite | — | — |
    | ETDRK2 | 5 | 34/64 finite | — | — |
    | ETDRK2 | 6 | 2.70545e+85 | inf%* | — |
    | ETDRK2 | 7 | 0.0535304 | 2.810% | 529.74 [526.25, 530.3] |
    | ETDRK2 | 8 | 0.0264288 | 3.022% | 1058.7 [1048.7, 1059.6] |
    | ETDRK2 | 9 | 0.0136913 | 2.747% | 2109 [2097.4, 2115.5] |
    | Taylor2 | 2 | 1.59943e+20 | 50.000%* | — |
    | Taylor2 | 3 | 57/64 finite | — | — |
    | Taylor2 | 4 | 3/64 finite | — | — |
    | Taylor2 | 5 | 34/64 finite | — | — |
    | Taylor2 | 6 | 63/64 finite | — | — |
    | Taylor2 | 7 | 0.00702523 | 5.201%* | 998.07 [990.66, 999.76] |
    | Taylor2 | 8 | 0.0017595 | 5.152%* | 1994.1 [1982.9, 1998.7] |
    | Taylor2 | 9 | 0.000442447 | 5.097%* | 3991 [3963, 3994.2] |
    | Taylor4 | 2 | 15/64 finite | — | — |
    | Taylor4 | 3 | 0/64 finite | — | — |
    | Taylor4 | 4 | 20/64 finite | — | — |
    | Taylor4 | 5 | 0.0145832 | 3.412% | 385.73 [383.45, 386.02] |
    | Taylor4 | 6 | 0.00378372 | 2.889% | 770.06 [765.82, 771.66] |
    | Taylor4 | 7 | 0.00099924 | 2.711% | 1539.7 [1529.7, 1540.1] |
    | Taylor4 | 8 | 0.00028485 | 2.641% | 3078.9 [3059.5, 3080.5] |
    | Taylor4 | 9 | 8.63956e-05 | 2.557% | 6155.1 [6120, 6158] |
    | EM | 12 | 0.00955788 | 3.364% | 8617 [8576.6, 8620.5] |

    * marks an RMS RSE above 4%. Timing is device-dependent and excludes random draws.

    | Method | m | Screened time | Peak | Screen |
    | --- | ---: | ---: | ---: | --- |
    | ETDRK1 | 2 | 0.5 | 10384.5 | fail |
    | ETDRK1 | 3 | 0.5 | 3.69188e+12 | fail |
    | ETDRK1 | 4 | 0.5 | 2.91372e+256 | fail |
    | ETDRK1 | 5 | 0.5 | inf | fail |
    | ETDRK1 | 6 | 0.5 | inf | fail |
    | ETDRK1 | 7 | 0.5 | inf | fail |
    | ETDRK1 | 8 | 1.0 | inf | fail |
    | ETDRK1 | 9 | 10.0 | 42.2497 | pass |
    | ETDRK2 | 2 | 0.5 | 6.22407e+21 | fail |
    | ETDRK2 | 3 | 0.5 | inf | fail |
    | ETDRK2 | 4 | 0.5 | inf | fail |
    | ETDRK2 | 5 | 0.5 | inf | fail |
    | ETDRK2 | 6 | 0.5 | inf | fail |
    | ETDRK2 | 7 | 10.0 | 17.9058 | pass |
    | Taylor2 | 2 | 0.5 | 8.07195e+21 | fail |
    | Taylor2 | 3 | 0.5 | inf | fail |
    | Taylor2 | 4 | 0.5 | inf | fail |
    | Taylor2 | 5 | 0.5 | inf | fail |
    | Taylor2 | 6 | 0.5 | inf | fail |
    | Taylor2 | 7 | 10.0 | 17.9038 | pass |
    | Taylor4 | 2 | 0.5 | inf | fail |
    | Taylor4 | 3 | 0.5 | inf | fail |
    | Taylor4 | 4 | 0.5 | inf | fail |
    | Taylor4 | 5 | 10.0 | 17.9059 | pass |
    | EM | 12 | 10.0 | 17.9047 | pass |

    | Method | m | Device | End time | Timed CPU seconds |
    | --- | ---: | --- | ---: | ---: |
    | EM | 12 | NVIDIA T4 GPU | 100 | — |
    | Taylor4 | 5 | NVIDIA T4 GPU | 37.5 | — |
    | Taylor2 | 7 | CPU | 100 | 1579.52 |
    | Taylor4 | 6 | CPU | 100 | 1232.56 |

    | Method | m | Energy residual ± SE | Enstrophy residual ± SE |
    | --- | ---: | ---: | ---: |
    | EM | 12 | 0.000707034 ± 0.000734401 | 0.0544033 ± 0.0375319 |
    | Taylor2 | 7 | 0.000320549 ± 0.000742351 | 0.0374753 ± 0.0385378 |
    | Taylor4 | 6 | 0.000598378 ± 0.000759463 | 0.0495252 ± 0.0383123 |

    | Method | m | Energy ± SE | Enstrophy ± SE | Palinstrophy ± SE |
    | --- | ---: | ---: | ---: | ---: |
    | EM | 12 | 0.144639 ± 0.00287331 | 4.88926 ± 0.083269 | 538.275 ± 10.6219 |
    | Taylor2 | 7 | 0.142977 ± 0.00288058 | 4.86223 ± 0.0864833 | 532.514 ± 10.7788 |
    | Taylor4 | 6 | 0.14409 ± 0.00296498 | 4.88976 ± 0.086489 | 535.786 ± 10.7024 |

    EM at m=12: no shells beyond three paired SEs from Euler–Maruyama.

    Taylor2 at m=7: no shells beyond three paired SEs from Euler–Maruyama.

    Taylor4 at m=6: no shells beyond three paired SEs from Euler–Maruyama.

## Stationary band attribution · DIAGNOSTIC

At 64², Euler–Maruyama lies above the fine reference at small scales.
At 256², the equal-accuracy band ratios are closer to the m=9 CPU reference
in most bands. No equal-accuracy band differs from the CPU reference by more than three paired standard errors.

??? example "Paired band estimates and CPU reference"

    The paired comparisons sum shell enstrophy before forming ratios.
    At each resolution the four bands cover (0, 0.12], (0.12, 0.5], (0.5, 0.93]
    and (0.93, 1] of the largest non-DC shell. The SE uses ten paired 20-frame
    batch means on each of eight trajectories. These measurements do not
    establish equality or a stationary discretisation order.

    At 64², Euler–Maruyama lies above the fine reference in every shell from 13 to 28 (mean shell ratio 1.014). Its weighted band ratios to the fine reference were 1.013727 ± 0.007622 on shells 15–26 (z=+1.801) and 1.014837 ± 0.014512 on shells 27–28 (z=+1.022).

    At 256² the stationary comparator is corrected ETDRK4 m=9, run for 100
    time units on CPU (AMD Ryzen 7 5800H, float64, 10328.1 active wall seconds).
    The m=13 stationary reference was not run. The earlier per-shell results
    against Euler–Maruyama are unchanged.

    Corrected ETDRK4 m=6 is within 0.4% of the CPU reference in all four
    bands ($|z|\leq 0.1$). Euler–Maruyama is 1.3% and 3.0% above it in the
    two upper bands. Corrected ETDRK2 m=7 is between 0.5% and 2.7% below it.

    The upper EM band ratios against the CPU reference were 1.013210 ± 0.011183 on shells 60–110 (z=+1.181) and 1.029849 ± 0.039644 on shells 111–119 (z=+0.753). For the two equal-accuracy points, the largest absolute departure from the CPU reference among the lower three bands was 1.22%.

    No equal-accuracy band differs from the CPU reference by more than three paired standard errors.

    Changing the comparator from EM to the finer ETDRK4 reference reduces the absolute offset in 3 of four corrected ETDRK2 bands and 4 of four corrected ETDRK4 bands. The remaining departures cannot all be assigned to EM without resolving the finite-step reference error.

    The [64² band CSV](https://github.com/GVourvachakis/exponax-spde/blob/main/validation/stocbench_bands.csv)
    includes every complete budget against both comparators. The
    [256² CSV](https://github.com/GVourvachakis/exponax-spde/blob/main/validation/stocbench_256.csv)
    records the shell ratio and its paired SE in `ratio_to_cpu_Taylor4_m9`
    metric rows. The z values are separate `z_vs_cpu_Taylor4_m9` metric rows.
    The provenance distinguishes the archived driver protocol digest from
    the analysis digest fixing the CPU reference level and these bands.

    | Method | m | Comparator | Shell band | Ratio ± paired SE | z |
    | --- | ---: | --- | --- | ---: | ---: |
    | EM | 12 | Taylor4 m=9 | 1–14 | 0.9993431 ± 0.005197 | -0.12639 |
    | EM | 12 | Taylor4 m=9 | 15–59 | 1.007802 ± 0.0067629 | 1.1537 |
    | EM | 12 | Taylor4 m=9 | 60–110 | 1.01321 ± 0.011183 | 1.1813 |
    | EM | 12 | Taylor4 m=9 | 111–119 | 1.029849 ± 0.039644 | 0.75293 |
    | Taylor2 | 7 | Taylor4 m=9 | 1–14 | 0.9948309 ± 0.0045138 | -1.1452 |
    | Taylor2 | 7 | Taylor4 m=9 | 15–59 | 0.9933333 ± 0.0056922 | -1.1712 |
    | Taylor2 | 7 | Taylor4 m=9 | 60–110 | 0.9878077 ± 0.010813 | -1.1275 |
    | Taylor2 | 7 | Taylor4 m=9 | 111–119 | 0.9729468 ± 0.03936 | -0.68734 |
    | Taylor4 | 6 | Taylor4 m=9 | 1–14 | 1.000394 ± 0.0046705 | 0.084386 |
    | Taylor4 | 6 | Taylor4 m=9 | 15–59 | 0.9995302 ± 0.0064253 | -0.073123 |
    | Taylor4 | 6 | Taylor4 m=9 | 60–110 | 1.001247 ± 0.01261 | 0.098875 |
    | Taylor4 | 6 | Taylor4 m=9 | 111–119 | 0.9966015 ± 0.036003 | -0.094393 |
    | Taylor4 | 9 | Taylor4 m=9 | 1–14 | 1 ± 0 | 0 |
    | Taylor4 | 9 | Taylor4 m=9 | 15–59 | 1 ± 0 | 0 |
    | Taylor4 | 9 | Taylor4 m=9 | 60–110 | 1 ± 0 | 0 |
    | Taylor4 | 9 | Taylor4 m=9 | 111–119 | 1 ± 0 | 0 |
