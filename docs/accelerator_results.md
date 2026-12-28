# Accelerator results

Each release adds a dated block to this page. Earlier T4 results are on the
[performance page](performance.md#nvidia-t4-benchmark).

## 0.8.0 · 2026-12-28 UTC

The check used the 0.8.0rc1 wheel with Python 3.13.18, JAX, jaxlib and the
CUDA 12 plugin and PJRT at 0.12.2. The NVIDIA Tesla T4 had 15,360 MiB and
used driver 580.82.07. The CPU was a 2.00 GHz Intel Xeon. The run started at
`2026-12-28T10:38:59Z`.

### Throughput

Rates are member steps/s from the median of seven synchronised 30-step
samples after just-in-time compilation warm-up. CPU and T4 used the same
keys and initial data. The CPU is a same-runtime reference.

| Scheme | Grid, batch | CPU float64 | T4 float64 | CPU float32 | T4 float32 |
| --- | --- | ---: | ---: | ---: | ---: |
| Split Oregonator | 64^1, 16 | 36,475 | 31,491 | 106,203 | 62,299 |
| Preconditioned sampler, free mean | 32^1, 16 | 310,284 | 140,485 | 691,975 | 221,408 |

On these small batches the T4 reached only 0.32 to 0.86 times the rate of
the CPU. A step updates 2,048 numbers for the Oregonator and 512 for the
sampler. The 0.7.0 cases update at least 16,384 and ran faster on the T4.

### End-state agreement

The normwise difference is the Euclidean norm of the CPU–T4 difference
relative to the CPU norm. The Oregonator and sampler rows give the maximum
over batch members, and the last two rows the maximum over separate outputs.
The gates are 1e-12 in float64 and 1e-4 in float32.

| Case | Outputs | float64 max normwise | float32 max normwise | Verdict |
| --- | ---: | ---: | ---: | --- |
| Split Oregonator | 1 | 2.639e-14 | 1.114e-05 | PASS |
| Preconditioned sampler, free mean | 1 | 3.534e-16 | 1.932e-07 | PASS |
| Preconditioned sampler, fixed mean | 1 | 3.254e-16 | 1.929e-07 | PASS |
| Multilevel Monte Carlo, fixed levels | 14 | 1.332e-15 | 4.142e-06 | PASS |
| Outputs changed by JAX 0.12.2 | 28 | 1.104e-14 | 1.232e-05 | PASS |

All 45 outputs passed in both precisions. The levels, path counts and costs of
the multilevel run were identical. The last row covers steps, rollouts and a
Richardson extrapolation whose last digits changed between JAX 0.12.1 and
0.12.2.

[Evidence and SHA-256 digests on #304](https://github.com/GVourvachakis/exponax-spde/issues/304#issuecomment-8152069419).

## 0.7.0 · 2026-12-24 UTC

The check used the 0.7.0rc1 wheel with Python 3.13.18, JAX, jaxlib and the
CUDA 12 plugin and PJRT at 0.12.1. The NVIDIA Tesla T4 had 15,360 MiB and
used driver 580.82.07. The CPU was a 2.00 GHz Intel Xeon with two logical
CPUs. The run started at `2026-12-24T01:29:34Z`.

### Throughput

Rates are member steps/s from the median of seven synchronised 30-step
samples after just-in-time compilation warm-up. CPU and T4 used the same
keys and initial data. The CPU is a same-runtime reference.

| Stepper | Grid, batch | CPU float64 | T4 float64 | CPU float32 | T4 float32 |
| --- | --- | ---: | ---: | ---: | ---: |
| Diffusion | 256^1, 64 | 98,671 | 430,741 | 139,383 | 1,115,798 |
| Allen–Cahn | 64^2, 16 | 5,481 | 18,615 | 4,530 | 103,254 |
| Complex Ginzburg–Landau | 64^2, 16 | 1,232 | 13,319 | 1,000 | 20,044 |
| wrap_additive, linear | 257^1, 64 | 35,421 | 194,571 | 59,082 | 617,448 |
| Wave | 256^1, 64 | 33,225 | 186,297 | 64,172 | 604,626 |
| Klein–Gordon | 256^1, 64 | 39,957 | 177,129 | 65,883 | 520,073 |
| Korteweg–de Vries | 257^1, 64 | 10,539 | 75,341 | 20,245 | 182,536 |
| Benjamin–Bona–Mahony | 257^1, 64 | 9,267 | 78,887 | 20,513 | 185,817 |
| Ostrovsky | 257^1, 64 | 11,399 | 60,003 | 16,608 | 183,369 |
| β-plane flow | 64^2, 16 | 1,311 | 8,865 | 1,012 | 22,112 |
| Rayleigh–Bénard | 64 × 32, 16 | 726 | 10,882 | 978 | 12,650 |
| Oregonator, log-normal light | 256^1, 64 | 11,697 | 80,344 | 23,011 | 161,665 |

### End-state agreement

The normwise difference is the Euclidean norm of the CPU–T4 difference
relative to the CPU end-state norm, maximised over batch members. The
gates are 1e-12 in float64 and 1e-4 in float32. The water-wave helpers
compare exact waves and limiting heights, not a time integration.

| Stepper | Grid, batch | float64 max normwise | float32 max normwise | Verdict |
| --- | --- | ---: | ---: | --- |
| Diffusion | 256^1, 64 | 7.246e-15 | 3.596e-06 | PASS |
| Allen–Cahn | 64^2, 16 | 2.426e-14 | 1.554e-05 | PASS |
| Complex Ginzburg–Landau | 64^2, 16 | 9.141e-15 | 3.858e-06 | PASS |
| wrap_additive, linear | 257^1, 64 | 3.487e-14 | 2.840e-05 | PASS |
| Wave | 256^1, 64 | 3.037e-13 | 1.674e-04 | FAIL |
| Klein–Gordon | 256^1, 64 | 1.116e-13 | 5.375e-05 | PASS |
| Korteweg–de Vries | 257^1, 64 | 3.944e-14 | 2.833e-05 | PASS |
| Benjamin–Bona–Mahony | 257^1, 64 | 6.200e-14 | 3.817e-05 | PASS |
| Ostrovsky | 257^1, 64 | 3.013e-14 | 2.694e-05 | PASS |
| β-plane flow | 64^2, 16 | 1.935e-14 | 1.339e-05 | PASS |
| Rayleigh–Bénard | 64 × 32, 16 | 2.342e-14 | 8.216e-06 | PASS |
| Oregonator, log-normal light | 256^1, 64 | 4.950e-15 | 2.973e-06 | PASS |
| Water-wave helpers | 256^1, 1 | 8.220e-18 | 5.290e-08 | PASS |

Twelve of the thirteen cases passed both gates. The Wave case passed in
float64 and failed in float32.

### Wave equation in float32

Round-off explains the Wave result. Each step takes the state to physical
space and back, which rounds the displacement by about 1e-7 of its size. The
equation turns that error into velocity at a rate equal to the wave
frequency, up to 128 on this grid. The CPU alone shows the same: paths
computed on a shifted grid with the same kicks differ by 1.3e-04 in float32
and 3.1e-13 in float64. The gate asked for more than float32 can give here.

[Cohen, Larsson and Sigg (2013)](https://doi.org/10.1137/12087030X) study the
stochastic wave equation in the norm of $L^2\times H^{-1}$, which divides
each velocity mode by its frequency. In that norm the exact flow only rotates
an oscillating mode, so it does not amplify round-off. The mean of a massless
wave does not oscillate: its displacement grows by time times its mean
velocity. The runs start from zero mean and do not force it, and the norm
gives that mode weight one.

A second run with new keys and 256 paths compared both second-order equations
in that norm.

| Case | float64 max | float32 max | Verdict |
| --- | ---: | ---: | --- |
| Wave | 8.389e-15 | 4.857e-06 | PASS |
| Klein–Gordon | 6.929e-15 | 4.325e-06 | PASS |

Both cases passed the unchanged gates.

The second run also compared float32 with CPU float64 for the same kicks. The
table gives the largest relative Euclidean difference over 64 paths, taken
over displacement and velocity together. In both cases the T4 is as accurate
as the CPU.

| Case | CPU float32 | T4 float32 |
| --- | ---: | ---: |
| Wave | 1.075e-04 | 1.057e-04 |
| Klein–Gordon | 3.976e-05 | 4.006e-05 |

[Evidence and SHA-256 digests on #268](https://github.com/GVourvachakis/exponax-spde/issues/268#issuecomment-8017156269).

## 0.6.1 · 2026-12-13 UTC

The check used the 0.6.1rc1 wheel with Python 3.13.18, JAX, jaxlib and the
CUDA 12 plugin and PJRT at 0.12.1. The NVIDIA Tesla T4 had 15,360 MiB and
used driver 580.82.07. The CPU was a 2.00 GHz Intel Xeon with two logical
CPUs. The run started at `2026-12-13T21:53:19Z`.

The first session hit duplicate CUDA plugin registration during JAX backend
initialisation. The check passed after restarting and force-reinstalling the
JAX 0.12.1 CUDA 12 stack. No CUDA 13 package was present.

### Throughput

Rates are member steps/s from the median of seven synchronised 30-step
samples after just-in-time compilation warm-up. CPU and T4 used the same
keys and initial data. The CPU is a same-runtime reference.

| Stepper | Grid, batch | CPU float64 | T4 float64 | CPU float32 | T4 float32 |
| --- | --- | ---: | ---: | ---: | ---: |
| Diffusion | 256^1, 64 | 123,412 | 441,885 | 185,511 | 1,272,561 |
| Allen–Cahn | 64^2, 16 | 5,788 | 18,642 | 5,041 | 105,827 |
| Allen–Cahn (Wick, white) | 64^2, 16 | 4,778 | 18,243 | 7,590 | 76,287 |
| Real Ginzburg–Landau | 256^1, 64 | 33,279 | 132,704 | 46,534 | 433,775 |
| Real Ginzburg–Landau (Wick) | 64^2, 16 | 2,010 | 11,705 | 2,988 | 39,398 |
| Complex Ginzburg–Landau | 64^2, 16 | 1,343 | 13,232 | 1,842 | 20,216 |
| Newell–Whitehead–Segel | 64^2, 16 | 1,328 | 16,603 | 1,869 | 20,065 |
| Oregonator | 256^1, 64 | 21,413 | 77,413 | 32,365 | 209,934 |
| Oregonator | 64^2, 16 | 1,210 | 8,624 | 981 | 17,214 |

### End-state agreement

The normwise difference is the Euclidean norm of the CPU–T4 difference
relative to the CPU end-state norm, maximised over batch members. The
gates are 1e-12 in float64 and 1e-4 in float32.

| Stepper | Grid, batch | float64 max normwise | float32 max normwise | Verdict |
| --- | --- | ---: | ---: | --- |
| Diffusion | 256^1, 64 | 2.581e-15 | 1.413e-06 | PASS |
| Allen–Cahn | 64^2, 16 | 8.268e-15 | 2.780e-06 | PASS |
| Allen–Cahn (Wick, white) | 64^2, 16 | 1.473e-15 | 6.191e-07 | PASS |
| Real Ginzburg–Landau | 256^1, 64 | 9.483e-16 | 7.065e-07 | PASS |
| Real Ginzburg–Landau (Wick) | 64^2, 16 | 1.419e-15 | 6.320e-07 | PASS |
| Complex Ginzburg–Landau | 64^2, 16 | 1.191e-15 | 3.644e-07 | PASS |
| Newell–Whitehead–Segel | 64^2, 16 | 1.922e-15 | 6.020e-07 | PASS |
| Oregonator | 256^1, 64 | 2.197e-16 | 1.285e-07 | PASS |
| Oregonator | 64^2, 16 | 2.380e-16 | 1.353e-07 | PASS |

All nine cases passed both precision gates. The largest relative CPU–T4 differences were 8.27e-15 in float64 and 2.78e-6 in float32. The Oregonator pole returned NaN on both devices in both precisions. The lattice counterterm matched the independent sum to within 7e-18 at N = 16, 32 and 64.

The Diffusion and Allen–Cahn T4 rates were +0.2% to +2.7% relative to the 0.5.0 and 0.6.0 runs, across both precisions. Inputs differed between the checks.

[Evidence and SHA-256 digests on #214](https://github.com/GVourvachakis/exponax-spde/issues/214#issuecomment-7681703344).
