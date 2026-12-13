# Accelerator results

Each release adds a dated block to this page. Earlier T4 results are on the
[performance page](performance.md#nvidia-t4-benchmark).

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
