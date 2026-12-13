# Performance and accelerator guidance

## Choose a device and precision

Run `jax.devices()` to confirm that JAX sees the accelerator. Set
`JAX_PLATFORMS=cpu` before importing JAX to reproduce a CPU run, or use
`jax.default_device(jax.devices("gpu")[0])` to place a local calculation.
Follow the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html).

Use `JAX_ENABLE_X64=1` and float64 on CPU for reference comparisons,
especially when checking convergence near round-off. Exact-equality
checks target CPU float64. Use float32 for production workloads once the
statistics and precision meet your requirements. TPUs lack native
float64 arithmetic.

Measure throughput and numerical error on target hardware. Warm up before timing,
and synchronise with `block_until_ready()`.

For GPU memory pressure, set `XLA_PYTHON_CLIENT_PREALLOCATE=false`
before importing JAX to allocate on demand, or limit the pool with
`XLA_CLIENT_MEM_FRACTION`. The older fraction setting is
`XLA_PYTHON_CLIENT_MEM_FRACTION`.
[JAX GPU memory settings](https://docs.jax.dev/en/latest/gpu_memory_allocation.html)

## NVIDIA T4 benchmark

See [Accelerator results](accelerator_results.md) for v0.6.1 onward.

NVIDIA T4, CUDA 12.9 libraries, driver 580.82.07, JAX 0.12.1, 2026-12-01.
Rates are member steps/s
on the T4 and a 2.00 GHz Intel Xeon CPU in the same runtime. Each value
is the median of seven 30-step samples after JIT warm-up, timed with
device synchronisation. The CPU core count was not recorded; treat the CPU
column as a same-runtime reference, not a tuned CPU baseline.

| Stepper | Grid, batch | CPU float64 | T4 float64 | CPU float32 | T4 float32 |
| --- | --- | ---: | ---: | ---: | ---: |
| Diffusion | 256^1, 64 | 129,069 | 407,979 | 194,366 | 518,129 |
| Allen–Cahn | 64^2, 16 | 5,991 | 27,969 | 5,998 | 70,944 |
| Vector Burgers | 24^3, 8 | 362 | 4,502 | 406 | 15,298 |
| Bounded Cahn–Hilliard | 64^2, 16 | 2,621 | 26,771 | 4,850 | 53,360 |

The T4's peak FP64 rate is about 1/32 of its FP32 rate. In these measurements,
float32 was 1.3–3.4× faster than float64 on the T4.
[NVIDIA compute capability 7.5](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html).

[Benchmark conditions and numerical checks (#113)](https://github.com/GVourvachakis/exponax-spde/issues/113).

??? example "0.5.0 additions"

    NVIDIA T4, CUDA 12.9 libraries, driver 580.82.07, JAX 0.12.1, 2026-12-06.
    Rates are member steps/s on the T4 and a 2.00 GHz Intel Xeon CPU (two logical
    CPUs) in the same runtime. Each fixed-step value is the median of seven
    30-step samples after JIT warm-up, timed with device synchronisation.
    The stiff adaptive case uses the same sampling procedure but counts its
    actual member steps (10 per rollout, with one backstop) over the fixed horizon.

    All 23 cases matched CPU–T4 with maximum normwise differences below 1.06 × 10⁻¹⁵
    in float64 and 8.11 × 10⁻⁷ in float32, with identical adaptive width counts,
    backstops and MLMC allocations.

    With JAX 0.12.1, the three anchor configurations lower to the same
    program under 0.4.0 and 0.5.0. Differences from the 0.4.0 table come
    from the measurement script, inputs and runtime session, not from the
    release.

    In float64, the stiff adaptive rollout ran slower on the T4 than on the CPU.

    | Stepper | Grid, batch | CPU float64 | T4 float64 | CPU float32 | T4 float32 |
    | --- | --- | ---: | ---: | ---: | ---: |
    | Diffusion | 256^1, 64 | 76,359 | 436,234 | 184,992 | 1,239,633 |
    | Allen–Cahn | 64^2, 16 | 5,748 | 18,610 | 9,194 | 103,795 |
    | Bounded Cahn–Hilliard | 64^2, 16 | 2,599 | 13,667 | 3,431 | 74,615 |
    | Allen–Cahn (norm taming) | 64^2, 16 | 5,541 | 19,892 | 9,125 | 98,956 |
    | Reaction–diffusion (EWP–OU) | 256^1, 64 | 37,179 | 148,997 | 59,221 | 479,483 |
    | Wrapped polynomial (ETDRK2) | 255^1, 64 | 39,328 | 98,668 | 104,738 | 342,744 |
    | Burgers (Taylor ETDRK2) | 256^1, 64 | 35,495 | 130,570 | 49,292 | 393,623 |
    | Allen–Cahn (Milstein) | 32^2, 16 | 13,406 | 30,721 | 22,200 | 86,025 |
    | Allen–Cahn (increment-trace EWP) | 32^2, 16 | 5,854 | 19,333 | 9,608 | 40,548 |
    | Allen–Cahn (unmasked ERKM1.5) | 32^2, 16 | 5,058 | 16,846 | 7,565 | 32,405 |
    | Stiff adaptive Allen–Cahn | 256^1, 32 | 54,409 | 32,969 | 61,336 | 151,822 |

??? example "0.6.0 additions"

    NVIDIA T4, CUDA 12.9 libraries,
    driver 580.82.07, JAX 0.12.1, 2026-12-11. Rates are member steps/s on the
    T4 and a 2.00 GHz Intel Xeon CPU (two logical CPUs). Each value is the
    median of seven synchronised 30-step samples after JIT warm-up.

    Across 37 cases, the maximum normwise CPU–T4 differences were
    1.58 × 10⁻¹⁵ in float64 and 8.62 × 10⁻⁷ in float32. Adaptive width
    counts, backstops and MLMC allocations matched.

    The first three rows repeat the 0.5.0 inputs, with T4 rates within 7.1%
    of the 0.5.0 run and CPU rates differing by −19% to +39% between the
    two runtime sessions.

    | Stepper | Grid, batch | CPU float64 | T4 float64 | CPU float32 | T4 float32 |
    | --- | --- | ---: | ---: | ---: | ---: |
    | Diffusion | 256^1, 64 | 106,147 | 436,069 | 150,287 | 1,257,912 |
    | Allen–Cahn | 64^2, 16 | 5,028 | 18,459 | 8,333 | 103,736 |
    | Bounded Cahn–Hilliard | 64^2, 16 | 2,280 | 14,636 | 2,823 | 75,126 |
    | Gray–Scott | 64^2, 16 | 1,714 | 12,407 | 2,482 | 39,143 |
    | Brusselator | 64^2, 16 | 1,108 | 16,599 | 2,559 | 38,636 |
    | Fisher–KPP | 256^1, 64 | 64,832 | 240,214 | 78,658 | 595,789 |
    | Reaction–diffusion system (correlated) | 64^2, 16 | 1,731 | 11,625 | 2,587 | 38,840 |
    | Reaction–diffusion (Lie) | 64^2, 16 | 5,361 | 19,756 | 8,144 | 107,142 |
    | Reaction–diffusion (multiplicative ETDRK4) | 256^1, 64 | 38,741 | 134,402 | 62,989 | 307,595 |
    | Reaction–diffusion (Milstein) | 32^2, 16 | 9,146 | 24,014 | 16,235 | 69,767 |

## CPU work–precision for additive schemes

The CPU run used AMD Ryzen 7 5800H with Radeon Graphics, 16 schedulable logical CPUs, JAX 0.12.1, float64. Each time is the median of seven
synchronised 30-step samples with batches of 64 after JIT warm-up, including
keyed draws. Errors use common Brownian paths.
[Frozen cases and RMS errors](higher_order_additive.md#frozen-fixed-grid-results).

??? example "Finest-step times"

    | Case | Scheme | Median ms per batch step at h=2⁻⁷ |
    | --- | --- | ---: |
    | A64 | ewp | 0.1711 |
    | A64 | ewp_ou | 0.2107 |
    | A64 | etdrk1 | 0.0872 |
    | A64 | etdrk2 | 0.1136 |
    | A128 | ewp | 0.3152 |
    | A128 | ewp_ou | 0.4324 |
    | A128 | etdrk1 | 0.1658 |
    | A128 | etdrk2 | 0.2471 |
    | B64 | ewp | 0.1665 |
    | B64 | ewp_ou | 0.2021 |
    | B64 | etdrk1 | 0.0869 |
    | B128 | ewp_ou | 0.4356 |

## Reduce working memory

- `batch_size` limits how many paths a mapped kernel processes together in
  `stochastic_ensemble_rollout`, `stochastic_structure_factor` and
  `richardson_weak_extrapolation`. `None` uses the full vmap batch. Compare
  peak memory and throughput on your workload. Batching bounds in-flight
  work. It leaves the size of the returned trajectories unchanged.
  Combine `batch_size` with `stride` in `stochastic_ensemble_rollout`
  to retain fewer states, or use streamed statistics when only a
  spectrum is needed. The streamed spectrum carries current fields for all paths.
- Both `stochastic_rollout` and `stochastic_ensemble_rollout` accept
  `stride=k` to save steps
  `k, 2*k, …`. Choose a multiple of `k` for `num_steps`. The output contains
  `num_steps // stride` saved states, plus step zero if `include_init=True`.
  These states use the same keys as the corresponding stride-one states. Upstream exponax's `rollout` has no
  stride argument.
- Use compiled scans for time loops. The Strang scaffold calls Python
  for each SSA half-step and returns to the host on accelerators.
- Prefer FFT sizes with small prime factors and benchmark nearby sizes
  that meet your resolution requirements. The corrected noise model in
  #20 traces 5 FFTs per additive step and 8 for either multiplicative
  scheme via the physical-space interface.
  [FFT performance issue #22](https://github.com/GVourvachakis/exponax-spde/issues/22)
  · [Exponax Performance Hints](https://fkoehler.site/exponax/examples/performance_hints/)

Milstein adds elementwise work to the multiplicative step and uses
the same FFT count as Euler–Maruyama. At 256 steps the coupled fixed-grid
SPDE benchmark gives about 14× smaller strong RMS error with Milstein.
This is a pathwise accuracy gain in the commutative, smooth-noise
regime. Both methods have weak order one under the usual smoothness
assumptions.
[Noise model](noise_model.md) · [Corrected implementation and evidence #20](https://github.com/GVourvachakis/exponax-spde/pull/20)

## Distribute the key batch

This single-host example shards independent keys and their initial fields.
Spatial axes stay local. Sharding both inputs gives the scan a per-device
state from its first step. The path count is a multiple of the device count.

```python
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from exponax_spde import stochastic_rollout
from exponax_spde.stepper import StochasticAllenCahn

devices = np.asarray(jax.local_devices())
mesh = Mesh(devices, ("path",))
paths = PartitionSpec("path")
sharding = NamedSharding(mesh, paths)
keys = jax.device_put(
    jax.random.split(jax.random.key(0, impl="threefry2x32"), 4 * devices.size),
    sharding,
)
stepper = StochasticAllenCahn(1, 1.0, 128, 0.001)
dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
initial_fields = jax.device_put(
    jnp.zeros((keys.shape[0], 1, 128), dtype=dtype), sharding
)
rollout = stochastic_rollout(stepper, 40, include_init=False, stride=4)


def local_ensemble(fields, local_keys):
    return jax.vmap(rollout)(fields, local_keys)


run = jax.jit(
    jax.shard_map(local_ensemble, mesh=mesh, in_specs=(paths, paths), out_specs=paths)
)
states = run(initial_fields, keys)
states.block_until_ready()
```

Use typed Threefry keys when comparing across chunk sizes and shardings.
Record the seed, RNG implementation, JAX version and dtype with results.
Experimental `rbg` and `unsafe_rbg` can be faster on some devices, but their
`vmap` batching can generate a full batch from its first key, changing
which draws each path receives. [JAX PRNG configuration](https://docs.jax.dev/en/latest/jax.random.html)

## Reuse compilations

Configure a persistent cache before the first compilation. For example,
set `JAX_COMPILATION_CACHE_DIR` to a user-owned directory. The
`jax_enable_compilation_cache` setting enables caching, and
`jax_persistent_cache_min_compile_time_secs` and
`jax_persistent_cache_min_entry_size_bytes` control which executables
are written. Fix shapes, dtypes and rollout parameters where practical.
[JAX persistent compilation cache](https://docs.jax.dev/en/latest/persistent_compilation_cache.html)

## Buffer donation

If a compiled rollout consumes its input state, an outer `jax.jit` can
donate that argument through `donate_argnums`. Donation lets the compiler
reuse the input storage. Supply a fresh state when the caller needs the
original buffer for another rollout.

## CPU cost of the additive Taylor correction

??? example "Median keyed Fourier step time"

    AMD Ryzen 7 5800H with Radeon Graphics, 16 schedulable CPUs, JAX 0.12.1, float64.
    Timed batches contain 64 fields of length 64 at step size $2^{-7}$.
    Ten repetitions interleaved A and B after warming all methods.
    Each sample synchronised after 30 steps. Values are median (IQR)
    in milliseconds per batch step.

    | Scheme | Regime A | Regime B |
    | --- | ---: | ---: |
    | ETDRK2 | 0.1229 (0.0055) | 0.1216 (0.0018) |
    | ETDRK4 | 0.1930 (0.0084) | 0.1924 (0.0058) |
    | Corrected ETDRK2 | 0.2658 (0.0142) | 0.2688 (0.0107) |
    | Corrected ETDRK4 | 0.3427 (0.0057) | 0.3443 (0.0113) |
    | EWP OU | 0.2225 (0.0086) | 0.2207 (0.0130) |

## CPU cost of the Chen–StocBench pilot

??? example "64² vorticity frame timings · DIAGNOSTIC"

    AMD Ryzen 7 5800H, JAX 0.12.1, eight logical CPU devices, float64.
    Median and IQR are for eight paths over one time interval of 0.5.
    Each row uses the largest step passing the 20-frame screen. Errors differ
    across rows. Timing covers replay of already prepared coupled kicks.
    At these steps, the separate 100-unit runs first produced non-finite
    frames at time 12 for ETDRK1 and 75.5 for ETDRK2.

    | Method | m | L² RMS | RSE | Median ms | IQR ms |
    | --- | --- | --- | --- | --- | --- |
    | ETDRK1 | 7 | 0.3114323 | 3.396% | 17.39 | 1.251 |
    | ETDRK2 | 4 | 0.4878275 | 3.052% | 5.1 | 0.3631 |
    | Taylor2 | 4 | 0.2719203 | 4.434%* | 8.661 | 0.2857 |
    | Taylor4 | 3 | 0.1718602 | 4.091%* | 7.105 | 0.2936 |
    | EM | 12 | 0.009233501 | 3.302% | 351.1 | 79.79 |

    * marks RMS RSE above 4%.

    [Full settings and work–precision results](benchmarks/stocbench.md).

??? example "64² vorticity times at equal RMS · DIAGNOSTIC"

    Target RMS is 0.009233501. Log–log estimates use the adjacent measured
    levels and the same CPU float64 eight-path replay timing scope.

    | Method | Levels | Estimate | Step h | Median ms | EM time / time |
    | --- | --- | --- | --- | --- | --- |
    | ETDRK1 | 8–9 | Extrapolation | 0.00012497085 | 343.676 | 1.022× |
    | ETDRK2 | 8–9 | Extrapolation | 0.00065697397 | 133.064 | 2.639× |
    | Corrected ETDRK2 | 6–7 | Interpolation | 0.0058258562 | 42.138 | 8.333× |
    | Corrected ETDRK4 | 5–6 | Interpolation | 0.014171308 | 28.662 | 12.251× |
    | Euler–Maruyama | 12 | Measured | 0.00012207031 | 351.147 | 1.000× |

## Multiplicative replay cost

??? example "Warm JIT on CPU, float64"

    AMD Ryzen 7 5800H, JAX 0.12.1. Each sample synchronises 30 supplied
    increment steps for one state. Seven repetitions interleave all
    three methods. Entries are median [Q1, Q3] ms per step. The smooth
    cubic comparison uses Matérn exponent 4, intensity 0.4 and step 1/128.

    | Grid | Milstein | EWP (dense trace) | ERKM1.5 |
    | --- | ---: | ---: | ---: |
    | 8 (1-D) | 0.01793 [0.01788, 0.02041] | 0.03727 [0.03639, 0.03909] | 0.02817 [0.0281, 0.029] |
    | 16 (1-D) | 0.0191 [0.01832, 0.02155] | 0.05319 [0.05192, 0.05453] | 0.02947 [0.0293, 0.0315] |
    | 32 (1-D) | 0.02118 [0.0209, 0.02321] | 0.09847 [0.09825, 0.09924] | 0.03493 [0.0346, 0.03573] |
    | 64 (1-D) | 0.02477 [0.0241, 0.0264] | 0.2029 [0.1981, 0.2038] | 0.0412 [0.03996, 0.04162] |
    | 8² | 0.02714 [0.02617, 0.02795] | 0.2649 [0.2604, 0.2707] | 0.05202 [0.04897, 0.05458] |
    | 16² | 0.03591 [0.03379, 0.03704] | 1.335 [1.322, 1.36] | 0.07164 [0.07145, 0.07495] |
    | 32² | 0.05342 [0.04972, 0.05966] | 9.298 [9.24, 9.402] | 0.1163 [0.1103, 0.1337] |

    On 32² points, dense EWP took about 80 times the ERKM1.5 replay
    time. These are replay costs, not equal-accuracy timings. The
    masked, spatial-noise diagnostics showed lower comparison slopes. The
    exact order gate uses a constant noise factor and zero cubic.
    [Evidence and limitations](schemes.md#multiplicative-erkm15)

??? example "Replay cost with the increment trace"

    CPU float64, AMD Ryzen 7 5800H, JAX 0.12.1. Seven interleaved
    repeats of 30 synchronised steps, supplied kicks after warmup.
    Times are median [Q1, Q3] ms per step, not equal accuracy.

    | Grid | Milstein | ERKM1.5 | EWP increment | EWP exact (dense) |
    | --- | ---: | ---: | ---: | ---: |
    | 8 (1-D) | 0.028463 [0.023249, 0.029845] | 0.039609 [0.034297, 0.040147] | 0.036033 [0.03231, 0.036424] | 0.048243 [0.045951, 0.048681] |
    | 16 (1-D) | 0.018221 [0.018185, 0.01847] | 0.029947 [0.029191, 0.030242] | 0.025116 [0.024983, 0.025341] | 0.052605 [0.052387, 0.052784] |
    | 32 (1-D) | 0.020482 [0.020207, 0.021358] | 0.034238 [0.034088, 0.034821] | 0.028722 [0.028433, 0.029441] | 0.099478 [0.099022, 0.10017] |
    | 64 (1-D) | 0.025002 [0.02367, 0.025785] | 0.038577 [0.038468, 0.039305] | 0.033675 [0.033157, 0.034417] | 0.19924 [0.19601, 0.19959] |
    | 128 (1-D) | 0.025678 [0.025125, 0.027558] | 0.046581 [0.046246, 0.04707] | 0.038932 [0.037791, 0.039649] | — |
    | 256 (1-D) | 0.028962 [0.028675, 0.029553] | 0.054947 [0.05477, 0.056111] | 0.04447 [0.044144, 0.045276] | — |
    | 512 (1-D) | 0.037505 [0.037011, 0.037767] | 0.077838 [0.077566, 0.078576] | 0.062143 [0.061584, 0.063087] | — |
    | 1024 (1-D) | 0.050414 [0.050023, 0.051252] | 0.11162 [0.11112, 0.11263] | 0.088208 [0.087508, 0.08918] | — |
    | 8² | 0.029757 [0.028907, 0.03077] | 0.049915 [0.048974, 0.050077] | 0.040994 [0.039629, 0.041507] | 0.26925 [0.26706, 0.27071] |
    | 16² | 0.037261 [0.03715, 0.039056] | 0.068411 [0.066157, 0.073045] | 0.059125 [0.053909, 0.060655] | 1.2855 [1.2738, 1.2937] |
    | 32² | 0.059924 [0.057154, 0.065068] | 0.10726 [0.10604, 0.10817] | 0.091012 [0.088486, 0.094555] | 8.8817 [8.8647, 8.8903] |
    | 64² | 0.10469 [0.10331, 0.10559] | 0.23644 [0.23583, 0.23872] | 0.17616 [0.17573, 0.17713] | — |
    | 128² | 0.3248 [0.31466, 0.32642] | 0.81628 [0.79678, 0.82329] | 0.57999 [0.57481, 0.58118] | — |

    [Increment-trace method and evidence](schemes.md#increment-trace)
