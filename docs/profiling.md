# Nsight evidence

The workstation supports CUDA performance counters. Profiling is separate from
all unprofiled FPS measurements: Nsight Compute may replay kernels and control
clocks or cache state, and Nsight Systems adds tracing overhead.

## Reproduce the captures

From the project directory on the L4 workstation:

```sh
mkdir -p results/profiling
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx \
  --force-overwrite=true --output=results/profiling/coherent \
  ./build-release/bin/boids_benchmark --mode coherent --boids 100000 \
  --cell-width 5 --block-size 128 --warmup 5 --steps 10 --repetitions 1
nsys stats --force-export=true --report cuda_gpu_kern_sum,cuda_api_sum --format csv \
  results/profiling/coherent.nsys-rep > results/profiling/nsys-summary.txt

ncu --set full --kernel-name regex:kernUpdateVelocityShared \
  --launch-skip 50 --launch-count 1 --force-overwrite \
  --export results/profiling/shared \
  ./build-release/bin/boids_benchmark --mode shared --search fixed --boids 4000000 \
  --cell-width 5 --block-size 128 --warmup 50 --steps 1 --repetitions 1
ncu --import results/profiling/shared.ncu-rep --page details --csv \
  > results/profiling/shared-metrics.csv
```

Use the same Compute command with `--mode coherent`, kernel filter
`regex:kernUpdateVelocityCoherent`, and output prefix `coherent-dense` for the
matched baseline.

The Compute capture selects the first measured velocity kernel after 50 warmup
steps. It describes that kernel at that state, rather than an average over the
200-step performance interval. Binary reports are retained locally for opening
in Nsight; compact exported summaries are included in this repository.

Occupancy alone does not measure useful work. A resident warp can have inactive
target lanes or execute predicated instructions for cells used by only some
boids. Shared memory also adds staging, synchronization, and task-building work;
the complete-step benchmark determines whether these costs pay off.

## Recorded findings

All captures use measured source revision
`a14a40eef0c882b2c7376ddad7a32b5fd5b45490`. The
[Systems summary](../results/profiling/nsys-summary.txt) contains 15 coherent
velocity launches: five warmup and ten measured steps. Velocity accounts for
50.8% of traced kernel time, the main radix-sort kernel 26.5%, and grid-key
generation 11.2%. This trace includes warmup and initialization; it supports the
pipeline breakdown, rather than replacing the separate benchmark phase pass.

The matched four-million-boid Compute exports show:

| Counter | Coherent | Shared |
| --- | ---: | ---: |
| SM clock (MHz) | 795 | 795 |
| Profiled velocity duration (ms) | 56.61 | 54.63 |
| Registers per thread | 40 | 61 |
| Achieved occupancy | 93.01% | 64.00% |
| Average active threads per warp | 29.88 | 25.96 |
| Average threads not predicated off | 18.03 | 15.39 |
| L1/TEX throughput | 97.81% | 98.32% |
| DRAM throughput | 1.38% | 1.02% |

Sources: [coherent counters](../results/profiling/coherent-dense-metrics.csv)
and [shared counters](../results/profiling/shared-metrics.csv).
Compute controlled the SM clock to 795 MHz, so these single-kernel durations
must not be compared directly with the unprofiled complete-step timings.

Both kernels put heavy pressure on L1/TEX while using little external DRAM
bandwidth. Shared tiling reduces repeated neighbor loads but adds registers,
staging, and synchronization. The shared kernel's lower occupancy and useful
lane count show why occupancy alone does not predict the winner. Its modest
profiled improvement is consistent with the measured dense-workload benefit;
neither capture establishes a universal gain or isolates the effect of shared
memory from warp task packing and loop unrolling.

Report hashes, capture settings, and exported evidence are recorded in
[profiling metadata](../results/profiling/metadata.json). The binary reports are
kept in `.local/profiling-final/` for the owner's local Nsight review.
