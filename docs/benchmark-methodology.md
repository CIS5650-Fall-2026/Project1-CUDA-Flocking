# Benchmark methodology

The benchmark compares complete simulation steps. Grid construction, Thrust
sorting, cell boundaries, coherent gathers, shared-memory task construction,
velocity updates, and position integration all belong to the cost of a grid
implementation. Timing only its neighbor-search kernel would omit work that the
naive implementation does not perform.

## Reproducible workloads

- Use a Release build, a fixed seed, the assignment's parameters, and a fixed
  timestep of 0.2. Each repetition starts from freshly initialized state.
- The standard run discards 50 warmup steps and measures 200 steps, repeated
  three times. Keep these counts equal when comparing implementations so the
  evolving simulation covers the same time interval.
- Scale the population in the same 200-by-200-by-200 world. Increasing the
  population also increases density, so this experiment changes both total
  work and the average number of neighbors.
- Compare block sizes at fixed population and cell width. Record actual
  velocity-kernel launch counts: shared-memory target tiles do not use the same
  block-count formula as one-thread-per-boid kernels.
- Preserve raw repetitions and report the median with their minimum-to-maximum
  range. Speedup figures pair matching repetition numbers before aggregating
  the ratios. Three repetitions show observed variability; they do not establish
  a statistical confidence interval.
- Record unsuccessful or timed-out configurations explicitly. Do not turn a
  missing result into zero FPS or interpolate an unmeasured speedup.

## Block-count interpretation

For naive, scattered, and coherent kernels, the velocity launch contains
`ceil(N/B)` blocks, where `B` is the requested thread count per block. Shared
memory uses cell-local tasks instead. For a block divisible by 32, each warp
owns a tile of 32 targets from one cell, and each block contains `B/32` tasks.
For other block sizes, one block cooperates on a tile of `B` targets.

With target tile size `T` and `G` allocated grid cells, the host reserves at most
`C = min(N, G + floor(N/T))` tasks. The launch contains `ceil(C/(B/32))` blocks
for the packed path and `C` blocks for the fallback. Empty populations launch
zero blocks. The device scan supplies the actual task count; unused tail tasks
return before any collective. CSV `block_count` records the launched blocks,
including those tails, while `logical_block_count` always records `ceil(N/B)`.
The packed path uses `24*B` shared bytes for positions and velocities.

Changing `B` therefore changes how many independent cell tasks share a block;
it does not increase the packed target tile beyond 32. This distinction matters
when interpreting the shared-memory block-size graph. Speedup comparisons match
input parameters; internal launch counts can differ between algorithms.

## Timing boundaries

The headless executable does not create OpenGL resources. CUDA events around
the measured steps give elapsed device-timeline time per step, while a host
clock records end-to-end elapsed time. Event elapsed time includes gaps between
work submitted within those boundaries; it is not simply the sum of kernel
execution times.

Rendered measurements use the same simulation settings and a fixed framebuffer
size, with VSync disabled. The measured application interval includes CUDA/GL
buffer access, drawing, and buffer swapping, with outstanding graphics work
completed at the interval boundary. These numbers describe the server
application, not the frame rate of the remote desktop video stream.

Run captures and detailed phase instrumentation separately from headline FPS
measurements. Nsight profiling can replay kernels or add substantial overhead;
its execution time must not replace an unprofiled throughput measurement.

## Interpreting the grid comparison

The maximum interaction radius is 5. A width-10 grid checks up to eight cells,
whose combined volume is 8,000. A width-5 grid checks up to 27 cells, whose
combined volume is only 3,375. With uniform density away from domain boundaries,
the smaller cells therefore expose fewer candidate boids despite requiring
more cell lookups. Empty-cell handling, cell-array size, sorting, population
density, and evolving clusters determine whether this tradeoff helps overall.

The bounded search additionally rejects cells whose boxes cannot intersect the
interaction sphere. Its extra arithmetic and branching have a cost. Shared
memory similarly trades cooperative loads and synchronization against repeated
neighbor reads, and sparse source cells can leave many target lanes inactive.
Compare each optimization against the corresponding unoptimized configuration
before attributing a change in performance to it.

## Evidence and limitations

The final source revision and SHA-256 hashes are recorded in
[source-manifest.json](../results/source-manifest.json); each measurement row
records that build revision. Later documentation/result commits do not change
the measured CUDA source. Plotting-tool hashes are recorded separately: the
block-size legend was moved outside the axes after measurement, with identical
numerical summary CSVs. Exploratory tuning runs are kept separately and are
not mixed into the final plots.

Retain the GPU, driver, toolkit, compiler, source revision, seed, timestep,
population, cell width, block size, repetition, and visualization settings with
the measurements. Performance conclusions apply to this GPU and these workloads.
Short CPU-reference comparisons check agreement on the tested states within a
stated tolerance; long chaotic trajectories need not remain bitwise identical after
changes in floating-point accumulation order.
