# CUDA Boids Flocking

**University of Pennsylvania — CIS 5650: GPU Programming and Architecture, Project 1**

![Boids screenshot](results/boids-experiments-20260905-120048/media/boids-screenshot.png)

![Boids animation with a fixed camera](results/boids-experiments-20260905-120048/media/boids-fixed-camera.gif)

Coherent uniform grid, 5,000 boids, 8-cell search, and 128 threads per block. The screenshot and animation show actual OpenGL output and were captured separately from the timing experiments. The GIF contains 150 consecutive simulation steps, played at 25 FPS for six seconds; its playback rate is not a benchmark result.

**Author:** Qingyao Tian

## Implemented features

This project implements the course's cohesion, separation, and alignment rules in CUDA, then compares three ways of finding neighboring boids.

Cell ranges use `[start, end)` intervals, with empty cells reset each step. Distance checks use the individual rule radii of 5, 3, and 5. Positions wrap at the scene boundaries, while neighbor distances use ordinary Euclidean differences; there is no additional neighbor search across opposite faces of the scene.

The fixed grid search supports two compile-time configurations. With maximum interaction radius `R = 5`, the 8-cell version uses cell width `2R = 10` and chooses the current cell plus one neighboring cell on each axis according to the boid's position within the cell. The 27-cell version uses width `R = 5` and searches the current cell and both adjacent cells on each axis. Both perform exact per-rule distance checks on the resulting candidate particles.

The project also includes a headless benchmark and a fixed-frame visualized benchmark. Grid-looping extra credit adds dynamic search bounds and configurable cell width. Shared-memory extra credit adds a tiled Coherent kernel and a grouped-global control for fixed 27-cell search.

## Test environment

| Item | Configuration |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4070 Laptop GPU, compute capability 8.9, 8GB VRAM |
| CPU | Intel Core i7-14650HX |
| OS | Windows 11 |
| Collection date | September 5, 2026 |

## Benchmark methodology

Experiments use **Release**, a fixed scene and seed, `dt = 0.2`, 100 warmup steps/frames, and 500 measured steps/frames. Plots show **medians of five repeats**, with min–max error bars where shown. Visualization uses a fixed camera and a 1280 × 720 framebuffer; media capture is separate from timing.

Headless throughput measures complete simulation steps; visualized FPS includes the full viewer path. Speedup is baseline median time divided by candidate median time; values above 1 favor the candidate.

Broad repeat ranges, especially with visualization, limit conclusions about small differences. Hardware explanations below are hypotheses, without per-kernel profiling. The application requested VSync off; driver overrides were not independently confirmed. [Full measurement details](BENCHMARK.md).

## Performance analysis

### 1. Boid count

*Without visualization; block size 128.*

![Simulation throughput versus boid count without visualization](results/boids-experiments-20260905-120048/figures/A-headless-fps-vs-boids.png)

- **Naive** loses throughput most strongly. Scanning all other boids gives quadratic neighbor-check work, though GPU time need not follow an exact quadratic curve.
- **Scattered grid** scales better by restricting candidate checks to nearby cells. Sorting and increasing cell occupancy still contribute work.
- **Coherent grid** has the highest throughput at the largest population with 8-cell search. Reordering can improve locality, although the curve is not monotonic.

Fixed scene volume means density also increases. Both 27-cell variants slow sharply at the largest case, with wider repeat ranges; the specific bottleneck remains unresolved.

*With visualization; block size 128.*

![Complete frame throughput versus boid count with visualization](results/boids-experiments-20260905-120048/figures/A-visualized-fps-vs-boids.png)

Naive and Scattered-8 FPS decrease with population, while Coherent-8 changes little between the two largest cases. Both 27-cell variants fall at the largest case. At larger populations, grid implementations outperform Naive, but viewer overhead reduces their relative speedups and greater variability makes their ordering less conclusive.

### 2. Block size and block count

*Without visualization; 10,000 boids.*

![Simulation throughput versus CUDA block size](results/boids-experiments-20260905-120048/figures/B-headless-fps-vs-block-size.png)

Both 8-cell implementations have their highest observed median at 128 threads. Naive and Scattered-27 favor 64, while Coherent-27 performs similarly at 64 and 256. Larger blocks are therefore not consistently faster.

For particle kernels, `block count = ceil(N / block size)`; grid-reset kernels use cell count instead of `N`. These experiments change block count through block size. Larger blocks leave the underlying work unchanged but alter scheduling and resource use, while neighbor-loop lengths vary. Thrust's internal launches are separate.

### 3. Coherent versus scattered grid

*Block size 128. Baseline: Scattered; candidate: Coherent.*

![Coherent grid speedup relative to scattered grid](results/boids-experiments-20260905-120048/figures/A-coherent-speedup.png)

Coherent improves the headless 8-cell results at larger populations, but does not win consistently at small populations or with 27 cells. Visualized comparisons are mixed and more variable.

The larger 8-cell case matches the expected benefit: grouping positions and velocities by cell removes candidate-index indirection and can improve locality. Each step also pays for reordering, so improved access must outweigh that extra work.

### 4. Cell width: 8 versus 27 cells

*Block size 128. Baseline: 8 cells; candidate: 27 cells.*

![27-cell speedup relative to 8-cell search](results/boids-experiments-20260905-120048/figures/A-grid27-speedup.png)

At block size 128, 8-cell search wins every headless comparison. However, the block-size plot shows cases where 27 cells perform better, and visualized Coherent results also change ordering. Neither configuration is universally faster.

Halving cell width can reduce unnecessary particle checks: under uniform density away from boundaries, candidate volume falls from `8 × (2R)^3` to `27 × R^3`. However, more cell-range lookups and a larger grid increase traversal and per-step clearing work. Performance depends on this balance and particle distribution—not simply the number of neighboring cells.

### 5. Extra credit: Grid-Looping

Both grid implementations can derive per-axis cell bounds from `p - R` and `p + R`, then loop through the resulting range. This removes the fixed 8/27-cell restriction and supports other cell widths. Bounds use double-precision arithmetic and are clipped to the grid; candidate particles still undergo the original per-rule distance tests.

Numerical validation against Naive passed for both fixed presets and dynamic widths **10, 5, 7.5, and 2.5**, including boundary cases and repeated updates. Width 2.5 exercised searches of up to 125 cells. [Validation and reproduction details](results/grid-looping-20260905/MATERIALS.md).

*Headless; block size 128. A new collection interleaved all configurations in random order over five rounds, using the same warmup and measurement lengths as above.*

![Grid-Looping performance at matched widths and across cell widths](results/grid-looping-20260905/figures/grid-looping.png)

At matched widths, dynamic search is generally similar or slightly slower, with a few faster medians; it shows **no consistent speedup**. Computing bounds adds work while widths 10 and 5 select similar candidate ranges to the fixed presets. At 10,000 boids, width 2.5 is slowest for both algorithms, while Coherent changes little across widths 5–10. Smaller cells reduce occupancy but increase cell traversal and grid-clearing work, so flexibility does not guarantee higher throughput. Small differences should be interpreted alongside the repeat ranges.

### 6. Extra credit: Shared Memory

The optional Coherent kernel groups up to 32 queries from the same cell into one warp. Lanes cooperatively load neighbor positions and old velocities into shared-memory tiles, with warp synchronization before reading and reusing each tile. Task creation is fused with data reordering. This path supports **fixed 27-cell search, width 5**; the original kernels remain available. [Configuration and implementation details](BENCHMARK.md#shared-memory-comparison).

All five tested configurations passed numerical checks against Naive, including partial query/tile groups, dense cells, boundaries, and repeated updates. The three shared tile sizes also passed Compute Sanitizer memory, race, and synchronization checks. [Validation and raw materials](results/shared-memory-20260905/MATERIALS.md).

*Headless; block size 128; 1,000–100,000 boids. Five independent repeats per configuration, interleaved in random order; timings include task setup and the entire simulation step.*

![Shared-memory performance and grouped-global control](results/shared-memory-20260905/figures/shared-memory.png)

At 20,000 boids, shared tile 32 is **1.59× faster than the original Coherent kernel**, but the grouped-global control reproduces this benefit. Tile 32 is only **0.98–1.03×** the matched grouped-global control across the tested populations, showing no consistent additional benefit from shared memory itself. Other populations are slower than the original kernel; at 100,000 boids, tile 32 reaches only 0.24× its throughput. Larger tiles do not consistently improve results.

Sparse cells can leave many query lanes inactive, while staging, synchronization, and task setup add work. These costs can outweigh data reuse; cache effects and the changing particle distribution need profiling to separate. The original kernel's nonmonotonic curve is left visible rather than assuming that higher population must always take longer. Shared memory is therefore an optional comparison path, not the default.

## Build and run

From the repository root with an existing configured build directory:

```powershell
cmake --build build --config Release --target cis5650_boids cis5650_boids_benchmark --parallel 2
if ($LASTEXITCODE -ne 0) { throw 'Release build failed' }
Push-Location .\build
try { .\bin\Release\cis5650_boids.exe }
finally { Pop-Location }
```

The viewer runs from `build` to locate its shaders. See [first-time setup](BENCHMARK.md#first-time-setup) for configuration and dependencies, and [BENCHMARK.md](BENCHMARK.md) for algorithm selection and measurement commands.

**CMake changes:** Added the headless benchmark target and CUDA Runtime dependency, shared block-size/grid-search/width/kernel/tile overrides, an optional numerical-validation target, visualized benchmark sources, and build-configuration metadata. The benchmark uses the viewer's CUDA architecture setting; project configuration still checks the existing graphics dependencies. Details are documented in [BENCHMARK.md](BENCHMARK.md#cmake-changes).

## Data and supporting materials

[Raw data, figures, and collection records](results/boids-experiments-20260905-120048/MATERIALS.md) · [Summary statistics](results/boids-experiments-20260905-120048/summary/summary.csv) · [Speedup comparisons](results/boids-experiments-20260905-120048/summary/speedups.csv)
