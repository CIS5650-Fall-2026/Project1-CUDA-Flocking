**University of Pennsylvania, CIS 5650: GPU Programming and Architecture, Project 1 - Flocking**

- Chen Cheng
  - [LinkedIn](https://www.linkedin.com/in/chen-andrew-cheng-34a133229/), [GitHub](https://github.com/ischencheng)
- Tested on: Windows 11, Intel Core i5-12500H, 16 GB RAM, NVIDIA GeForce RTX 2050 4096 MB (personal HONOR GLO-FX6P laptop)

![20,000 simulated boids, fixed camera](images/flocking.gif)

![Static screenshot of the same CUDA/OpenGL simulation](images/flocking.png)

Actual CUDA/OpenGL output: coherent grid, 20,000 boids, cell width 10, block size 128.
The recording starts after 700 simulation steps and samples every fifth step for
300 steps. GIF playback is 20 frames/s and is slowed down from the measured runtime.
Colors encode velocity, using the starter shader. [Full-resolution screenshot](images/flocking.png).

## Completed features

- Naive all-pairs Boids: cohesion, separation, alignment, speed clamping and wrapping.
- Scattered uniform grid: cell keys, Thrust key/value sort, exclusive cell ranges and indexed neighbor access.
- Coherent uniform grid: reorder positions and velocities together, then access cell data directly.
- Both 8-cell (width 2R) and 27-cell (width R) searches, selected at runtime.
- Extra credit: dynamic grid-loop bounds with sphere/cell rejection and variable cell widths.
- Extra credit: shared-memory neighbor tiles, dense-cell task splitting and a sparse-cell fallback.
- Configurable particle count, block size, simulation mode, finite runs and headless benchmarking.
- CPU reference checks, CUDA memory checking, repeatable performance plots and actual framebuffer capture.

## Tested environment

Personal HONOR GLO-FX6P laptop, Windows 11, Intel Core i5-12500H, 16 GB RAM,
NVIDIA GeForce RTX 2050 (4 GB, SM 8.6), driver 580.97. Tested on September 6, 2026.
CUDA 13.0.48, Visual Studio 2022 / MSVC v143, Windows SDK 10.0.26100.0,
CMake 3.30.0-rc3. Results are specific to this laptop and workload.

## Build and run

From this repository's root, in PowerShell:

```powershell
cmake --preset windows-vs2022
cmake --build --preset release
ctest --preset release
.\build\bin\Release\cis5650_boids.exe --mode coherent --boids 20000
```

Left drag rotates the camera, right drag zooms, and Escape exits. The default is
5,000 boids with the coherent grid, 128 threads/block, and width 2R.

```powershell
# Simulation only, no GLFW window or OpenGL interop
.\build\bin\Release\cis5650_boids.exe --headless --mode naive --boids 10000 --warmup 100 --frames 200
# Width R, checking 27 neighboring cells
.\build\bin\Release\cis5650_boids.exe --mode scattered --cell 1 --block 256 --boids 20000
# Rendered benchmark; CSV includes rendering and interop
.\build\bin\Release\cis5650_boids.exe --mode coherent --boids 10000 --frames 200
```

The scattered/coherent baselines accept `--cell 1` or `--cell 2`.
The `loop` and `shared` modes accept any finite multiplier from 0.5 through 4;
`--block` accepts multiples of 32 from 32 through 1024.
`--extent` selects the initial position range (+/-extent), from greater than 0
through 100. The wrapping domain remains +/-100 in all cases.

```powershell
# Extra credit: radius-derived traversal, with a non-special-cased cell width
.\build\bin\Release\cis5650_boids.exe --mode loop --cell 1.5 --boids 20000
# Extra credit: shared memory, dense initial conditions
.\build\bin\Release\cis5650_boids.exe --headless --mode shared --cell 1 --block 256 --extent 10 --boids 100000 --frames 200
```

`--frames 0` means interactive operation (headless defaults to 300 frames).
For other systems, configure with `cmake -S . -B build` and an appropriate generator;
Linux requires the GLFW, GLEW and GLM development packages, plus CUDA/CCCL.
The Windows preset specifically selects Visual Studio 2022 and CUDA 13.0.

### Build changes

`CMakeLists.txt` now imports `cuda-temp.props` on MSVC to put nvcc temporary files in
a local path without spaces, and registers the correctness test with CTest.
`CMakePresets.json` supplies Windows Release/Debug build and Release test presets.
The starter's architecture selection is retained. The bundled static OpenGL libraries
produce the same `LNK4098` runtime-library warning seen in the unmodified starter;
Release builds, tests and rendered runs succeed.

The viewer now uses `cudaGraphicsGLRegisterBuffer` and map/unmap resources instead
of legacy interop calls. It selects a CUDA device compatible with the OpenGL context,
disables VSync with `glfwSwapInterval(0)`, and draws exactly N indices (the starter
requested N+1). Shader creation now precedes camera-uniform updates.

## Implementation

All kernels and simulation ownership live in [src/kernel.cu](src/kernel.cu).
Radius R=5 for cohesion and alignment, separation radius=3; scales are 0.01, 0.1,
and 0.1 respectively. Velocity starts at zero, and the speed cap is 1.
The alignment rule follows the assignment's pseudocode without subtracting the
boid's own velocity. Neighbor comparisons use squared Euclidean distances with
strict inequalities and exclude the boid itself. Positions wrap at +/-100 using
the starter's semantics; boids across opposite faces are not treated as neighbors.

**Naive:** each thread reads all N positions/velocities and writes one new velocity.
All threads read the same old velocity buffer. Positions are updated only after
velocity computation, then velocity buffers swap. This prevents update-order races.

**Scattered:** each step labels the current positions with linear cell keys
`x + side * (y + side * z)`, sorts `(key, particle index)` with Thrust, resets cell
ranges to -1, and finds starts and exclusive ends. A thread walks only its nearby
occupied cells, using the sorted particle-index array to fetch positions/velocities.
Grid padding covers both wrapped faces. Range construction handles N=1, the last
occupied cell, empty cells and partially filled CUDA blocks.

**Coherent:** after building the same index grid, an extra kernel gathers positions,
velocities and stable IDs into matching sorted buffers. The velocity kernel reads
positions/velocities directly by sorted index. The new positions stay in sorted
order between frames; there is no scatter-back in the simulation. Stable IDs are
only for restoring original order when downloading test snapshots. Neighbor-cell
loops vary X fastest to follow linear cell order. Separate output storage prevents
reordering from overwriting unread input or mixing particle identities.

**8 versus 27 cells:** with width 2R, each coordinate checks the containing cell and
the adjacent cell on the nearer side of its center. The Cartesian product gives
8 cells. With width R, each coordinate checks its own cell plus both adjacent
cells, giving 27. Boundary ranges are clamped. Exact sphere-distance filtering
still happens for every candidate boid.

## Validation

```powershell
.\build\bin\Release\cis5650_boids.exe --test
compute-sanitizer --tool memcheck --error-exitcode 1 .\build\bin\Release\cis5650_boids.exe --test
```

**320 CPU/GPU comparisons passed, with five consecutive steps per case.**
Tests cover the three required implementations at widths R/2R and both extra-credit
implementations at widths 0.5R/R/1.5R/2R/3R, blocks of 32/128/256/1024,
and N=1/2/31/129/257. The independent CPU oracle computes actual distances and
separate rule accumulations. Dense fixtures exercise cell faces, coincident boids,
exact radii (3 and 5), just-inside-radius neighbors, wrapping and speed clamping.
The 257-boid case puts 250 boids in one cell to exercise shared-memory tiles,
multiple output tasks and partially filled tiles. Position/velocity components
must match within 0.0002 and remain finite.
Repeated initialization checks that grid origin and ownership reset correctly.
Grid checks verify occupied ranges, empty sentinels and complete particle coverage.

Compute Sanitizer checks and build verification are summarized below after the
extra-credit analysis. Both velocity buffers are initialized before the first step,
as required by the Fall 2026 starter.

## Performance methodology

All measurements use the Release executable. Each configuration runs in three
separate processes, with deterministic initial positions, 100 warm-up steps and
200 measured steps (dt=0.2). The 114 trials run serially in a seeded shuffled order
to reduce order bias. Plots use medians; the particle-count plots shade the trial
range. Fixed domain size means larger N also increases density. These runs measure
an early evolving flock, not an indefinitely settled distribution.

Simulation-only FPS is the reciprocal of total synchronized host wall time per
step. It includes cell-key generation, Thrust sorting, cell resets/range building,
reordering where applicable, velocity updates, position updates and launch overhead.
CUDA events also bracket the full batch in the default stream (`gpu_ms` in CSV);
this event span may include GPU idle intervals during host submission, and is not
a sum of separately profiled kernel durations.

Rendered runs use the same simulation step counts and include CUDA/OpenGL mapping,
VBO writes, drawing, swapping and final synchronization. The framebuffer is
1280x720 and the camera stays fixed. `gpu_ms=-1` denotes unmeasured GPU timing for
rendered runs. VSync is requested off; desktop compositing and driver behavior
can still affect rendering. Capture and image conversion are excluded from all
performance trials. GPU clocks/thermals and desktop activity are not locked.

Raw measurements: [results/benchmark.csv](results/benchmark.csv).

### Particle count and rendering

![Particle-count performance, with and without rendering](images/performance-count.png)

Median **simulation-only FPS**, block 128, width 2R:

| Boids | Naive | Scattered | Coherent |
| ---: | ---: | ---: | ---: |
| 1,000 | 8,006.8 | 15,817.3 | 13,247.2 |
| 5,000 | 1,419.9 | 7,040.6 | 6,332.1 |
| 10,000 | 443.4 | 6,378.3 | 6,320.1 |
| 20,000 | 113.3 | 4,444.0 | 5,850.1 |

Median **simulation + rendering FPS**, same configurations:

| Boids | Naive | Scattered | Coherent |
| ---: | ---: | ---: | ---: |
| 1,000 | 784.5 | 773.7 | 731.5 |
| 5,000 | 569.2 | 758.7 | 781.5 |
| 10,000 | 343.6 | 1,354.3 | 729.9 |
| 20,000 | 103.2 | 679.5 | 756.7 |

Naive performance drops rapidly because each of N boids examines N-1 others.
Doubling N from 10,000 to 20,000 increases step time about 3.91x, close to quadratic.
Grid methods cull distant candidates and scale much better over this tested range.
They are not guaranteed linear: sorting and grid setup cost time, and increasing
density raises the number of neighbors per boid. Highly clustered flocks can still
produce quadratic local work. At 20,000 boids, the coherent simulation is **51.6x**
faster than naive; with rendering included the measured speedup is **7.3x**.

At small N, rendering and interop largely obscure the simulation differences.
The rendered trial ranges are wide, and scattered at 10,000 has a non-monotonic
median. This is variability in the measured end-to-end pipeline, not evidence that
adding particles inherently speeds up rendering. Three short trials on an unlocked
laptop do not establish a precise rendered ranking between the two grid variants.
The headless results isolate the algorithm comparison more usefully.

### Block size and block count

![Block-size performance](images/performance-block.png)

At N=10,000, increasing block size from 32 to 64 raises naive FPS from 346.2 to
445.4. Block 128 is similar (443.4), while 512 falls to 293.5. The scattered grid
has its highest measured median at 128 (6,378.3); coherent peaks at 256 (6,825.0),
although 32 is close (6,719.7). The grid curves are comparatively flat and noisy;
these small differences are not a universal optimum.

Block count is derived as ceil(N/blockSize), not tuned independently: sizes
32, 64, 128, 256 and 512 launch 313, 157, 79, 40 and 20 blocks respectively for
10,000 particles. Larger blocks reduce scheduling units; smaller ones can leave
fewer useful warps per resident block. Register usage, available parallelism,
partially filled blocks and variation in neighborhood work all influence the
balance. These are plausible explanations, not measured occupancy conclusions;
no hardware-counter profiling is claimed. The parameter controls our kernels,
not Thrust's internal launch configuration.

### Does coherence help?

At 20,000 boids, coherence increases simulation FPS from 4,444.0 to 5,850.1:
**31.6% higher throughput**, or about **24.0% less time per step**. This is the
expected benefit of nearby threads accessing contiguous neighbor data and reducing
scattered gathers. Reordering itself costs a kernel and extra memory traffic;
coherent is slower at 1,000 and 5,000, and essentially tied at 10,000. Sorting and
launch overhead limit the advantage when neighbor-search work is small. The
implementation uses packed `glm::vec3` arrays, not a structure-of-arrays design,
so coherence improves locality without guaranteeing ideal memory transactions.

### Cell width: 8 versus 27 neighbors

![Cell-width comparison](images/performance-cells.png)

At N=20,000 and block 128:

| Method | Width 2R / 8 cells (ms) | Width R / 27 cells (ms) | Time increase |
| --- | ---: | ---: | ---: |
| Scattered | 0.2250 | 0.2520 | 12.0% |
| Coherent | 0.1709 | 0.1903 | 11.3% |

The smaller cells are slower in this workload, but counting cells alone does not
explain the result. Eight cells of width 2R cover 64R^3 of candidate volume;
27 cells of width R cover only 27R^3. With uniform density, smaller cells can
therefore reduce candidate boids substantially. However, they require more cell
range lookups, and the padded grid grows from 10,648 to 74,088 cells, increasing
the cost of clearing the two range buffers every step. Sorting keys also span a
larger domain. At this density and GPU, the aggregate costs outweigh the reduced
candidate volume. Denser workloads or a different grid-reset implementation may
change the tradeoff; these measurements do not establish that 27-cell search is
always slower.

## Extra credit

### Grid-looping optimization

The `loop` mode computes an inclusive cell-index interval independently for each
axis from `floor((position - gridMin - R) / cellWidth)` through
`floor((position - gridMin + R) / cellWidth)`, clamped to the grid. It iterates
these intervals without hard-coded 8-cell/27-cell branches. A point-to-cell AABB
distance test skips cells whose closest point lies outside the radius. Tangent
cells are retained conservatively, and the final boid-distance comparison remains
strict. This handles intermediate widths and widths smaller than R. The search
still uses a sorted coherent grid, so comparisons isolate the traversal change.

### Shared-memory optimization

The `shared` mode uses the same coherent grid and radius-aware search. For output
cells with at least 64 boids, a task-building kernel splits the cell into output
chunks of at most `blockSize` boids. Persistent blocks take these tasks from a GPU
queue. Splitting prevents a dense cell from occupying only one CUDA block.

For each candidate neighbor cell, the block cooperatively loads a tile of positions
and velocities into shared memory. The six float arrays use `24 * blockSize` bytes:
6 KiB at the measured block size of 256. All active outputs reuse that tile,
replacing repeated global gathers with shared-memory reads. A block-wide vote
skips cells needed by no output lane. All lanes, including inactive output lanes
and partially filled tile lanes, participate in every barrier. A barrier protects
the tile before reuse and task bounds before fetching the next task.

Cells with fewer than 64 output boids use the direct coherent traversal, because
they cannot amortize tile synchronization. The direct and shared kernels write
disjoint output sets. The queue, fallback and synchronization costs are included
in the timings; this is not a kernel-only speedup claim.

### Extra-credit measurements

The extra-credit suite contains **90 serial trials**, three per configuration,
with 100 warm-up steps and 200 measured steps, Release, block 256. Scaling and
speedup plots use cell width R. Both the standard (+/-100) and dense (+/-10)
initial distributions use identical deterministic seeds across all compared modes.
The dense initial distribution evolves during warm-up and measurement; this is
not a frozen neighbor-search microbenchmark. The wrapping domain is always +/-100.
All grid construction, sorting, data reordering, fallback kernels, task scheduling,
velocity updates and position updates are included. Raw data is in
[results/extra-credit.csv](results/extra-credit.csv).

![Extra-credit scaling across standard and dense distributions](images/extra-credit-scaling.png)

Median milliseconds per simulation step, **cell width R, block 256**:

| Initial extent | Boids | Coherent | Dynamic loop | Shared |
| --- | ---: | ---: | ---: | ---: |
| +/-100 | 5,000 | 0.1583 | 0.1619 | 0.1675 |
| +/-100 | 20,000 | 0.1857 | 0.1944 | 0.2353 |
| +/-100 | 50,000 | 0.3420 | 0.3052 | 0.3597 |
| +/-100 | 100,000 | 0.5248 | 0.5660 | 0.5839 |
| +/-10 | 5,000 | 0.1544 | 0.1506 | 0.1871 |
| +/-10 | 20,000 | 0.2753 | 0.2761 | 0.3536 |
| +/-10 | 50,000 | 1.5315 | 1.4886 | 1.6403 |
| +/-10 | 100,000 | 7.0439 | 6.7281 | 6.5029 |

![Speedup relative to the matching coherent baseline](images/extra-credit-speedup.png)

For **100,000 densely initialized boids**, shared memory reduces step time from
7.0439 to 6.5029 ms: **1.083x throughput (8.3% faster)**, or **7.7% less time**.
Relative to `loop`, which already applies the same dynamic-bounds/cell-rejection
logic, shared memory achieves **1.035x throughput (3.5% faster)**. This comparison
separates shared tiling/scheduling from the traversal optimization.
The gains are modest: the baseline already has coherent data and cache reuse.
These are medians of three trials, not statistically established universal speedups.

The shared variant is slower for the smaller and standard-density cases. The
extra queue-building and dispatch costs remain even when most cells use the sparse
fallback, while dense-cell tiling also adds barriers and shared-memory traffic.
There must be enough repeated neighbor work for the reused tile to pay for those
costs. The 64-boid threshold is a simple heuristic rather than an auto-tuned optimum.

Dynamic looping improves the standard 50,000-boid median by **12.1%** and the dense
100,000-boid median by **4.7%** relative to the matching coherent baseline, but is
slower in some other cases. Radius-derived bounds and cell rejection save candidate
checks; their arithmetic and branching add work. The balance depends on occupancy,
cell width and the evolving flock distribution. Trial variability also limits the
interpretation of small differences.

![Performance with continuously configurable cell width](images/extra-credit-cell-width.png)

At 50,000 dense boids, the dynamic-loop times for widths
0.5R/R/1.5R/2R/3R are **1.3733/1.4886/3.5907/3.9981/8.7580 ms**.
The same code handles every width without a fixed 8/27-cell switch. Smaller cells
reduce candidate boids per cell, but require more cell lookups and a larger grid
reset. Large cells retain many false candidates. Within this measured sweep 0.5R
is fastest; this does not prove that smaller cells always help or establish an
optimum outside the tested widths.

### Final validation

- Release and Debug: 320 CPU-reference cases, five steps each.
- Compute Sanitizer memcheck: the complete 320-case suite, zero errors.
- Racecheck: five shared-mode steps, 1,025 boids, extent 6, width R, block 128;
  zero errors or warnings. This exercises mixed sparse/dense cells and partial tasks.
- Synccheck: five shared-mode steps, 257 boids, extent 1, width 1.5R, block 128;
  zero errors. This exercises a dense cell and partially filled output/neighbor tiles.
- Both extra-credit modes are also run through the CUDA/OpenGL viewer.

The synchronization tests are targeted runs, not a claim that every possible
input was checked for races. They can be reproduced with:

```powershell
compute-sanitizer --tool memcheck --error-exitcode 1 .\build\bin\Release\cis5650_boids.exe --test
compute-sanitizer --tool racecheck --error-exitcode 1 .\build\bin\Release\cis5650_boids.exe --headless --mode shared --boids 1025 --extent 6 --cell 1 --block 128 --warmup 0 --frames 5
compute-sanitizer --tool synccheck --error-exitcode 1 .\build\bin\Release\cis5650_boids.exe --headless --mode shared --boids 257 --extent 1 --cell 1.5 --block 128 --warmup 0 --frames 5
```

## Reproduce plots and animation

With Python, Matplotlib and Pillow installed:

```powershell
python scripts/benchmark.py
# Replot saved CSV without repeating the trials
python scripts/benchmark.py --plot-only
python scripts/extra_credit.py
python scripts/extra_credit.py --plot-only
.\build\bin\Release\cis5650_boids.exe --mode coherent --boids 20000 --warmup 700 --frames 300 --capture build/capture
python scripts/make_media.py
```

For an isolated installation on this machine, the plotting dependencies can go in
`build/python-packages`; set `PYTHONPATH` to that directory before invoking Python.
The simulation itself has no Python dependency.

Source assignment: [CIS5650-Fall-2026/Project1-CUDA-Flocking](https://github.com/CIS5650-Fall-2026/Project1-CUDA-Flocking),
with original instructions preserved in [INSTRUCTION.md](INSTRUCTION.md).
