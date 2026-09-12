# CUDA Flocking

**University of Pennsylvania · CIS 5650 · Project 1**

[Didrik Wiig-Andersen](https://github.com/didrikwiigandersen)

![Fixed-camera animation of 100,000 GPU-simulated boids](images/flocking.gif)

![Screenshot of the flocking simulation](images/flocking.png)

Real CUDA/OpenGL captures: 100,000 boids, coherent grid, cell width 5, block size
128, seed 1, timestep 0.2. The camera stays fixed. The animation uses every fourth
frame from steps 1001–1597 at a 30 FPS source rate, resampled to a five-second
640×360 GIF at 20 FPS; colors encode velocity using the course shaders.
The screenshot is the middle captured frame at full resolution. Capture
and encoding run separately from benchmarks.
[Capture settings and asset hashes](results/media.json) record their provenance.

## Implemented features

- Naive all-pairs neighbor search.
- Scattered uniform grid: sort cell keys and particle indices, build cell ranges,
  then read neighbors indirectly from the original particle arrays.
- Coherent uniform grid: reorder positions and velocities into contiguous cell
  ranges before evaluating neighbors.
- **Shared-memory extra credit:** cooperatively load neighbor position/velocity
  tiles for targets from the same cell. For blocks divisible by 32, independent
  warp tasks share a block, each with its own memory slice and warp barriers.
  A warp vote skips cells none of its targets use. Other block sizes retain a
  block-cooperative fallback. Inactive target lanes participate in every barrier.
  The packed neighbor loop uses four-way unrolling.
- **Grid-looping extra credit:** derive per-axis cell bounds from the interaction
  radius and reject cell boxes outside the sphere. This also supports widths
  other than 5 and 10, such as 7.5.
- Runtime settings, headless and rendered benchmarks, CSV results, separate
  phase timing, and real-frame capture.

All backends use the assignment's three rules. Alignment adds the average
neighbor velocity without subtracting the boid's own velocity, as specified by
the course. Self-interaction is excluded by identity; distinct coincident boids
remain neighbors. Updates read previous-step velocities and clamp the new speed
to 1. Positions wrap at ±100; neighbor distances remain ordinary Euclidean.

Fixed search checks up to eight cells at width 10 and 27 at width 5. Grid indexing
uses x as the innermost coordinate. Corrected cell-plane comparisons prevent
floating-point boundary rounding from assigning a boid to a cell omitted by the
query. Directed rounding keeps the bounded box tests conservative while avoiding
expensive double-precision arithmetic inside the cell loop. Persistent IDs allow
comparison after coherent reordering.

## Build and run

Tested on **AWS g6.xlarge: NVIDIA L4 (SM 8.9, 23034 MiB), AMD EPYC 7R13
(4 vCPUs), Ubuntu 24.04.4, GRID 580.178.04, CUDA 12.8.1 / NVCC 12.8.93,
GCC 13.3**. The viewer uses an NVIDIA OpenGL 3.3 context. See
[hardware.json](results/hardware.json) and [AWS setup](docs/aws-setup.md).

Dependencies: CMake, a supported CUDA toolkit with CCCL, GLM, and—for the
viewer—GLFW 3, GLEW, and OpenGL development packages. On the tested workstation:

```sh
cmake -S . -B build-release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCCCL_DIR=/usr/local/cuda-12.8/targets/x86_64-linux/lib/cmake/cccl
cmake --build build-release --parallel 4
ctest --test-dir build-release --output-on-failure

./build-release/bin/cis5650_boids
./build-release/bin/cis5650_boids --mode shared --search bounded \
  --boids 100000 --cell-width 5 --block-size 32
```

Use the native NVIDIA Xorg desktop. Through SSH on the documented AWS machine,
prefix viewer commands with `~/cis5650/with-display`. Left-drag to orbit,
right-drag vertically to zoom, and Escape to exit. Both executables support
`--help`. Add `-DBOIDS_BUILD_VIEWER=OFF` for a build without OpenGL; headless
benchmarks and simulation tests do not need a display.

**CMake changes beyond the source list:** C++/CUDA 17; explicit or host-derived
CUDA architectures; separate simulation, options, benchmark, viewer, and test
targets; compiler/source metadata; optional OpenGL; isolated dependency include
paths; system GLM/GLFW/GLEW selection; runtime loading from the source shader
directory via `BOIDS_SHADER_DIR`; CTest; device debug/line information in
diagnostic builds; and a corrected GLFW 3 header fallback.
Performance and captures use Release.

## Correctness and GPU diagnostics

The project's validation suite passed
**22/22** tests on the L4. It includes a separately implemented CPU reference
and known-answer fixtures; this suite was not supplied by the course.
Maximum observed absolute differences: `3.81e-6` position and `4.17e-7` velocity. Both
extra-credit paths pass the same rules and boundary checks. Dense cells, partial
blocks, and block sizes through 1024 are covered. Compute Sanitizer reported
**zero errors** for memory, initialization, race, and synchronization checks;
racecheck also reported zero warnings.

```sh
scripts/validate_gpu.sh build-validation .local/validation
```

Untouched course projects passed real CUDA/OpenGL visual checks, and CUDA-GDB
stopped inside Project 0's device kernel. The [validation record](docs/validation.md)
links logs, fixtures, and tolerances. Sorting changes accumulation order, so long
chaotic trajectories need not remain bitwise identical.

## Performance methodology

Each configuration uses the same seed, timestep, world size, **50 warmup steps,
200 measured steps, and three fresh-state repetitions**. Graphs show medians
and observed min–max ranges. Headless CUDA-event time includes the **entire
simulation step**: keys, sorting, ranges, gathering, shared task construction,
velocity updates, and integration.

Rendered FPS includes simulation, CUDA/OpenGL buffer access, drawing, and buffer
swapping at 1280×720 with VSync disabled. It measures the server application,
not the desktop video stream. Phase instrumentation uses a separate pass.

The fixed 200³ world becomes denser as population grows; these measurements do
not establish linear asymptotic grid scaling at arbitrary densities. See the
[methodology](docs/benchmark-methodology.md) for timing boundaries and limitations.
[Source hashes](results/source-manifest.json), raw repetitions, command manifests,
and [Nsight captures](docs/profiling.md) make the measurements reviewable.

## Performance results

### Population and visualization

![Headless and rendered FPS as population increases](results/plots/count_scaling.png)

At 100,000 boids, width 10, and 128 threads per block:

| Measurement | Naive | Scattered | Coherent |
| --- | ---: | ---: | ---: |
| Headless simulation FPS | 21.9 | 1,222.5 | 4,874.6 |
| Rendered application FPS | 22.2 | 873.8 | 1,860.1 |

Naive search examines every other boid, so increasing population increases both
thread count and work per thread. Doubling from 50,000 to 100,000 boids increases
its median step time by 3.95×, close to the expected quadratic growth. Scattered
and coherent grids restrict candidate comparisons to nearby cells. Grid setup
and sorting overhead matter at small populations; at higher density, neighbor work
becomes more significant. Coherent storage handles those reads more efficiently.
Neither grid remains linear when population keeps increasing in a fixed world.
Shared-memory scaling is discussed below: its per-cell occupancy also determines
how many target lanes do useful work.

Visualization substantially limits the fast implementations: coherent drops from
4,875 headless steps/s to 1,860 rendered frames/s at 100,000 boids. At small
populations, graphics and buffer interoperability dominate and can reverse the
headless ranking. Naive's 100,000-boid rendered run is 1.1% faster than its
headless run; separate runs and unlocked clocks make run-to-run variation a
plausible explanation for that small reversal. The two timing modes have different boundaries, so
subtracting their medians does not isolate a precise rendering cost.

### Coherent versus scattered storage

![Separate phase profiles for the grid implementations](results/plots/phase_breakdown.png)

At 100,000 boids with width 10 and block size 128, coherent takes **0.205 ms/step**
versus **0.818 ms** for scattered and **45.573 ms** for naive. Ratios of these
medians give approximately **4.0×** and **222×** speedups. This is the expected
tradeoff: coherent gathering pays for an additional linear copy, then
neighbor loops read contiguous positions and velocities instead of following
sorted indices into the original arrays.

The separate profile supports that tradeoff. Scattered velocity evaluation costs
0.732 ms; coherent velocity evaluation costs 0.120 ms, while gathering adds only
0.0068 ms. At small populations the extra copy and grid setup account for a
larger fraction of the step, so the benefit is smaller. These phase measurements
come from the instrumented pass; headline FPS uses the uninstrumented pass.

### Block size and block count

![FPS across thread-block sizes](results/plots/block_size.png)

The lowest observed median step times in the width-10 sweep use these block sizes:

| Backend | 10,000 boids | 100,000 boids |
| --- | ---: | ---: |
| Naive | 32 | 1024 |
| Scattered | 64 | 512 |
| Coherent | 256 | 256 |
| Shared | 64 | 64 |

There is no universal best size. For naive at 10,000 boids, increasing the block
size from 32 to 1024 reduces the launch from 313 blocks to only 10; its step time
increases by 67%. Too few blocks limit parallel work across the GPU. At 100,000
boids, all-pairs arithmetic dominates and the entire size sweep spans only about
6% in step time. The best small-population choice does not remain best there.

For scattered and coherent grids, block size also affects key generation,
boundary detection, gathering, and integration; Thrust manages its own sort
launches. Scheduling granularity and the number of resident warps available to
hide memory latency are plausible causes of the observed differences. Their
full-step sweeps span roughly 15–18%, and some neighboring choices are close.
These are observed medians from three runs, not a universal tuning rule.

Shared uses one 32-target cell task per warp. Increasing block size packs more
independent tasks together, rather than expanding the target tile. At 100,000
boids and width 10, its reserved launch drops from 13,773 blocks at size 32 to
431 at size 1024, yet size 64 has the lowest observed median. The sweep spans
about 12%, showing that fewer blocks alone do not determine speed. See the
[block-count definitions](docs/benchmark-methodology.md#block-count-interpretation)
for the distinction between launched blocks, useful tasks, and `ceil(N/B)`.

### Cell width: 27 versus 8 cells

![Cell-width comparison for scattered and coherent grids](results/plots/cell_width.png)

| Backend | Boids | Width 10 / 8 cells (ms/step) | Width 5 / 27 cells (ms/step) |
| --- | ---: | ---: | ---: |
| Scattered | 10,000 | 0.099 | 0.108 |
| Coherent | 10,000 | 0.087 | 0.092 |
| Scattered | 100,000 | 0.818 | 0.605 |
| Coherent | 100,000 | 0.205 | 0.165 |
| Coherent | 1,000,000 | 6.284 | 2.891 |

Smaller cells cost more at 10,000 boids but help both grid implementations at
100,000. The coherent million-boid case gains approximately 2.17× from width 5.
Checking more cells can therefore be faster: away from boundaries, eight width-10
cells cover volume 8,000, whereas 27 width-5 cells cover only 3,375—about 58% less
candidate volume at uniform density. Fewer candidate boids can outweigh the
additional cell lookups.

The smaller-cell grid also allocates 74,088 cell entries instead of 10,648, nearly
seven times as many. At low density, extra lookups and metadata work outweigh
savings from the already short neighbor lists. At higher density, avoided
particle comparisons matter more. Coherent layout changes the cost per candidate,
so the scattered and coherent tradeoffs need not be identical.

### Shared-memory extra credit

![Matched shared/coherent and bounded/fixed speedups](results/plots/speedups.png)

The shared implementation has a density crossover. With width 5 and 128 threads
per block, it is still slower at two million boids but delivers a **1.071×
speedup at four million**—about 7% more simulation steps per second. The
corresponding bounded-search comparison reaches 1.078×.

| Boids | Coherent, fixed (ms/step) | Shared, fixed (ms/step) | Shared speedup |
| ---: | ---: | ---: | ---: |
| 2,000,000 | 9.434 | 9.745 | 0.968× |
| 4,000,000 | 33.210 | 30.906 | 1.071× |

Times are medians; speedups are medians of matched per-repetition ratios.
The complete graph retains the lower-density losses rather than showing only
the winning case. The separate [32-thread comparison](results/plots/speedups_block32.png)
checks how this tradeoff changes with another launch configuration.

Each packed warp processes up to 32 targets from one source cell and reuses
shared neighbor position/velocity tiles. Independent warp tasks share a block,
and the neighbor loop is unrolled four ways. At low density, sparse cells leave
many target lanes idle; task construction, staging, and synchronization cost
more than they save. In the initial uniform distribution, width-5 physical cells
average 15.6 boids at one million and 62.5 at four million. Higher occupancy and
longer neighbor lists amortize those costs and give the dense workload more
reuse. These are initial averages; flocking changes the occupancy distribution.
The coherent baseline already has substantial locality, so shared memory is
not automatically an improvement. These comparisons measure the completed
shared backend, including its task scheduling and unrolling. In the separate
four-million-boid fixed-search profile, velocity time falls from 29.844 to
27.597 ms, while task construction adds only 0.036 ms.

### Grid-looping extra credit

Bounded search derives the three index intervals from the interaction sphere
and rejects cell boxes outside it. It supports nonstandard widths such as 7.5,
with conservative rounding at boundaries. The right panel above compares it
with fixed search while keeping population, cell width, block size, seed, and
simulation interval equal.

At one million boids, width 10, and block size 128, bounded shared search improves
from 10.813 to 10.205 ms/step: a **1.060× paired-median speedup**. It is not a
consistent win: at 100,000 boids with width 5, bounded/fixed speedups are 0.907×
for coherent and 0.845× for shared. The dense width-5 cases are much closer to a
tie. Box tests and branches add work, and per-target culling can leave a warp
executing a cell loop because other lanes still need that cell. This explains
why fewer candidate comparisons need not produce a proportional speedup.
The general bounds remain useful for flexible cell widths even where their
runtime overhead outweighs the saved comparisons.

## Reproduce measurements and media

```sh
python3 scripts/benchmark.py --suite all \
  --headless-exe build-release/bin/boids_benchmark \
  --viewer-exe build-release/bin/cis5650_boids \
  --output-dir results/benchmarks/full \
  --warmup 50 --steps 200 --repetitions 3 --timeout 180 --profile

python3 scripts/benchmark.py --suite extras --block-size 32 \
  --extra-counts 250000,1000000 \
  --headless-exe build-release/bin/boids_benchmark \
  --output-dir results/benchmarks/block32 \
  --warmup 50 --steps 200 --repetitions 3 --timeout 180 --profile

python3 scripts/benchmark.py --suite extras --extra-cell-widths 5 \
  --extra-counts 2000000,4000000 \
  --headless-exe build-release/bin/boids_benchmark \
  --output-dir results/benchmarks/dense \
  --warmup 50 --steps 200 --repetitions 3 --timeout 180 --profile

scripts/plot_all.sh

./build-release/bin/cis5650_boids --mode coherent --boids 100000 \
  --cell-width 5 --block-size 128 --seed 1 --dt 0.2 --steps 1600 \
  --capture-start 1000 --capture-every 4 --capture-dir capture-frames/flocking
scripts/make_animation.sh capture-frames/flocking images
```

Run the mixed matrix from the NVIDIA desktop, or prefix its Python command with
the AWS display helper. `--dry-run` prints commands without executing them.
The runner retains raw CSVs, stdout/stderr, a command manifest, and failures.
Use a new output directory for another run. Plotting requires Python 3 and
Matplotlib; encoding requires FFmpeg. Large raw frames and profiler reports
remain outside Git.

`plot_all.sh` selects the populations and block sizes for each figure explicitly;
set `BOIDS_PYTHON` to use a Python virtual environment. The lower-level plotting
script accepts `--input`, `--plots`, `--modes`, `--searches`, `--boid-counts`, and
`--block-sizes` for further exploration. Speedup plots show medians of matched
repetition ratios, with their observed min–max ranges.

## References and review

- [Assignment](INSTRUCTION.md) and supplied recitation/CUDA/architecture/
  parallel-algorithms slides.
- [Course website](https://cis5650-fall-2026.github.io/) and
  [Linux setup](https://cis5650-fall-2026.github.io/setup-linux/).
- [Compute Sanitizer documentation](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html).

Built from the course starter. [The review guide](docs/review-guide.md) maps changed files and explains the
course's submission workflow. The [completion checklist](docs/completion-checklist.md)
maps every assignment requirement to its evidence. The owner reviews and controls
publication and submission.
