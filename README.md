**University of Pennsylvania, CIS 5650: GPU Programming and Architecture,
Project 1 - Flocking**

* Weike Qian
* Tested on: Windows 11, i9-13980HX @ 2.20GHz 32GB, RTX 4080 Laptop GPU 12GB (Personal Machine)

![Boids flocking](images/boids.gif)

![Boids screenshot](images/screenshot.png)

5,000 boids, coherent uniform grid. Naive, scattered grid and coherent grid are all
implemented; the coherent grid additionally uses the grid-looping optimization.

## Performance Analysis

All measurements are taken in Release with V-Sync off, 3 runs per configuration
reporting the median, timed with CUDA events over simulation steps 101-300.
The GPU is driven to its boost clock before timing starts, since it idles at
255 MHz and needs ~0.7 s of load to reach 2490 MHz.

### Framerate vs. number of boids

![Framerate vs boid count, visualization off](images/perf_boids_novis.png)
![Framerate vs boid count, visualization on](images/perf_boids_vis.png)

| N | Naive | Scattered | Coherent |
|---:|---:|---:|---:|
| 1,000 | 7,610 | 19,731 | 19,962 |
| 10,000 | 740 | 8,638 | 9,494 |
| 50,000 | 99 | 2,966 | 6,680 |
| 100,000 | 24 | 896 | 4,634 |
| 200,000 | 7 | 292 | 2,331 |
| 1,000,000 | - | 14 | 164 |

* **All three get slower with more boids, but only past a threshold.** Fitting the
  log-log slope of frame time vs. N, naive sits at slope **1.0 below 25,000 boids**
  and only reaches **2.0 above 50,000**. At N = 1,000 the kernel launches 8 blocks
  onto 58 SMs, so most of the GPU is idle and extra work is absorbed for free.
  Asymptotic complexity only governs behavior once the device is saturated.
* **The grid versions are nearly flat until 25,000**, then approach slope 1 -
  linear, as expected when each boid checks a bounded neighborhood.
* **Above 200,000 the grid versions exceed slope 1.** The scene volume is fixed at
  200³, so raising N raises density and each boid genuinely has more neighbors.
  Cost per boid grows with N, so total cost grows faster than N.
* **With visualization on, every curve saturates near 1,400 fps.** At N = 1,000 the
  simulation costs ~0.05 ms while the window, VBO mapping, draw call and swap cost
  ~0.7 ms, so 93% of the frame is not simulation. This is why the simulation
  numbers above are measured with no OpenGL context at all.

### Framerate vs. block size

![Block size sensitivity](images/perf_blocksize.png)

Measured at N = 50,000, relative to each mode's own best block size:

| Block size | Naive | Scattered | Coherent |
|---:|---:|---:|---:|
| 32 | **1.46x slower** | 1.10x | 1.15x |
| 64 | 1.02x | 1.01x | 1.01x |
| 128 | 1.02x | 1.02x | 1.06x |
| 256 | 1.11x | 1.00x | 1.02x |
| 512 | 1.01x | 1.04x | 1.00x |
| 1024 | 1.00x | 1.00x | 1.03x |

* **Everything from 64 upward is within a few percent; 32 is the only real cliff.**
  Block count is not the cause - the grid is sized to cover N either way, so the
  total thread count is identical.
* **The cause is the resident-block limit per SM.** On compute capability 8.9 an SM
  holds at most **24 blocks** and **1536 threads**. With 32-thread blocks the block
  limit binds first: `24 x 32 = 768` resident threads, a hard **50% occupancy
  ceiling**. At 64 threads per block, `24 x 64 = 1536` reaches 100%.
* Occupancy is what hides memory latency: when a warp stalls on a load the
  scheduler needs another resident warp to switch to. Half the warps means half the
  latency hiding, which hurts naive most (1.46x) since it streams the most memory
  per thread.
* Above 64 the curve is flat because occupancy is already at the ceiling and none
  of these kernels use enough registers or shared memory to become the new
  binding constraint. Differences above 64 are within run-to-run noise.

### Coherent vs. scattered uniform grid

| N | Scattered | Coherent | Speedup |
|---:|---:|---:|---:|
| 1,000 | 19,731 | 19,962 | 1.01x |
| 10,000 | 8,638 | 9,494 | 1.10x |
| 50,000 | 2,966 | 6,680 | 2.25x |
| 200,000 | 292 | 2,331 | **7.99x** |
| 1,000,000 | 14 | 164 | **11.9x** |

* **Yes, it improved performance - far more than expected.** I anticipated a flat
  1.5-2x from removing one indirection, not 12x from a change that does strictly
  more total work (an extra full pass reshuffling N positions and velocities).
* **The mechanism is memory coalescing.** The GPU services memory in 32-byte
  sectors and merges a warp's 32 loads into as few transactions as possible. In the
  scattered version `pos[particleArrayIndices[i]]` gives 32 lanes 32 unrelated
  addresses, so up to 32 separate transactions each return 32 bytes of which 12 are
  used. In the coherent version a cell's boids are physically adjacent, so the same
  loop reads consecutive addresses and the transactions merge.
* **The gap widens with N because the costs scale differently.** Wasted bandwidth
  is proportional to the number of neighbor reads, while the reshuffle is one pass
  proportional to N. Higher density means more neighbor reads per boid but the same
  single reshuffle, so the fixed cost is amortized against a growing benefit. At
  N = 1,000 the reshuffle almost exactly cancels the gain; at N = 1,000,000 it is
  nearly pure profit.

### 27 vs. 8 neighboring cells

![8-cell vs 27-cell](images/perf_cellwidth.png)

Ratio of 27-cell time to 8-cell time; below 1.00 means 27 cells is faster:

| N | Scattered | Coherent |
|---:|---:|---:|
| 10,000 | 1.32 | 1.11 |
| 50,000 | 0.80 | 1.03 |
| 200,000 | **0.52** | **0.65** |
| 1,000,000 | **0.44** | **0.36** |

* **At large N, checking 27 cells is up to 2.8x faster than checking 8.** The number
  of cells costs nothing; the number of *boids examined* does, and that is set by
  the searched **volume**.
* With neighborhood radius `r`: the 8-cell scheme uses cells of width `2r` and
  searches `8 x (2r)³ = 64r³`; the 27-cell scheme uses width `r` and searches
  `27 x r³ = 27r³`. **The 27-cell scheme searches 42% of the volume**, so at uniform
  density it examines roughly 42% as many candidates. Both fully contain the
  radius-`r` sphere (volume `4.19r³`) - they just bound it with different tightness.
* **Small N reverses this** (1.32x slower at N = 10,000) because finer cells pay
  per-cell overhead more often. Each cell visited costs a start-index lookup and a
  branch whether or not it holds anything, and at N = 10,000 the 27-cell grid has
  74,088 cells holding **1.7 boids per non-empty cell** - the loop is dominated by
  cell bookkeeping, not distance tests. `kernResetIntBuffer` also clears 74,088
  entries per frame instead of 10,648.
* **The crossover is around N = 25,000-50,000**, i.e. where cells stop being mostly
  empty. The right cell width is a function of density, not a constant.

## Extra Points

### Grid-looping optimization

The searched cell range is derived from the axis-aligned bounding box of the
influence sphere instead of a hard-coded 8 or 27 cells:

```cpp
glm::ivec3 lo = gridCellOf(thisPos - glm::vec3(maxRuleDistance), ...);
glm::ivec3 hi = gridCellOf(thisPos + glm::vec3(maxRuleDistance), ...);
```

* The same kernel handles any cell width with no code change, which made the
  27 vs. 8 cell experiment above a one-constant comparison.
* Cells are iterated with x innermost, matching the layout of `gridIndex3Dto1D`,
  so consecutive cell lookups are adjacent in memory.

### The sort optimization

Per-stage CUDA event timing of one step, coherent grid, 27 cells:

| Stage | N = 50,000 | N = 60,000 |
|---|---:|---:|
| computeIndices | 0.008 ms (1%) | 0.009 ms (4%) |
| **sort** | **0.518 ms (84%)** | **0.121 ms (55%)** |
| resetCells | 0.012 ms (2%) | 0.009 ms (4%) |
| identifyCells | 0.014 ms (2%) | 0.009 ms (4%) |
| reshuffle | 0.016 ms (3%) | 0.018 ms (8%) |
| velocity | 0.047 ms (8%) | 0.050 ms (23%) |
| updatePos | 0.004 ms (1%) | 0.005 ms (2%) |

* I found this while chasing non-monotonic curves - N = 50,000 measured *slower*
  than N = 200,000, reproducibly, with near-identical grid occupancy
  (`maxPerCell` 7 vs. 7). Every kernel is essentially identical between the two
  columns; the entire difference is inside the sort.
* Half a millisecond to sort 50,000 integers is not sorting, it is allocation:
  `thrust::sort_by_key` allocates its temporary buffer with `cudaMalloc` on **every
  call**, and whether that is served from the existing pool depends on the
  process's allocation history. The "slow" N moved between runs of the same binary.
* **The uniform grid worked so well that the scaffolding became the bottleneck.**
  The neighbor search this project is about accounts for only 8-23% of the frame.

### Replacing the sort with CUB

![Sort implementation comparison](images/perf_sort.png)

```cpp
gridIndexBits = 1;
while ((1 << gridIndexBits) < gridCellCount) { gridIndexBits++; }   // 17, not 32

cub::DeviceRadixSort::SortPairs(dev_sortTemp, dev_sortTempBytes,
    dev_particleGridIndices, dev_particleGridIndicesAlt,
    dev_particleArrayIndices, dev_particleArrayIndicesAlt,
    numObjects, 0, gridIndexBits);
```

* Scratch space is allocated once in `initSimulation`, removing the per-call
  `cudaMalloc` entirely.
* Cell indices span `[0, gridCellCount)`, so the radix sort only needs 17 bits
  instead of 32 - one fewer pass over the data.
* Median speedup over `thrust::sort_by_key` is 1.0-1.5x, but **the medians
  understate it**: individual Thrust runs ranged from 0.17 ms to 1.21 ms for the
  *same* configuration, while CUB runs were stable to a few percent. The advantage
  shrinks at N = 1,000,000, where the sort genuinely is large and the fixed
  allocation cost stops dominating.

### CMakeLists.txt modification

The provided PRE_BUILD step copies the shaders to `${CMAKE_BINARY_DIR}/shaders`, but
the executable is built into `build/bin/<config>/` and loads shaders relative to the
working directory. Running the executable directly failed with
`Unable to open file shaders/boid.vert.glsl`; it only worked when launched from
Visual Studio, which sets the working directory to `build/`. A POST_BUILD step now
also copies the shaders next to the executable:

```cmake
add_custom_command(
    TARGET ${CMAKE_PROJECT_NAME}
    POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_SOURCE_DIR}/shaders
        $<TARGET_FILE_DIR:${CMAKE_PROJECT_NAME}>/shaders
    )
```

The source file list is untouched; no other CMake change was made.
