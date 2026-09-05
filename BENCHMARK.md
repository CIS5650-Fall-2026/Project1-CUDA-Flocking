# Boids benchmark guide

The project provides two measurement programs. `cis5650_boids_benchmark` measures complete simulation steps without a window; `cis5650_boids --benchmark` measures complete frames with visualization. Both use the same CUDA simulation in `src/kernel.cu`.

See the [project report](README.md) for performance comparisons and the [experiment materials](results/boids-experiments-20260905-120048/MATERIALS.md) for the recorded experiment matrix, raw data, figures, and analysis commands.

## First-time setup

The commands below use PowerShell from the repository root. The recorded Windows setup uses Visual Studio 2022 with C++ build tools, CUDA Toolkit 12.9, and CMake 3.31. Windows graphics dependencies are provided under `external`; project configuration also requires OpenGL and CUDA's CCCL package.

Configure and build both programs in Release:

```powershell
$cudaToolkitRoot = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9'
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -T "cuda=$cudaToolkitRoot" "-DCCCL_DIR=$cudaToolkitRoot/lib/cmake/cccl" "-DBOIDS_GRID_NEIGHBOR_COUNT=" "-DBOIDS_BLOCK_SIZE=" -DBOIDS_GRID_LOOPING=0 "-DBOIDS_GRID_CELL_WIDTH=" -DBOIDS_COHERENT_KERNEL=0 -DBOIDS_SHARED_TILE_SIZE=32
if ($LASTEXITCODE -ne 0) { throw 'CMake configuration failed' }

cmake --build build --config Release --target cis5650_boids cis5650_boids_benchmark --parallel 2
if ($LASTEXITCODE -ne 0) { throw 'Release build failed' }
```

Adjust the toolkit path to match the installation. The explicit CUDA toolset path lets Visual Studio find the toolkit's build integration. Disabling Grid-Looping, selecting the global Coherent kernel, and clearing the grid/block overrides selects the source defaults: fixed 8-cell search and 128 threads per block. The unused shared tile setting defaults to 32. If `build` was configured with a different generator or toolset, use a new build directory and substitute that directory in subsequent commands.

For later source changes, rerun the build command. Use **Release** for performance comparisons: this project's Debug and RelWithDebInfo configurations enable CUDA device debugging with `-G`.

Check the available options without initializing CUDA or opening a window:

```powershell
.\build\bin\Release\cis5650_boids_benchmark.exe --help
.\build\bin\Release\cis5650_boids.exe --help
```

For normal interactive visualization, start the viewer from `build` so it can find the copied `shaders/` directory:

```powershell
Push-Location .\build
try { .\bin\Release\cis5650_boids.exe }
finally { Pop-Location }
```

## Headless benchmark

This program creates no OpenGL window, loads no shaders, and performs no VBO mapping. The example collects five independent repeats for each algorithm and saves them in a new results directory:

```powershell
$headlessOutputDir = Join-Path (Get-Location) ('results\headless-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $headlessOutputDir -ErrorAction Stop | Out-Null
$headlessCsv = Join-Path $headlessOutputDir 'headless.csv'

.\build\bin\Release\cis5650_boids_benchmark.exe --algorithm all --boids 5000 --warmup 100 --steps 500 --repeats 5 --csv $headlessCsv
if ($LASTEXITCODE -ne 0) { throw 'Headless benchmark failed' }
```

`all` runs Naive, Scattered, then Coherent sequentially. Every algorithm and repeat starts from freshly initialized positions using seed 1 and zero velocities, followed by its own warmup. It does not continue from the previous run's state.

| Option | Default | Meaning |
| --- | --- | --- |
| `--algorithm` | `all` | `naive`, `scattered`, `coherent`, or `all` |
| `--boids` | `5000` | Positive particle count |
| `--warmup` | `100` | Unmeasured simulation steps; zero is allowed |
| `--steps` | `500` | Positive measured step count |
| `--repeats` | `3` | Independent repeats per algorithm; the recorded experiments use **5** |
| `--dt` | `0.2` | Finite, positive simulation time step |
| `--device` | `0` | Nonnegative CUDA device index |
| `--csv` | `benchmark.csv` | Output CSV path |
| `--help` | — | Print help without GPU initialization |

## Grid search, block size, and Coherent kernel

Grid search, CUDA block size, and the Coherent kernel are compile-time settings. CMake overrides apply to **both** executables and remain cached in the build directory.

| Setting | Source default | Allowed values |
| --- | --- | --- |
| `BOIDS_GRID_LOOPING` | `0` | `0`: fixed search; `1`: dynamic min/max cell bounds |
| `BOIDS_GRID_NEIGHBOR_COUNT` | `8` | `8` or `27`; selects the preset only in fixed mode |
| `BOIDS_GRID_CELL_WIDTH` | Unset | Finite positive width; an explicit override requires dynamic mode |
| `BOIDS_BLOCK_SIZE` | `128` | Integers from 1 to 1024; grouped Coherent modes require a multiple of 32; the device limit is checked at runtime |
| `BOIDS_COHERENT_KERNEL` | `0` | `0`: original global; `1`: cell-grouped global control; `2`: cell-grouped shared memory |
| `BOIDS_SHARED_TILE_SIZE` | `32` | `32`, `64`, or `128` neighbors per shared tile; mode `2` with tile `128` requires block size at most `512` |

For the maximum interaction radius `R = 5`, fixed 8-cell search uses width `2R = 10`, and fixed 27-cell search uses width `R = 5`. Dynamic search defaults to width `10`, independently of the fixed preset. It computes each axis's inclusive cell range from `floor((p - R - gridMin) / width)` through `floor((p + R - gridMin) / width)`, clipped to the grid. Scattered and Coherent then apply the existing per-rule distance tests within these candidate cells. Cell indices do not wrap across the scene boundary.

Select fixed 27-cell search and 256 threads per block:

```powershell
cmake -S . -B build -DBOIDS_GRID_LOOPING=0 "-DBOIDS_GRID_CELL_WIDTH=" -DBOIDS_GRID_NEIGHBOR_COUNT=27 -DBOIDS_BLOCK_SIZE=256 -DBOIDS_COHERENT_KERNEL=0 -DBOIDS_SHARED_TILE_SIZE=32
if ($LASTEXITCODE -ne 0) { throw 'CMake configuration failed' }
cmake --build build --config Release --target cis5650_boids cis5650_boids_benchmark --parallel 2
if ($LASTEXITCODE -ne 0) { throw 'Release build failed' }
```

Select dynamic Grid-Looping with cell width `7.5` and 128 threads per block:

```powershell
cmake -S . -B build -DBOIDS_GRID_LOOPING=1 -DBOIDS_GRID_CELL_WIDTH=7.5 "-DBOIDS_GRID_NEIGHBOR_COUNT=" -DBOIDS_BLOCK_SIZE=128 -DBOIDS_COHERENT_KERNEL=0 -DBOIDS_SHARED_TILE_SIZE=32
if ($LASTEXITCODE -ne 0) { throw 'CMake configuration failed' }
cmake --build build --config Release --target cis5650_boids cis5650_boids_benchmark --parallel 2
if ($LASTEXITCODE -ne 0) { throw 'Release build failed' }
```

Use widths `10` and `5` for comparisons with the corresponding fixed presets. Other widths, such as `7.5` or `2.5`, test searches beyond the original presets. Smaller cells increase grid storage and setup work; initialization rejects invalid or overflowing grid sizes. Keep the algorithm, population, block size, and timing parameters fixed when comparing search modes at the same width.

### Shared-memory comparison

The grouped Coherent modes require **fixed 27-cell search**, hence cell width `5`, and a block size divisible by `32`. They cannot be combined with dynamic Grid-Looping or the fixed 8-cell preset. Select the shared-memory path with:

```powershell
cmake -S . -B build -DBOIDS_GRID_LOOPING=0 "-DBOIDS_GRID_CELL_WIDTH=" -DBOIDS_GRID_NEIGHBOR_COUNT=27 -DBOIDS_BLOCK_SIZE=128 -DBOIDS_COHERENT_KERNEL=2 -DBOIDS_SHARED_TILE_SIZE=32
if ($LASTEXITCODE -ne 0) { throw 'CMake configuration failed' }
cmake --build build --config Release --target cis5650_boids cis5650_boids_benchmark --parallel 2
if ($LASTEXITCODE -ne 0) { throw 'Release build failed' }
```

Use `--algorithm coherent` in the headless program. Repeat the same configuration with `BOIDS_COHERENT_KERNEL=0` for the original Coherent baseline and `=1` for the grouped-global control. Keep the fixed 27-cell preset in all three builds. Mode `1` uses the same query grouping and neighbor-batch loop as mode `2`, with global neighbor loads. Match `BOIDS_SHARED_TILE_SIZE` between these modes to isolate shared-memory staging from work distribution and batching. The recorded grouped-global control uses tile `32`; comparing it with shared tiles `64` or `128` also changes the batch size. Naive and Scattered do not use this setting.

Each query group has at most 32 particles from one cell, so all lanes search the same candidate-cell list. Shared mode cooperatively stages old neighbor positions and velocities, synchronizes the warp before consumption and before overwriting the tile, and writes updated velocities separately. Inactive query lanes still participate in tile loading and synchronization. A warp owns its shared storage; separate warps do not exchange tiles. Sparse groups can offer little reuse, so compare measured full-step results rather than assuming that shared memory is faster.

Tile size and block size are configured separately. Shared mode reserves `(blockSize / 32) * 6 * tileSize * sizeof(float)` bytes per block, subject to a static shared-memory limit of 48 KiB. Tile `128` therefore requires at most `512` threads per block; tiles `32` and `64` support up to `1024`. This shared-memory constraint does not apply to modes `0` or `1`. Compare tiles `32`, `64`, and `128` using the same block size and population; use identical warmup, step count, timestep, seed, and repeat count. The timed interval includes the entire Coherent step, including any query-group setup. Mode `0` ignores the tile setting; mode `1` uses it for loop batching without shared-memory staging. These settings preserve the simulation rules.

Restore **all** overrides to the defaults defined in `src/kernel.cu`:

```powershell
cmake -S . -B build "-DBOIDS_GRID_NEIGHBOR_COUNT=" "-DBOIDS_BLOCK_SIZE=" -DBOIDS_GRID_LOOPING=0 "-DBOIDS_GRID_CELL_WIDTH=" -DBOIDS_COHERENT_KERNEL=0 -DBOIDS_SHARED_TILE_SIZE=32
if ($LASTEXITCODE -ne 0) { throw 'CMake configuration failed' }
cmake --build build --config Release --target cis5650_boids cis5650_boids_benchmark --parallel 2
if ($LASTEXITCODE -ne 0) { throw 'Release build failed' }
```

CSV metadata comes from the compiled CUDA implementation and initialized grid. `grid_search_mode` is `fixed`, `dynamic`, or `none` for Naive. `fixed_neighbor_cells` is `8` or `27` only for effective fixed search, and `0` otherwise. `compiled_grid_search_mode` and `compiled_fixed_neighbor_cells` retain the build setting, while `grid_cell_width` records the actual effective width (`0` for Naive). Dynamic search has no fixed candidate-cell count. Naive does not use grid search, so do not treat differently compiled Naive runs as different search algorithms.

Four columns are appended to both CSV schemas: `coherent_kernel` is `global`, `grouped_global`, or `shared` for Coherent, and `none` for Naive/Scattered; `compiled_coherent_kernel` retains the build setting. `shared_tile_size` is nonzero only for effective Coherent shared mode, while `compiled_shared_tile_size` always records the compiled tile setting.

## Visualized benchmark

The viewer's `--benchmark` mode fixes the camera, disables interactive resizing, requests VSync off, records one sample, and exits automatically. Run repeated samples as separate processes. Running without arguments retains the normal interactive viewer.

### Algorithm and population

The viewer selects its algorithm in `src/main.cpp`:

| Algorithm | `UNIFORM_GRID` | `COHERENT_GRID` |
| --- | --- | --- |
| Naive | `0` | `0` |
| Scattered | `1` | `0` |
| Coherent | `1` | `1` |

Keep `VISUALIZE=1`, set the particle count with `N_FOR_VIS`, and set the time step with `DT`. The current source defaults are Coherent, 5,000 boids, and `DT=0.2`. Rebuild `cis5650_boids` after changing these values. Grid search, block size, and the Coherent kernel use the CMake settings above.

The viewer has no runtime `--algorithm`, `--boids`, `--steps`, `--repeats`, or `--dt` options. A `VISUALIZE=0` build rejects `--benchmark`; use the headless executable for measurements without visualization.

### Collect five repeats

Run these commands from the repository root after building the desired configuration. The CSV path is absolute, while the viewer runs from `build` to locate its shaders:

```powershell
$visualOutputDir = Join-Path (Get-Location) ('results\visualized-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $visualOutputDir -ErrorAction Stop | Out-Null
$visualCsv = Join-Path $visualOutputDir 'visualized.csv'

Push-Location .\build
try {
    foreach ($repeatIndex in 1..5) {
        .\bin\Release\cis5650_boids.exe --benchmark --warmup 100 --frames 500 --repeat-index $repeatIndex --csv $visualCsv
        if ($LASTEXITCODE -ne 0) { throw "Visual benchmark repeat $repeatIndex failed" }
    }
}
finally {
    Pop-Location
}
```

This collects five samples for **one compiled configuration**. Each process initializes a fresh simulation. Match the algorithm, population, grid setting, block size, time step, and measurement lengths when comparing with headless results.

| Option | Default | Meaning |
| --- | --- | --- |
| `--benchmark` | Off | Measure one fixed-frame sample, save it, and exit |
| `--warmup` | `100` | Unmeasured complete frames; zero is allowed |
| `--frames` | `500` | Positive measured frame count |
| `--repeat-index` | `1` | Positive label for this sample, **not** the number of repeats |
| `--csv` | `visualized.csv` | Output CSV path |
| `--help` | — | Print help without CUDA/OpenGL initialization |

Measurement options require `--benchmark`. Unknown or duplicate options, missing values, and invalid numeric values fail with a nonzero exit code.

### Valid samples and VSync

A resize or framebuffer change, minimization, early window closure, or runtime error invalidates the sample. The process returns a nonzero exit code and does not append a valid data row; a newly created CSV may contain only its header. Existing completed rows remain intact.

Benchmark mode calls `glfwSwapInterval(0)` and records `swap_interval_requested=0`. This records the application's request, not independent verification of driver settings. NVIDIA's **Use the 3D application setting** allows the application to control VSync; it does not itself force VSync on. For an explicit check against the course instructions, set Vertical sync to Off and Maximum Frame Rate to Off for the benchmark viewer in NVIDIA Control Panel. An effective program-specific override takes precedence over a global setting.

Keep window dimensions, camera, power mode, cooling, and background load consistent. Run samples sequentially. Capture screenshots and GIFs separately in normal viewer mode, outside timed runs.

## Timing and CSV output

### Headless timing

Initialization and warmup are excluded. After warmup completes, `std::chrono::steady_clock` and CUDA events on the default stream measure a batch of simulation steps. The end event is synchronized before wall timing stops. No per-step synchronization or output is added by the timing loop.

The interval includes the complete algorithm: grid indexing, sorting, range clearing/building, Coherent data reordering and query-group setup, and velocity/position updates, as applicable. CUDA-event elapsed time is an interval on the GPU timeline; it is not a sum of isolated kernel durations. Host-side work in calls such as Thrust can leave GPU idle time inside that interval.

### Visualized timing

Window, shader, VBO, and CUDA initialization, configuration printing, and warmup are excluded. The normal viewer's `Boids::unitTest()` is skipped in benchmark mode. After warmup, CUDA and OpenGL work are completed before timing starts.

Each measured frame includes event handling and window checks, CUDA–OpenGL mapping, one simulation step, VBO updates, unmapping, title updates, clearing, drawing, and buffer swapping. CUDA synchronization and `glFinish()` after the final frame are included in the measured total. No per-frame `glFinish()` is added; existing CUDA synchronization in the VBO path remains.

The default sample measures frames 101–600. Final validation, CSV writing, result printing, and cleanup occur outside timing. Visualized FPS is complete application throughput, not the monitor's scanout rate. The difference from headless timing includes the whole additional viewer path, not only rasterization.

### Metrics and records

| Program | Metric | Definition |
| --- | --- | --- |
| Headless | `wall_ms_per_step` | Average wall time from submission through completion |
| Headless | `cuda_ms_per_step` | CUDA-event interval divided by measured steps |
| Headless | `steps_per_second` | `1000 / wall_ms_per_step` |
| Visualized | `total_wall_ms` | Wall time for the complete measured frame batch |
| Visualized | `wall_ms_per_frame` | `total_wall_ms / measured_frames` |
| Visualized | `fps` | `measured_frames / (total_wall_ms / 1000)` |

Both programs append one CSV row per sample and print its result. Parent directories must already exist. Existing nonempty CSV files must have the expected header. There is no automatic deduplication; use a new directory for a new experiment batch. Headless and visualized CSVs have different schemas and must use separate files. Grid-Looping introduced the search-mode fields described above, replacing the old `neighbor_cells` and `compiled_neighbor_cells` columns. Shared-Memory adds the four Coherent/tile fields at the end of each schema without moving existing columns. An older header is rejected before GPU initialization; use new output files with the updated executables; the original experiment CSVs and their analysis scripts retain their historical schema and remain unchanged.

Rows include actual algorithm settings, effective and compiled grid parameters, measurement lengths, repeat number, CUDA device/runtime information, and build configuration. Visualized rows also record window/framebuffer dimensions, camera and drawing settings, OpenGL renderer/version, and the requested swap interval.

For plots, use headless `steps_per_second` for throughput without visualization and visualized `fps` for throughput with visualization, stating their measurement scopes. The recorded experiments summarize five independent samples per configuration using the median and min–max range. Each sample itself averages 500 measured steps or frames; these ranges are not confidence intervals.

Use the same seed, time step, warmup, and measurement length across comparisons. Algorithms evolve independently from the same initial conditions; long-term floating-point trajectories need not match bit for bit. Change only the factor being compared and retain individual samples. The [materials index](results/boids-experiments-20260905-120048/MATERIALS.md) describes the completed experiments and how to reproduce their summaries and plots.

## CMake changes

The project adds:

- The `cis5650_boids_benchmark` target, linking the shared simulation source, `CCCL::Thrust`, and the explicit static CUDA Runtime dependency `CUDA::cudart_static`.
- Shared optional `BOIDS_BLOCK_SIZE`, `BOIDS_GRID_NEIGHBOR_COUNT`, `BOIDS_GRID_LOOPING`, `BOIDS_GRID_CELL_WIDTH`, `BOIDS_COHERENT_KERNEL`, and `BOIDS_SHARED_TILE_SIZE` overrides for both executables, including configuration validation.
- The viewer's `visualBenchmark` helper sources and build-configuration definitions for CSV metadata in both programs.
- The optional `BOIDS_BUILD_VALIDATION` switch and `cis5650_boids_validation` target, which compile the production simulation directly for [numerical checks](tests/README.md).

The benchmark inherits the viewer's CUDA architecture setting. Project configuration still checks the existing graphics dependencies, although the headless executable itself does not link the viewer's OpenGL libraries. These changes are also summarized in the README as required for submission.
