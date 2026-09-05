# Simulation numerical validation

This optional executable includes the **current `src/kernel.cu`** directly. It does not use a saved copy or modify the simulation sources. Build it with the same grid configuration as the viewer and benchmark:

```powershell
# From the repository root, after the first CMake configuration.
cmake -S . -B build -DBOIDS_BUILD_VALIDATION=ON -DBOIDS_COHERENT_KERNEL=0 -DBOIDS_GRID_LOOPING=1 -DBOIDS_GRID_CELL_WIDTH=7.5
if ($LASTEXITCODE -ne 0) { throw 'Validation configuration failed' }
cmake --build build --config Release --target cis5650_boids_validation --parallel 2
if ($LASTEXITCODE -ne 0) { throw 'Validation build failed' }
.\build\bin\Release\cis5650_boids_validation.exe .\build\grid-validation-dynamic-7.5.json
if ($LASTEXITCODE -ne 0) { throw 'Numerical validation failed' }
```

Reconfigure and rebuild for each setting; the width is a compile-time parameter:

| Search | CMake settings |
|---|---|
| Fixed 8 cells | `-DBOIDS_GRID_LOOPING=0 -DBOIDS_GRID_NEIGHBOR_COUNT=8 "-DBOIDS_GRID_CELL_WIDTH="` |
| Fixed 27 cells | `-DBOIDS_GRID_LOOPING=0 -DBOIDS_GRID_NEIGHBOR_COUNT=27 "-DBOIDS_GRID_CELL_WIDTH="` |
| Dynamic | `-DBOIDS_GRID_LOOPING=1 -DBOIDS_GRID_CELL_WIDTH=W`, with `W` set to `10`, `5`, `7.5`, or `2.5` |

Keep `BOIDS_COHERENT_KERNEL=0` for the search-mode comparisons above. Use a different JSON filename for each configuration. The parent output directory must exist. The exit code is zero only when all checks pass; CUDA failures and output errors also return nonzero. `--help` does not initialize CUDA.

The harness checks:

- Actual Naive, Scattered, and Coherent public steps from the same input; Coherent results are mapped back through the current permutation.
- Independent all-pairs GPU neighbor masks against candidate traversal using the production range helper and actual grid ranges, including duplicate visits. For Coherent, the audit reconstructs the sorted pre-step input because the public step has already updated its position buffer.
- Cell keys, sorted permutations, half-open ranges, newly empty cells, old-velocity gathering, and position/velocity buffer swaps.
- Random and dense states, coincident positions, one-particle and partial-block sizes, same-cell query and adjacent-cell neighbor lengths around 32/64/128, dense `2 * blockSize + 3` cases, seven differently populated adjacent cells, strict radius thresholds, actual cell boundaries and their neighboring floating-point values, scene edges, position wrapping, and searches spanning more than 27 cells.
- For the grouped and shared Coherent kernels, the actual emitted GPU task list: cell/start validity, exact task count, and every sorted query covered exactly once, including partial warps.
- Three 40-step continuations, including switching algorithms. Each step gets a fresh Naive oracle from that step's actual input, preventing trajectory drift from requiring a growing tolerance.

Position and velocity comparisons use an absolute tolerance of `2e-5`; neighbor masks must match exactly. Fixtures up to 257 particles receive all-pairs mask checks; the 5,000-particle fixtures receive full numerical comparisons. JSON records the largest observed errors, comparison counts, searched-cell counts, task coverage, Coherent kernel and tile size, and failures. The exact neighbor-mask audit checks the production grid-range helper; the actual shared tile traversal is checked through its numerical output and task coverage. This is a correctness test, not a performance measurement.


## Shared-memory configuration and sanitizer checks

The grouped global control (`1`) and shared kernel (`2`) require the fixed 27-cell search, with a block size divisible by 32. Shared tile sizes are `32`, `64`, or `128`. Rebuild and run the full numerical suite for each tested configuration, for example:

```powershell
cmake -S . -B build -DBOIDS_BUILD_VALIDATION=ON -DBOIDS_GRID_LOOPING=0 -DBOIDS_GRID_NEIGHBOR_COUNT=27 "-DBOIDS_GRID_CELL_WIDTH=" -DBOIDS_BLOCK_SIZE=128 -DBOIDS_COHERENT_KERNEL=2 -DBOIDS_SHARED_TILE_SIZE=32
if ($LASTEXITCODE -ne 0) { throw 'Validation configuration failed' }
cmake --build build --config Release --target cis5650_boids_validation --parallel 2
if ($LASTEXITCODE -ne 0) { throw 'Validation build failed' }
.\build\bin\Release\cis5650_boids_validation.exe .\build\shared-validation.json
if ($LASTEXITCODE -ne 0) { throw 'Numerical validation failed' }
```

`--quick OUTPUT.json` retains query/tile tails, mixed cell populations, coincident points, radius and boundary probes, and four continuation steps per scenario. It omits the 5,000-particle stress cases and most redundant geometric probes to keep instrumented runs manageable. Use the full suite for the main numerical report.

If CUDA Compute Sanitizer is installed, run all three tools against the shared configuration. Adjust the toolkit path for the local installation:

```powershell
$sanitizerPath = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\compute-sanitizer\compute-sanitizer.exe'
foreach ($check in @('memcheck', 'racecheck', 'synccheck')) {
    & $sanitizerPath --tool $check --error-exitcode 99 .\build\bin\Release\cis5650_boids_validation.exe --quick ".\build\shared-$check.json"
    if ($LASTEXITCODE -ne 0) { throw "Shared-memory $check failed" }
}
```

These checks cover invalid device memory access, shared-memory hazards, and synchronization misuse respectively. Keep their logs alongside numerical JSON results; numerical agreement alone is not evidence that synchronization is safe.
