# Validation evidence

Validation ran on September 12, 2026 on the NVIDIA L4 workstation described in
[hardware.json](../results/hardware.json). The Mac is the editing machine; CUDA
compilation and execution take place on the Linux GPU workstation.

## Untouched starter checks

Before validating the implementation, separate copies of both course projects
were built and run without source edits:

| Project | Upstream revision | Check |
| --- | --- | --- |
| Project 0 | `876eb17b8df8e5800986622096ec7f86320d3985` | Debug build; actual CUDA/OpenGL display shows the blue bands for SM 8.9 |
| Project 1 | `ef567404a322bef6096dddcefbb097fd00360257` | Release build; gray particle cube and correct before/after Thrust key-value sort output |

The Project 0 name placeholder was intentionally retained in this untouched
validation copy. CUDA-GDB stopped inside its `createVersionVisualization` device
kernel, then inspected the thread coordinates and kernel arguments: grid
`(50,50,1)`, block `(16,16,1)`, `x=y=index=0`, `width=800`, `major=8`, `minor=9`.
Both starter applications closed cleanly after the visual checks.

Nsight Compute also captured an actual CUDA arithmetic probe successfully,
confirming access to performance counters. A version string alone was not used
as evidence that profiling works.

## Numerical checks

The simulation and CLI tests were added for this project. These are project
tests, not course-supplied or official grading tests. "Independent CPU
reference" describes a separate calculation: the CPU
oracle uses its own all-pairs loop and does not call the CUDA neighbor routines.
It does not imply independent authorship. The reference and implementation can
still share an interpretation error; the suite also checks small known-answer
fixtures directly against the assignment rules.

The CPU oracle evaluates the assignment's three rules from the
previous state. Comparisons restore persistent boid IDs after coherent sorting,
so differences in array order do not appear as numerical errors. The oracle
keeps the assignment's alignment rule, strict radius thresholds, speed clamp,
and ordinary Euclidean distances with position wrapping at the world boundary.

The suite includes isolated rule values, coincident distinct boids, empty and
singleton populations, nonmultiples of a CUDA block, cell faces/edges/corners,
`nextafter` cases near grid planes and radius thresholds, dense shared-memory
tiles, all block sizes from 32 through 1024, deterministic initialization,
reinitialization, backend switching, short trajectories, and internal grid-stage
invariants. Bounded searches additionally exercise a nonstandard width of 7.5.

Long chaotic trajectories are not required to match bit for bit. The tests use
explicit absolute and relative tolerances and print the maximum observed
position and velocity errors, together with the responsible fixture.

The [full Release suite](../results/validation/release-tests.txt) passed **22/22**,
and the focused subset passed **10/10**. The tested source revision is recorded
in [source-manifest.json](../results/source-manifest.json).
The full suite's maximum absolute position error was `3.814697e-6`; its maximum
velocity error was `4.172325e-7`. Ordinary comparisons allow `1e-5` absolute
error, dense/trajectory comparisons `2e-5`, with an additional `1e-6` relative
term. The focused subset's maxima were `4.768372e-7` and `1.788139e-7`.

The final suite adds nonbinary widths 6.3 and 7.7, near-spherical tangencies,
independent warp tasks, non-power-of-two block size 96, fallback sizes 16/48,
and a dense width-250 case that exercises the grid-based task-capacity bound.
The packed path uses full-warp collectives only for blocks divisible by 32;
inactive targets still participate, and independent warps use disjoint slices.
All four sanitizer checks below were rerun after integrating these changes and
the final four-way unrolling of the packed neighbor loop.

Compute Sanitizer is NVIDIA's diagnostic tool. The simulation fixtures exercised
under it were authored for this project, as were the two CTest test executables.

All optimized diagnostic checks passed:

| Check | Result | Recorded output |
| --- | --- | --- |
| CTest | 2/2 test executables passed | [ctest.txt](../results/validation/ctest.txt) |
| Memory and leaks | 0 errors | [memcheck.txt](../results/validation/memcheck.txt) |
| Initialization | 0 errors | [initcheck.txt](../results/validation/initcheck.txt) |
| Shared-memory races | 0 errors, 0 warnings, 0 hazards | [racecheck.txt](../results/validation/racecheck.txt) |
| Synchronization | 0 errors | [synccheck.txt](../results/validation/synccheck.txt) |

The [subset output](../results/validation/synccheck-tests.txt) names the exercised
fixtures. [CUDA-GDB output](../results/validation/project0-cuda-gdb.txt) and the
[untouched Project 1 log](../results/validation/project1-stock.txt) preserve the
hardware validation evidence. The implemented viewer also ran a finite capture
test using a real NVIDIA OpenGL 3.3 context and CUDA-mapped vertex buffers.
The final measured source produced the [150-frame coherent capture](../results/validation/final-capture.txt)
and completed a [120-frame shared/bounded viewer check](../results/validation/final-shared-viewer.txt).
The resulting PNG and GIF are described in [media.json](../results/media.json).

## Clean-checkout verification

The committed review version `9f9d570449bcb2315a46d12ae8227bbc0ff56d80` was
cloned from a complete Git bundle into a new directory on the L4 workstation.
No prior build directory or untracked local files were reused. The README's
explicit CUDA/CCCL Release configuration and build commands completed, followed
by CTest: both test executables passed, including all 22 simulation cases.

From the new build directory, the coherent/fixed and shared/bounded viewers
each completed 120 frames at 100,000 boids, width 5, block size 128, with the
NVIDIA L4 OpenGL renderer. This also verifies shader loading outside the source
working directory. The checkout remained clean after the build and runs.

The [complete build/test log](../results/validation/clean-checkout.txt) and
[verification metadata](../results/validation/clean-checkout.json) preserve the
result. All measured build and benchmark files match the original benchmark
revision by SHA-256; subsequent handoff changes are documentation and evidence.

## Reproduce the checks

On the CUDA workstation, run:

```sh
scripts/validate_gpu.sh build-validation .local/validation
```

This builds optimized code with source line information, runs CTest, then runs
Compute Sanitizer's memory, initialization, race, and synchronization checks.
The sanitizer subset exercises every simulation kernel and the shared-memory
partial-block and dense-tile cases. It does not replace the full oracle suite.
Sanitizer timings are not used in performance graphs.
