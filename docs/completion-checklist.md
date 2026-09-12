# Completion checklist

All assignment implementation, testing, measurement, analysis, and Part 4 media
deliverables are complete in the local `implementation` branch. Recorded results
apply to the measured source revision identified by the
[source manifest](../results/source-manifest.json). The later
[clean-checkout verification](validation.md#clean-checkout-verification) built
committed review `9f9d570` with the README Release commands and passed its checks.

## Parts 0–4

| Requirement | Completed local deliverable and evidence |
| --- | --- |
| Part 0 — CUDA hardware | The [hardware record](../results/hardware.json) identifies the NVIDIA L4 (compute capability 8.9), CUDA 12.8.1, and Release environment. The [AWS setup](aws-setup.md) documents the CUDA/OpenGL workstation. |
| Part 1 — starter verification | The [untouched starter checks](validation.md#untouched-starter-checks) and [Project 1 stock log](../results/validation/project1-stock.txt) record the gray-particle viewer and expected Thrust sort output before implementation. |
| Part 1 — naive flocking rules | [`src/kernel.cu`](../src/kernel.cu) implements all-pairs cohesion, separation, and course-specified alignment, followed by speed clamping and position wrapping. The project-authored CPU oracle and rule fixtures are in [`tests/simulation_tests.cpp`](../tests/simulation_tests.cpp); behavior is summarized under [implemented features](../README.md#implemented-features). |
| Part 2 — scattered-grid stages | [`src/kernel.cu`](../src/kernel.cu) computes cell keys and particle indices, sorts with Thrust, identifies exclusive cell ranges, and performs indirect neighbor reads. `Boids::unitTest` directly checks keys, sorting, empty/nonempty ranges, coherent gathering, and shared-task construction; the wrapper in [`tests/simulation_tests.cpp`](../tests/simulation_tests.cpp) also checks active-state preservation. The recorded suite reports the grid-stage tests passed in [release-tests.txt](../results/validation/release-tests.txt). |
| Part 2 — coherent grid | [`src/kernel.cu`](../src/kernel.cu) gathers positions, velocities, and persistent IDs into sorted contiguous storage before coherent neighbor evaluation. The measured tradeoff is documented in [coherent versus scattered storage](../README.md#coherent-versus-scattered-storage), with the [phase plot](../results/plots/phase_breakdown.png) and [summary data](../results/plots/phases-summary.csv). |
| Part 2 — 27 versus 8 cells | Fixed search checks up to 27 width-5 cells or 8 width-10 cells. The implementation is in [`src/kernel.cu`](../src/kernel.cu); the study, candidate-volume explanation, metadata cost, [plot](../results/plots/cell_width.png), and [summary data](../results/plots/cells-summary.csv) are linked from [cell width: 27 versus 8](../README.md#cell-width-27-versus-8-cells). |
| Part 3 — Release methodology, with/without visualization | The [methodology](benchmark-methodology.md#reproducible-workloads) fixes seed, timestep, world, 50 warmup steps, 200 measured steps, and three fresh-state repetitions. [Timing boundaries](benchmark-methodology.md#timing-boundaries) distinguish complete-step CUDA-event timing from rendered application FPS at 1280×720 with VSync disabled. The exact matrix is retained in [commands.txt](../results/benchmarks/full/commands.txt). |
| Part 3 — population scaling | Naive, scattered, and coherent modes were measured across population sizes both headless and rendered. The [analysis](../README.md#population-and-visualization), required [count-scaling plot](../results/plots/count_scaling.png), and [summary data](../results/plots/scaling-summary.csv) are complete. |
| Part 3 — block size and count | The sweep covers 32–1024 threads for multiple populations and all four backends. The [analysis and required plot](../README.md#block-size-and-block-count), [summary data](../results/plots/blocks-summary.csv), and [block-count definitions](benchmark-methodology.md#block-count-interpretation) distinguish launched blocks, logical `ceil(N/B)` blocks, and shared cell tasks. |
| Part 3 — coherent/scattered comparison | At 100,000 boids, width 10, block 128, coherent measured 0.205 ms/step versus scattered 0.818 ms/step; the separate phase pass records 0.120 versus 0.732 ms for velocity evaluation and 0.0068 ms for coherent gathering. See the [analysis](../README.md#coherent-versus-scattered-storage), [full measurements](../results/benchmarks/full/measurements.csv), and [phase summary](../results/plots/phases-summary.csv). |
| Part 4 — fixed-camera media | A real fixed-camera [GIF](../images/flocking.gif) and [screenshot](../images/flocking.png) appear at the top of the [README](../README.md#cuda-flocking). Capture settings and hashes are in [media.json](../results/media.json); the viewer evidence includes the [coherent capture](../results/validation/final-capture.txt) and [shared/bounded check](../results/validation/final-shared-viewer.txt). |
| Part 4 — required plots and write-up | The README includes the required population plot with and without visualization and the block-size plot, plus coherent/scattered, phase, cell-width, and extra-credit comparisons. Its [performance methodology](../README.md#performance-methodology) and [results](../README.md#performance-results) answer the assignment questions with workload-specific explanations and limitations. |

## Extra credit

| Requirement | Completed local deliverable and qualified evidence |
| --- | --- |
| Shared-memory neighbor search | [`src/kernel.cu`](../src/kernel.cu) implements cell-task construction, a cooperative fallback, and a packed per-warp path with disjoint shared-memory slices, warp barriers/votes, and four-way loop unrolling. The same correctness suite covers dense cells, partial blocks, and block sizes through 1024. In the matched full-step Release workload at width 5 and block 128, shared fixed search is **1.071×** coherent at four million boids (30.906 versus 33.210 ms/step), but **0.968×** at two million. The [analysis](../README.md#shared-memory-extra-credit), [speedup plot](../results/plots/speedups.png), [summary](../results/plots/extras128-summary.csv), and [dense measurements](../results/benchmarks/dense/measurements.csv) retain both the win and crossover; this is not a universal speedup. |
| Grid-looping/bounded search | [`src/kernel.cu`](../src/kernel.cu) derives per-axis cell bounds and conservatively rejects cell boxes outside the interaction sphere, including nonstandard widths such as 7.5. At one million boids, width 10, block 128, bounded shared search is **1.060×** fixed search (10.205 versus 10.813 ms/step). It is not consistently faster: at 100,000 boids and width 5, paired speedups are 0.907× for coherent and 0.845× for shared. See the [analysis](../README.md#grid-looping-extra-credit), [speedup plot](../results/plots/speedups.png), and [summary](../results/plots/extras128-summary.csv). |

## Build, validation, and handoff

- **CMake disclosure:** Beyond source-list changes, [`CMakeLists.txt`](../CMakeLists.txt)
  adds explicit or host-derived CUDA architectures; strict C++/CUDA 17; a
  Release default; optional viewer/tests; CUDAToolkit and CCCL targets;
  system-first GLM with isolated target-scoped fallback includes; split
  simulation, options, benchmark, viewer, and test targets; build revision and
  compiler metadata; diagnostic CUDA flags; optional OpenGL with GLFW/GLEW
  selection; `BOIDS_SHADER_DIR` pointing to the source shader directory for
  runtime loading (no shader copy); Windows settings; and CTest.
  [`cmake/FindGLFW.cmake`](../cmake/FindGLFW.cmake) corrects the fallback lookup
  to the GLFW 3 header.
- **Recorded validation:** The [validation record](validation.md) links the
  measured-source Release suite (**22/22**), CTest (**2/2**), zero-error memory,
  initialization, race, and synchronization sanitizer reports, and real viewer
  captures. The [clean-checkout verification](validation.md#clean-checkout-verification)
  separately records a fresh clone of committed review `9f9d570`: the README
  Release build commands passed, CTest passed 2/2 including all 22 simulation
  cases, and coherent/fixed plus shared/bounded viewers each completed 120 frames
  at 100,000 boids on the L4 with a clean working tree. Its raw records are
  [text](../results/validation/clean-checkout.txt) and
  [JSON](../results/validation/clean-checkout.json).
- **Submission copy:** [Submission text](submission-text.md) contains the exact
  ready-to-copy title and body with links to the implementation branch.

All local assignment deliverables are complete. The personal
[course-project fork](https://github.com/didrikwiigandersen/Project1-CUDA-Flocking)
currently contains the starter. Publication of the implementation branch, PR
creation, and submission remain pending the owner's review and authorization.
