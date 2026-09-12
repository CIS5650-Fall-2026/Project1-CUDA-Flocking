# Review guide

The course starter remains the `upstream` remote. The personal course-project
fork is `origin`; implementation changes are on the `implementation` branch.
The separate `cis5650` repository is unchanged.

## Suggested reading order

| Files | What to inspect |
| --- | --- |
| `src/kernel.h`, `src/kernel.cu` | Assignment rules; immutable old velocities; naive, scattered, coherent, and shared implementations; fixed and bounded searches; grid precision and persistent IDs |
| `tests/simulation_tests.cpp` | Project-authored tests with a separate CPU oracle, known-rule expectations, boundary regressions, shared-memory tests, and numerical tolerances |
| `src/options.hpp`, `src/options.cpp`, `tests/cli_tests.cpp` | Runtime settings and invalid-input handling |
| `src/benchmark.hpp`, `src/benchmark.cpp`, `src/benchmark_main.cpp` | Fresh simulation per repetition, warmup, complete-step timing, separate phase pass, and CSV metadata |
| `src/main.hpp`, `src/main.cpp` | OpenGL initialization, modern CUDA buffer interoperability, interactive camera, finite rendered benchmarks, and framebuffer capture |
| `CMakeLists.txt`, `cmake/FindGLFW.cmake` | CUDA architecture, C++17, dependency selection, headless/viewer/test targets, source-directory shader path setup for runtime loading, and GLFW 3 fallback |
| `scripts/benchmark.py`, `scripts/plot_results.py`, `scripts/plot_all.sh` | Experiment matrix, process failures, raw CSV checks, aggregation, and explicit figure selections |
| `scripts/validate_gpu.sh`, `scripts/make_animation.sh` | GPU diagnostics and conversion of real captured frames into README media |
| `results/`, `images/flocking.*`, `README.md` | Recorded measurements, hardware metadata, figures, visual behavior, and the resulting performance explanations |
| `docs/benchmark-methodology.md`, `docs/profiling.md` | Timing boundaries, limitations, and Nsight captures |
| [`docs/completion-checklist.md`](completion-checklist.md), [`docs/submission-text.md`](submission-text.md) | Parts 0–4 and extra-credit coverage, plus the submission title and body |
| `scripts/aws-*`, `docs/aws-setup.md`, `.gitignore` | Restricted workstation access, automatic stop, retained EBS storage, and exclusion of private connection details |

Untouched starter support files remain in the repository so the upstream history
is easy to compare. Old shader-loading utilities are retained but the viewer uses
the checked loader in `main.cpp`.

## Submission and publishing

The [assignment instructions](../INSTRUCTION.md) ask for a GitHub pull request
titled `Project 1: YOUR NAME`, containing the repository link and completed
features. The submission uses `didrikwiigandersen:implementation` as the head
branch and `CIS5650-Fall-2026/Project1-CUDA-Flocking:main` as the base.

The [completion checklist](completion-checklist.md) records the finished
deliverables, and the [submission text](submission-text.md) contains the title
and body.
