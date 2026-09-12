# Review guide

The course starter remains the `upstream` remote. The personal course-project
fork is `origin`; implementation changes are kept on the local `implementation`
branch for review. The separate `cis5650` repository is unchanged.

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
| `docs/benchmark-methodology.md`, `docs/validation.md`, `docs/profiling.md` | Timing boundaries, limitations, correctness evidence, and Nsight captures |
| [`docs/completion-checklist.md`](completion-checklist.md), [`docs/submission-text.md`](submission-text.md) | Local Parts 0–4 and extra-credit coverage, plus submission text prepared for owner review |
| `scripts/aws-*`, `docs/aws-setup.md`, `.gitignore` | Restricted workstation access, automatic stop, retained EBS storage, and exclusion of private connection details |

Untouched starter support files remain in the repository so the upstream history
is easy to compare. Old shader-loading utilities are retained but the viewer uses
the checked loader in `main.cpp`.

## Submission and publishing

The [assignment instructions](../INSTRUCTION.md) ask for a GitHub pull request
titled `Project 1: YOUR NAME`, containing the repository link and completed
features. The natural destination is the personal fork of the course project,
not an unrelated empty repository. The course website also directs students to
fork its project repositories.

No implementation push, pull request, or submission is performed as part of this
review handoff. The [completion checklist](completion-checklist.md) records the
finished local deliverables, and the [prepared submission text](submission-text.md)
is ready for owner review. Publication and submission remain separate actions
under the owner's control.
