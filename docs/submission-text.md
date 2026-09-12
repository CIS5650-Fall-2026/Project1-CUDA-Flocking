# Submission text

Prepared locally for owner review; nothing has been published or submitted.
The fork currently contains the starter. The links below point to the completed
`implementation` branch and will resolve after that branch is published.

## Title

```text
Project 1: Didrik Wiig-Andersen
```

## Body

```markdown
* [Repo Link](https://github.com/didrikwiigandersen/Project1-CUDA-Flocking/tree/implementation)
* **Implementation:** Completed the course flocking rules with naive all-pairs, scattered uniform-grid, and coherent uniform-grid CUDA backends. Added runtime configuration, headless and rendered benchmarks, separate phase timing, and real framebuffer capture.
* **Analysis and media:** The [README](https://github.com/didrikwiigandersen/Project1-CUDA-Flocking/blob/implementation/README.md) includes the fixed-camera GIF and screenshot, population/FPS plots with and without visualization, block-size/count analysis, coherent/scattered comparisons, and 27-versus-8-cell analysis. Measurements use Release builds, disabled VSync, 50 warmup steps, 200 measured steps, and three repetitions; timing boundaries and limitations are documented.
* **Shared-memory extra credit:** Implemented cooperative neighbor tiling with packed warp tasks and a fallback. On the NVIDIA L4, four million boids, width 5, block 128 produced a 1.071× paired-median full-step speedup over coherent fixed search. The README also reports lower-density losses.
* **Grid-looping extra credit:** Implemented derived cell bounds and conservative sphere/box rejection, including flexible cell widths. Bounded shared search achieved 1.060× over fixed search at one million boids, width 10, block 128. Gains are workload-specific.
* **CMake changes beyond source lists:** Modern C++/CUDA 17 and architecture selection; CUDAToolkit/CCCL integration; separate simulation, benchmark, viewer, and test targets; optional viewer/tests; system graphics/GLM dependency handling; runtime shader-path setup; revision/compiler metadata; diagnostic flags; CTest; and corrected GLFW 3 fallback discovery.
* **Validation:** [Evidence](https://github.com/didrikwiigandersen/Project1-CUDA-Flocking/blob/implementation/docs/validation.md) includes 22/22 project-authored simulation tests including CPU-reference comparisons, zero errors from all four Compute Sanitizer checks, and a successful clean-checkout Release build with CTest and both coherent and shared/bounded viewers.
```
