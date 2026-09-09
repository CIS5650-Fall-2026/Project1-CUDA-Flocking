# Project 1 - Flocking

**University of Pennsylvania, CIS 5650: GPU Programming and Architecture, Project 1 - Flocking**

* **Name:** Yingxuan Hu
* **LinkedIn:** [linkedin.com/in/yingxuan-hu-bbb9b3380](https://www.linkedin.com/in/yingxuan-hu-bbb9b3380/)
* **Tested on:** Windows 11, Intel(R) Core(TM) i9-14900HX @ 2.20 GHz, NVIDIA GeForce RTX 5070 Ti Laptop GPU (12 GB)
* **Computer:** Personal Computer
* **Compute Capability:** 12.0 (`sm_120`)

## Demo

![](images/staticResult.png)

![](images/Flocking.gif)

## Implementation

This project implements three CUDA-based Reynolds Boids simulation methods:

* **Naive:** Each boid checks every other boid.
* **Scattered Grid:** Boids are sorted by uniform-grid cell index to reduce neighbor checks.
* **Coherent Grid:** Position and velocity data are additionally reordered so that boids in the same cell are stored contiguously.

## Performance Analysis

Performance tests were conducted in **Release mode** with **Vertical Sync disabled**. Framerate reported by the application was used as the performance metric. Visualization was disabled when measuring simulation-only performance.

### Framerate vs. Number of Boids — Visualization Off

![](images/BoidsTestVsOff.png)

With visualization disabled, the naive implementation slowed down significantly as the number of boids increased, dropping from about 2200 FPS at 1,000 boids to 142 FPS at 20,000 boids. This matches the expected behavior of the all-pairs neighbor search.

Both uniform-grid implementations scaled much better and stayed around 1800–2300 FPS across the tested range. The scattered and coherent versions showed some variation, but neither consistently outperformed the other in this test.

### Framerate vs. Number of Boids — Visualization On

![](images/BoidsTestVsOn.png)

With visualization enabled, framerate decreased for all implementations because rendering added extra overhead. The naive implementation again showed the largest performance drop as the boid count increased, falling from about 830 FPS at 1,000 boids to 120 FPS at 20,000 boids. The scattered and coherent grid implementations remained much more stable, around 700–950 FPS, showing better scalability at larger boid counts.

### Framerate vs. CUDA Block Size

![](images/BlockTest.png)

Changing the CUDA block size had only a small effect on the naive implementation, which stayed around 270–293 FPS. The grid-based implementations were more sensitive to block size, but there was no single block size that was always best. In my tests, the scattered grid performed best around 128 threads per block, while the coherent grid remained relatively stable across the tested sizes.

### 8-Cell vs. 27-Cell Neighbor Search

The default configuration uses a cell width of `2R`, requiring searches of up to 8 cells. The alternative configuration uses a cell width of `R`, requiring searches of up to 27 cells.

Reducing the cell width from `2R` to `R` improved the scattered grid from about 1650 FPS to 1850 FPS, but reduced the coherent grid from about 1850 FPS to 1680 FPS. This suggests that checking more cells does not necessarily make the simulation slower, since smaller cells also contain fewer candidate boids. The final performance depends on the balance between cell traversal cost, neighbor checks, and memory access behavior.

## Performance Questions

### For each implementation, how does changing the number of boids affect performance? Why do you think this is?

As the number of boids increased, the naive implementation slowed down much more quickly than the two grid-based versions. This is expected because the naive method checks every boid against every other boid, so the amount of work grows very quickly with `N`. The scattered and coherent grids limit neighbor checks to nearby cells, so their framerate stayed much more stable as the boid count increased.

### For each implementation, how does changing the block count and block size affect performance? Why do you think this is?

Changing the block size had only a small effect on the naive implementation, while the two grid-based implementations showed more variation. In my tests, the scattered grid performed best around 128 threads per block, while the coherent grid did not have one clearly dominant block size. A larger block size reduces the number of blocks, but performance also depends on how efficiently the GPU schedules and executes the threads, so increasing the block size does not always improve performance.

### For the coherent uniform grid: did you experience any performance improvements with the more coherent uniform grid? Was this the outcome you expected? Why or why not?

The coherent grid did not consistently outperform the scattered grid in my results. Sometimes it was faster, but in other cases it was slightly slower. I originally expected the coherent version to be faster because neighboring position and velocity data are stored more closely in memory. However, the coherent version also needs an extra reorder step every frame, so the benefit from better memory access may not always be enough to offset that additional work.

### Did changing cell width and checking 27 vs 8 neighboring cells affect performance? Why or why not? Be careful: it is insufficient (and possibly incorrect) to say that 27-cell is slower simply because there are more cells to check!

Changing the cell width affected the scattered and coherent implementations differently. The scattered grid became faster with the smaller `R` cell width, while the coherent grid became slower. The 27-cell version checks more cells, but each smaller cell also contains fewer boids, so there can be fewer unnecessary distance checks. The final performance depends on the tradeoff between checking more grid cells, checking fewer candidate boids, and the memory-access cost of each implementation.
