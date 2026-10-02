CUDA Flocking
======================

**University of Pennsylvania, CIS 5650: GPU Programming and Architecture, Project 1**

* Zirui Liu
* Tested on: Windows 10, NVIDIA GeForce RTX 3060 Laptop GPU, Compute Capability 8.6 (personal computer)

![Boids screenshot](images/boids-screenshot.png)

![Boids animation](images/boids-animation.gif)

## Implementation

This project implements three CUDA versions of the boids simulation:

* Naive all-pairs neighbor search
* Scattered uniform-grid neighbor search
* Coherent uniform-grid neighbor search with reordered position and velocity arrays

Each version applies the cohesion, separation, and alignment rules and updates boid positions and velocities on the GPU.

## Performance Analysis

All tests were built in Release x64 mode with vertical synchronization disabled. Each result is the average of three FPS readings after the simulation stabilized. Particle-count tests used 128 threads per block. Block-size tests used 5,000 boids with visualization disabled.

### Particle count without visualization

![Performance without visualization](images/performance-without-visualization.svg)

| Number of boids | Naive FPS | Scattered grid FPS | Coherent grid FPS |
| ---: | ---: | ---: | ---: |
| 1,000 | 1433.2 | 1388.7 | 1489.8 |
| 5,000 | 755.3 | 1276.7 | 1348.0 |
| 20,000 | 227.7 | 1186.8 | 1300.5 |

The naive method becomes much slower as the number of boids grows because every boid checks every other boid, giving approximately quadratic work. The grid methods restrict the search to nearby cells, so their FPS remains much more stable. At only 1,000 boids, sorting and grid construction overhead are large enough to reduce the advantage of the scattered grid.

### Particle count with visualization

![Performance with visualization](images/performance-with-visualization.svg)

| Number of boids | Naive FPS | Scattered grid FPS | Coherent grid FPS |
| ---: | ---: | ---: | ---: |
| 1,000 | 206.7 | 235.2 | 240.7 |
| 5,000 | 211.9 | 230.8 | 219.6 |
| 20,000 | 176.0 | 195.2 | 232.9 |

With visualization enabled, rendering and CUDA/OpenGL synchronization consume a larger fraction of each frame. The differences among the simulation algorithms are therefore smaller and noisier than in the simulation-only results. At 20,000 boids, the coherent grid still has the highest measured FPS.

### CUDA block size

![Performance by block size](images/performance-block-size.svg)

| Threads per block | Number of blocks | Naive FPS | Scattered grid FPS | Coherent grid FPS |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 79 | 761.7 | 1231.9 | 1323.5 |
| 128 | 40 | 755.3 | 1276.7 | 1348.0 |
| 256 | 20 | 743.4 | 1230.8 | 1248.4 |

Block size had a modest effect compared with the algorithm choice. For the grid implementations, 128 threads per block performed best in this test. It provides a useful balance between scheduling overhead and GPU occupancy. The naive implementation changed very little, with 64 threads per block slightly faster in the measured runs.

### Scattered grid versus coherent grid

Without visualization, the coherent grid was faster than the scattered grid at every tested particle count. At 5,000 boids it improved from 1276.7 FPS to 1348.0 FPS, about 5.6%, and at 20,000 boids it improved from 1186.8 FPS to 1300.5 FPS, about 9.6%. Reordering boids by grid cell improves memory locality while processing neighbors, although it also adds the cost of shuffling the arrays each frame.

### Cell width and neighboring cells

This test used 5,000 boids, 128 threads per block, and visualization disabled.

| Neighbor search | Scattered grid FPS | Coherent grid FPS |
| --- | ---: | ---: |
| 8 neighboring cells | 1276.7 | 1348.0 |
| 27 neighboring cells | 1268.1 | 1389.1 |

The scattered-grid performance was nearly unchanged, while the coherent grid was about 3.0% faster with the 27-cell configuration in these measurements. Checking 27 cells does not automatically make the method slower: the smaller cell width puts fewer boids in each cell, so each cell visit may test fewer candidate neighbors. The final performance depends on the balance among cell-loop overhead, the number of candidate boids, and memory locality.
