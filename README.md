# CIS 5650 Project 1: CUDA Flocking

**University of Pennsylvania, CIS 5650: GPU Programming and Architecture, Project 1 - Flocking**

* Dhruv Goyal
  * [LinkedIn](https://www.linkedin.com/in/dhruv-goyal-upenn-seas/)
* Tested on: Windows 11, Intel Core i7-1355U @ 1.70 GHz, 32 GB RAM, NVIDIA GeForce RTX 3050 Laptop GPU 4 GB (My Personal Computer)

## Demo

![Boids Simulation](boids.gif)

![Boids Screenshot](boids_sc.png)

## Performance Analysis

I compared three implementations of the boids simulation:

- **Naive:** Each boid checks every other boid to determine its velocity update.
- **Scattered Uniform Grid:** Boids are assigned to grid cells and sorted by cell, allowing each boid to search only nearby cells. The actual boid data remains scattered in memory and is accessed through an index array.
- **Coherent Uniform Grid:** The position and velocity data is also reordered so that boids in the same grid cells are stored contiguously in memory.

Unless otherwise specified, performance measurements were taken with a CUDA block size of 128 threads.

### Performance vs. Number of Boids

#### Visualization Disabled

![Framerate vs Number of Boids - Visualization Disabled](Framerate_vs_Number_of_Boids_Visualization_Off.png)

As the number of boids increased, the naive implementation slowed down much more quickly than either grid-based implementation. This was expected because the naive implementation compares every boid against every other boid, so the amount of work grows approximately quadratically with the number of boids.

At 1,000 boids, the naive implementation was actually the fastest at approximately 1780 FPS, compared with approximately 1350 FPS for the scattered grid and 1300 FPS for the coherent grid. At this scale, the overhead of computing grid indices, sorting the boids, and identifying the contents of each cell outweighs the benefit of reducing the neighbor search.

As the number of boids increased, the grid-based approaches became much faster relative to the naive implementation. At 100,000 boids, the naive implementation ran at approximately 4.1 FPS, compared with approximately 85 FPS for the scattered grid and 700 FPS for the coherent grid. The uniform grid implementations scale better because each boid only examines potential neighbors in nearby grid cells instead of examining every boid in the simulation.

#### Visualization Enabled

![Framerate vs Number of Boids - Visualization Enabled](Framerate_vs_Number_of_Boids_Visualization_On.png)

With visualization enabled, the overall trends remained similar, but the measured framerates were lower. In addition to performing the simulation, each frame requires copying the boid data to OpenGL buffers and rendering the boids. At smaller boid counts, this additional overhead makes the performance differences between the implementations less pronounced.

As the simulation becomes larger, the cost of the neighbor search becomes more significant and the grid-based implementations again outperform the naive implementation. At very low framerates, the measurements also become relatively noisy because the provided FPS counter calculates framerate over roughly one-second intervals. This likely explains small non-monotonic measurements in the naive implementation at the largest boid counts.

### Performance vs. CUDA Block Size

For this experiment, I fixed the simulation at **100,000 boids**, disabled visualization, and varied the CUDA block size.

![Framerate vs CUDA Block Size](Framerate_vs_CUDA_Block_Size.png)

The naive implementation showed relatively little sensitivity to block size after 32 threads per block. Its performance increased from approximately 3.7 FPS with a block size of 32 to approximately 4.5-4.6 FPS for block sizes between 64 and 512.

The coherent implementation was more sensitive to block size. It achieved approximately 825 FPS with 32 threads per block, 1030 FPS with 64, 1075 FPS with 128, and reached its highest measured performance of approximately 1110 FPS with 256 threads per block before slightly decreasing to 1085 FPS at 512 threads.

The scattered implementation behaved differently. It achieved approximately 219 FPS with a block size of 32, but remained around 95-102 FPS for block sizes from 64 through 512. I repeated the 32-thread measurement and observed the same behavior. One possible explanation is that the scattered neighbor search performs irregular and indirect memory accesses, and smaller blocks may allow the GPU to schedule work in a way that better hides memory latency. Without more detailed profiling, however, I cannot determine the exact cause of this result.

Changing the block size also changes the number of blocks launched. With 100,000 boids, a block size of 32 requires 3125 blocks, while a block size of 512 requires only 196 blocks. Block size therefore affects how work can be scheduled across the GPU. CUDA executes threads in groups of 32 called warps, and different block sizes can affect occupancy, latency hiding, and utilization of GPU resources. Therefore, simply increasing the block size does not necessarily increase performance.

### Coherent vs. Scattered Uniform Grid

I expected the coherent uniform grid to outperform the scattered uniform grid at sufficiently large boid counts because of improved memory locality.

In the scattered implementation, the boids are sorted by grid cell using an array of particle indices, but the actual position and velocity arrays remain in their original order. Accessing a neighboring boid therefore requires first reading its particle index and then accessing that location in the position and velocity arrays. These accesses may be spread throughout memory.

The coherent implementation physically reorders the position and velocity arrays so that boids belonging to the same grid cells are contiguous in memory. This removes a level of indirection during the neighbor search and provides more coherent memory accesses.

The results matched this expectation at larger boid counts. At 100,000 boids with visualization disabled, the scattered implementation achieved approximately 85 FPS while the coherent implementation achieved approximately 700 FPS.

There is an additional cost to the coherent implementation because the boid data must be reordered every simulation step. At small boid counts, this additional work can offset the benefits of improved memory locality, which helps explain why the scattered and coherent implementations performed similarly for smaller simulations. As the number of boids increased and the neighbor search became more expensive, the benefit of the coherent memory layout became much more significant.

### Grid Cell Width: 8 vs. 27 Neighboring Cells

I also tested the effect of changing the grid cell width. With a cell width equal to twice the maximum interaction distance, each boid needs to search at most 8 relevant grid cells. Reducing the cell width to the maximum interaction distance increases the search to as many as 27 grid cells.

| Neighbor Search | Scattered FPS | Coherent FPS |
| --- | ---: | ---: |
| 8-cell | 420 | 1600 |
| 27-cell | 407 | 1130 |

The 27-cell approach is not necessarily slower simply because it checks more cells. Decreasing the cell width produces smaller cells, meaning that each cell contains fewer boids. Therefore, although more grid cells must be visited, there may be fewer candidate boids requiring distance calculations within each cell. In contrast, the 8-cell approach visits fewer cells, but each larger cell may contain more boids.

For the scattered implementation, these effects nearly balanced out. Performance decreased only slightly from approximately 420 FPS with the 8-cell search to 407 FPS with the 27-cell search.

The coherent implementation showed a larger decrease, from approximately 1600 FPS to 1130 FPS. For this simulation configuration, the benefit of having fewer boids in each smaller cell was not enough to compensate for the additional grid-cell traversal overhead, particularly for the coherent implementation.

## Summary

The uniform-grid implementations scaled substantially better than the naive all-pairs neighbor search. The naive implementation performed well at small boid counts because it avoided the overhead of constructing and sorting a grid, but its performance deteriorated rapidly as the number of boids increased.

The coherent uniform grid provided the best performance for large simulations. Although it requires an additional data-reordering step each frame, arranging spatially related boids contiguously in memory significantly improved neighbor-search performance at high boid counts.