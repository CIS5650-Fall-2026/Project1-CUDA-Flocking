**University of Pennsylvania, CIS 5650: GPU Programming and Architecture,
Project 1 - Flocking**

* Rithik Rajaram
* Tested on: Windows 11, CETS Virtual Lab computer (SEAS-VLAB010-WD)

## Demo

### Flocking Animation

![CUDA Flocking Animation](images/final_gif.gif)

### Screenshot

![CUDA Flocking Screenshot](images/boids.png)

## Overview

This project implements a CUDA-accelerated simulation of the Boids flocking algorithm. Each boid updates its velocity according to three rules:

1. **Cohesion** - move toward the perceived center of nearby boids.
2. **Separation** - avoid getting too close to neighboring boids.
3. **Alignment** - match the velocity of nearby boids.

Three implementations were completed and compared:

- **Naive:** Each boid checks every other boid.
- **Scattered Uniform Grid:** Boids are assigned to spatial grid cells so that only nearby cells need to be searched.
- **Coherent Uniform Grid:** Particle position and velocity data are reordered by grid cell, improving memory locality during neighbor searches.

## Implementation

### Naive Neighbor Search

The naive implementation launches one CUDA thread per boid. Each thread checks all other boids and applies the cohesion, separation, and alignment rules.

This results in approximately \(O(N^2)\) work per simulation step, so performance decreases rapidly as the number of boids increases.

### Scattered Uniform Grid

The scattered uniform-grid implementation partitions the simulation space into cells.

For every simulation step:

1. Each boid is assigned a grid-cell index.
2. The grid indices are sorted using `thrust::sort_by_key`.
3. The start and end indices of every occupied cell are calculated.
4. Each boid searches only the grid cells that could contain neighbors.
5. Positions and velocities remain in their original particle order, so an additional particle-index lookup is required when accessing neighbors.

The default cell width is twice the maximum neighborhood distance. This allows each boid to search only 8 possible cells.

### Coherent Uniform Grid

The coherent uniform-grid implementation uses the same spatial partitioning as the scattered implementation but additionally rearranges particle position and velocity arrays according to their sorted grid-cell order.

This removes one level of indirection during neighbor lookup and improves spatial memory locality because particles belonging to the same grid cell are stored contiguously.

## Performance Analysis

### Testing Methodology

Performance measurements were collected using the application's FPS counter.

Unless otherwise specified:

- Tests were run in **Release mode**.
- **VSync was disabled**.
- CUDA block size was **128 threads**.
- Boid-count experiments were performed both with and without visualization.
- Block-size experiments used **5,000 boids** with visualization disabled.
- Measurements were taken after allowing the FPS value to stabilize.
- Nsight profiling was not used because administrative access was unavailable on the lab machine.

### Framerate vs. Number of Boids

#### Visualization Enabled

![Framerate vs Number of Boids - Visualization On](images/framerate_vs_boids_visualization_on.png)

| Number of Boids | Naive FPS | Scattered Grid FPS | Coherent Grid FPS |
| ---: | ---: | ---: | ---: |
| 1,000 | 1580 | 1660 | 1630 |
| 2,500 | 1150 | 1500 | 1630 |
| 5,000 | 780 | 1300 | 1440 |
| 10,000 | 350 | 1130 | 1360 |

With visualization enabled, performance decreased as the number of boids increased for all three implementations.

The naive implementation experienced the largest reduction in performance. At 1,000 boids it achieved approximately 1580 FPS, but at 10,000 boids it dropped to approximately 350 FPS. This behavior is expected because every boid checks every other boid, causing the amount of neighbor-search work to grow quadratically.

Both uniform-grid approaches scaled significantly better. By restricting neighbor searches to nearby cells, they avoided checking most particles in the simulation.

At larger boid counts, the coherent-grid implementation performed best. At 10,000 boids, it achieved approximately 1360 FPS compared with 1130 FPS for the scattered grid and 350 FPS for the naive implementation.

#### Visualization Disabled

![Framerate vs Number of Boids - Visualization Off](images/framerate_vs_boids_visualization_off.png)

| Number of Boids | Naive FPS | Scattered Grid FPS | Coherent Grid FPS |
| ---: | ---: | ---: | ---: |
| 1,000 | 2130 | 2300 | 2400 |
| 2,500 | 1440 | 2100 | 2250 |
| 5,000 | 910 | 1700 | 1900 |
| 10,000 | 390 | 1400 | 1800 |

Disabling visualization increased the measured framerate for all implementations because rendering and OpenGL-related work were removed from the frame.

The same scaling trend remained visible. The naive implementation degraded much more rapidly as the number of boids increased, while the grid-based implementations retained significantly higher performance.

The coherent grid again provided the best performance at larger problem sizes. At 10,000 boids, it achieved approximately 1800 FPS compared with 1400 FPS for the scattered grid and only 390 FPS for the naive implementation.

This demonstrates that the cost of organizing particles into a spatial grid becomes worthwhile as the number of boids increases.

## Block Size Analysis

The following experiment used:

- **5,000 boids**
- **Visualization disabled**

![Framerate vs CUDA Block Size](images/framerate_vs_block_size_5000_boids.png)

| Block Size | Approx. Block Count | Naive FPS | Scattered Grid FPS | Coherent Grid FPS |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 157 | 930 | 1700 | 1900 |
| 64 | 79 | 930 | 1750 | 1850 |
| 128 | 40 | 930 | 1720 | 1890 |
| 256 | 20 | 910 | 1690 | 1880 |
| 512 | 10 | 870 | 1650 | 1870 |

The number of blocks is calculated using:

`ceil(number_of_boids / block_size)`

Therefore, increasing the number of threads per block decreases the number of blocks launched.

Across most of the tested block sizes, performance changed relatively little. This suggests that the GPU had enough parallel work available over a fairly broad range of launch configurations.

The largest block size, 512 threads, caused a modest performance reduction, particularly for the naive implementation. Larger blocks can reduce scheduling flexibility and may reduce the number of blocks that can execute concurrently on a streaming multiprocessor depending on resource usage.

Overall, block sizes between 32 and 256 provided similar performance for this workload, with no single block size producing a dramatic improvement.

## Scattered vs. Coherent Uniform Grid

The coherent-grid implementation generally performed better than the scattered-grid implementation, especially as the number of boids increased.

For example, with visualization disabled and 10,000 boids:

- Scattered grid: approximately **1400 FPS**
- Coherent grid: approximately **1800 FPS**

The improvement is expected because the scattered implementation accesses particle information through the sorted particle-index array. This introduces an additional level of indirection and causes neighbor accesses to occur at less predictable locations in memory.

The coherent implementation physically rearranges the position and velocity arrays so that particles in the same grid cell are stored next to one another. Neighbor searches therefore access more contiguous memory, improving memory locality and making GPU memory accesses more efficient.

The benefit becomes more visible at larger boid counts, where memory-access efficiency has a greater effect on overall simulation performance.

## 8-Cell vs. 27-Cell Neighbor Search

The default grid uses a cell width equal to twice the maximum neighborhood distance. Because of this, a boid only needs to consider its current cell and one possible neighboring cell along each dimension:

`2 x 2 x 2 = 8 cells`

I also tested a second configuration in which the cell width was reduced to the maximum neighborhood distance. In that case, every immediately adjacent grid cell must be considered:

`3 x 3 x 3 = 27 cells`

The comparison was performed using the coherent grid with:

- **5,000 boids**
- **128 threads per block**
- **Visualization disabled**

| Grid Configuration | Cells Checked | FPS |
| --- | ---: | ---: |
| Cell width = 2x neighborhood distance | 8 | 1900 |
| Cell width = neighborhood distance | 27 | 1930 |

The measured performance was nearly identical. The 27-cell configuration was approximately 1.6% faster in this test, which is small enough that it may fall within normal measurement variation.

Although the 27-cell version checks more grid cells, those cells are smaller. As a result, each cell contains fewer particles on average. The additional grid-cell checks are therefore offset by fewer candidate boids being examined inside each cell.

This is why checking 27 cells is not necessarily slower than checking 8 cells: the total amount of useful particle-neighbor work depends on both the number of cells searched and the number of particles contained in those cells.

## Conclusions

The performance results demonstrate the benefit of spatial partitioning for flocking simulations.

The naive implementation performs well for small particle counts but scales poorly because every boid compares itself with every other boid.

The uniform-grid implementations substantially reduce the number of candidate neighbors. As the number of boids increases, this produces a large performance advantage over the naive implementation.

The coherent uniform grid generally provides the best performance because reorganizing particle data improves memory locality and removes the additional particle-index indirection required by the scattered-grid implementation.

The experiments also showed that CUDA block size had a relatively small effect on this workload compared with the choice of neighbor-search algorithm. Similarly, reducing the grid-cell width and searching 27 cells instead of 8 produced nearly identical performance because the smaller cells contained fewer particles.

