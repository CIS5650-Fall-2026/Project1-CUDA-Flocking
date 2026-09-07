**University of Pennsylvania, CIS 5650: GPU Programming and Architecture,
Project 1 - Flocking**

* Darrel Dsouza
* Tested on: Windows 11, i7-12700 @ 2.1GHz 32GB, NVIDIA T1000 4096MB (CETS Lab)
* Compute Capability: 7.5

## Demo GIF
### 15,000 Boids, Coherent
![] (/images/capture.gif)

## Demo Image
### 15,000 Boids, Coherent
![] (/images/capture.png)

## Summary

This project implements a 3D Boids simulation in CUDA using the three flocking
rules described in the assignment: Cohesion moves a boid toward the local perceived center of mass, separation keeps nearby boids from getting too close and alignment causes a boid to match the velocity of nearby boids.

Each timestep computes new velocities from the previous velocity buffer, clamps
the result to `maxSpeed`, updates positions, and swaps the velocity ping-pong buffers.

## Implementation

### Naive

`Boids::stepSimulationNaive` launches one thread per boid. Each thread checks
all `N` boids and applies the three flocking rules. The resulting search is therefore fairly inefficient with an $O(N^2)$ time complexity. Therefore, the naive representation represents the baseline that we will compare the future implementations to.

### Scattered grid

`Boids::stepSimulationScatteredGrid` reduces the number of distance checks with by applying a uniform grid over the simulation space and then, during each timestep, a single boid needs to only check adjacent grid cells for potential neighbors. Since the cells are twice the neighborhood width, only the surrounding 8 cells in the 3D neighborhood need to be checked for valid neigbors. Then, the algorithm applies the 3 flocking rules similarly to the naive implementation to calculate the velocity and position of the boid at the next timestep. While the grid construction adds sorting work, we save significantly on computation required to iterate through all N boids in order to find valid neighbors.

### Coherent grid

`Boids::stepSimulationCoherentGrid` uses the same grid construction and sorting as the scattered uniform grid method, but also reorders positions and both velocity buffers into cell-sorted order. This removes the extra `particleArrayIndices` lookup when iterating through neighbors of the boid. This improves memory locality and performance during neighbor reads at the cost of additional passes due to reordering and sorting.

## Performance analysis

The following tests were completed by running the boid simulations without visualization for 10 seconds and then recording the frame rate in the window title bar. A delay of 10 seconds was chosen because it was noted that for the first couple seconds after the simulation began, frame rate spiked and would stabilize after about 5 seconds. To ensure stable results therefore, a delay of 10 seconds was chosen. Visualization was also disabled for all tests (except for ones where it is specifically called out), due to the fact that visualization adds some graphics overhead that can result in lower actualized frame rates. So, to get the most accurate, standardized results, visualization was turned off.

The first set of tests looked at the frame rate performance (in Frames Per Second or FPS) of the naive, scattered grid and coherent grid implementations with varying numbers of boids in the simulation. Tests were repeated with and without visualization.

### FPS for Varying # of Boids (No Visualization)
![](/images/fps_vs_boids_no_vis.png)
| # Boids | Naive | Scattered | Coherent |
| ---------- | ------- | -------- | ----- |
| 5000 | 13.0 | 127.9 | 127.2 |
| 10000 | 2.5 | 88.9 | 94.4 |
| 15000 | 0.9 | 71.0 | 70.6 |
| 20000 | 0.5 | 56.2 | 57.6 |
| 25000 | 0.4 | 47.5 | 47.9 |
| 50000 | 0.2 | 23.7 | 24.1 |
| 100000 | 0.1 | 9.0 | 9.4 |

### FPS for Varying # of Boids (With Visualization)
![](/images/fps_vs_boids_with_vis.png)
| # Boids | Naive | Scattered | Coherent |
| ---------- | ------- | -------- | ----- |
| 5000 | 12.8 | 118.6 | 119.4 |
| 10000 | 3.0 | 87.5 | 93.2 |
| 15000 | 1.2 | 70.6 | 68.7 |
| 20000 | 0.7 | 54.9 | 56.5 |
| 25000 | 0.5 | 46.2 | 48.0 |
| 50000 | 0.2 | 23.1 | 24.0 |
| 100000 | 0.1 | 8.8 | 9.2 |

The results of these tests show that there was a signficant increase in frame rate from the naive to scattered uniform grid implementation. As mentioned earlier, while the scattered grid implementation does introduce some extra passes due to sorting, we no longer have to iterate through all N boids to look for neighbors, which resulted in a guaranteed $O(N^2)$ performance. With the scattered uniform grid approach, we are only iterating through boids in the neighboring 8 grid cells (at a maximum), significantly reducing overall time complexity and resulting in higher frame rates across the board as more boids are added to the simulation. 

Comparing the results with and without visualization, we see that the tests with visualization had slightly lower performance, with ~1 FPS decrease in most cases. This was fairly minor considering the scale of the results, and is mostly due to the fact that while there is some graphics overhead, it was insignificant compared to the time required for the rest of the computations.

### Does the coherent implementation perform strictly better than the Uniform implementation?
We see that the coherent uniform grid implementation did have a minor increase in frame rate over the scattered implementation, however this increase was small and fairly insignificant. For all algorithms, frame rate decreases nonlinearly as the number of simulated boids increases, with frame rate decreasing the most between the 5000 -> 10000 and 10000 -> 15000 intervals.


### FPS vs Block Size (No Visualization)
![](/images/fps_vs_block_size.png)
| Block Size | Naive | Scattered | Coherent |
| ---------- | ------- | -------- | ----- |
| 32 | 13.1 | 128.7 | 128.5 |
| 64 | 12.7 | 127.4 | 126.9 |
| 128 | 12.6 | 127.9 | 125.4 |
| 256 | 11.4 | 122.5 | 124.1 |
| 512 | 10.4 | 122.3 | 122.8 |

Next, a set of tests were run to investigate the effect of block size on FPS. These tests were run with a fixed number of boids (5000) using the same procedure as in the previous tests to collect the data. Additionally, just as before, visualization was disabled for these tests.

Block size was varied from 32 to 512 for these tests. In the kernel, block number is calculated using `(numObjects + blockSize - 1) / blockSize`, therefore it can be seen that block number is inversely related to block size, i.e. the larger the block size the smaller the block number and vice versa.

The block-size results show that the all implementations performed best with
smaller blocks and lost performance as the block size increases / block number decreases. As a percentage, the naive implementation was more sensitive to block size, decreasing a total of 20.61% from 32 to 512 blocks, compared to the scattered implementation which only decreased 4.97% over the same block range and the coherent implementation which decreased only 4.44%. This may be due to the fact that the naive kernel performs a large amount of computation and keeps many registers active for each thread, so the extra scheduling flexibility of smaller blocks helps this implementation hide some of its long running arithmetic operations.

The scattered and coherent grid implementations are less sensitive to block
size because the perform far less arithmetic work per boid, and instead most of the computation is on sorting, grid traversal, and global memory traffic rather than by the arithmetic for the velocity update alone. Therefore, the smaller block size does result in an increase in FPS but this increase is not as significant as it was in the naive implementation case.