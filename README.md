**University of Pennsylvania, CIS 5650: GPU Programming and Architecture,
Project 1 - Flocking**

* Ximing Luo
  * [LinkedIn](https://www.linkedin.com/in/ximingluo/), [personal website](https://ximingluo.com)
* Tested on: Windows 11 Home, AMD Ryzen 9 8945HS, 32 GB RAM, NVIDIA GeForce RTX 4070 Laptop GPU 8 GB (Personal computer)

![](images/boids.gif)

![](images/boids.png)

50,000 boids on the coherent uniform grid.

### Implementation

The simulation has three step modes. They are switched with the `UNIFORM_GRID` and `COHERENT_GRID` defines in `main.cpp`.

* **Naive.** Every boid checks every other boid and applies the three flocking rules: cohesion (move toward the average position of nearby boids), separation (push away from boids that are too close), and alignment (match the average velocity of nearby boids). The new velocity is written to a second buffer, and the two buffers are swapped after the step so boids only see velocities from the previous step.
* **Scattered uniform grid.** Each boid is tagged with the index of the grid cell it is in. The tags are sorted with Thrust so boids in the same cell sit next to each other, and a kernel records where each cell starts and ends in the sorted list. The velocity kernel then only checks boids in cells that can overlap the neighborhood sphere. Boid data is still read through the sorted index array, so those reads are scattered in memory.
* **Coherent uniform grid.** Same as scattered, but the position and velocity arrays are also reordered into cell order before the velocity kernel runs. Neighbor data can then be read directly with no index lookup in between. The reordered position array simply becomes the position array for the next step.

For the neighbor search I loop over a computed range of cells instead of hard coding a fixed set of 8 or 27:

* Take the boid position plus and minus the neighborhood distance and find the min and max cell index on each axis.
* Loop over that box of cells. With cell width 2x the neighborhood distance that is at most 8 cells, and with cell width 1x it is at most 27.
* The cell width is set with `cellWidthMultiplier` in `kernel.cu`.
* The loops go z, then y, then x, so consecutive cells are consecutive in memory.

### Performance Analysis

#### Methodology

* Release build, vsync turned off in the NVIDIA Control Panel.
* Framerate is the value the program prints once a second. For the graphs `VISUALIZE` is 0 so the number is just the simulation. I also ran the same configs with visualization on.
* Two CUDA events around the simulation step give the time for the step kernels alone, reported as ms per step.
* Each config ran for 15 seconds and I averaged the samples after a 2 second warm up.
* Unless a graph says otherwise: block size 128, cell width 2x the neighborhood distance, dt 0.2.

#### Number of boids

![](images/fps_vs_boids_novis.svg)

![](images/fps_vs_boids_vis.svg)

Framerate (fps), visualization off

| Boids | Naive | Scattered grid | Coherent grid |
|---|---:|---:|---:|
| 1,000 | 2,702 | 2,723 | 2,455 |
| 5,000 | 1,063 | 2,377 | 2,504 |
| 10,000 | 619 | 2,201 | 2,359 |
| 20,000 | 294 | 1,749 | 2,489 |
| 50,000 | 50.3 | 734 | 2,020 |
| 100,000 | 15.0 | 363 | 1,691 |
| 200,000 | 3.87 | 152 | 703 |
| 500,000 | 0.62 | 31.3 | 268 |
| 1,000,000 | 0.16 | 8.35 | 78.0 |

Framerate (fps), visualization on

| Boids | Naive | Scattered grid | Coherent grid |
|---|---:|---:|---:|
| 1,000 | 1,201 | 1,298 | 1,313 |
| 5,000 | 687 | 1,126 | 1,170 |
| 10,000 | 447 | 1,042 | 1,162 |
| 20,000 | 253 | 941 | 1,170 |
| 50,000 | 48.3 | 539 | 951 |
| 100,000 | 14.8 | 296 | 937 |
| 200,000 | 3.81 | 138 | 533 |
| 500,000 | 0.62 | 30.6 | 235 |
| 1,000,000 | 0.16 | 8.25 | 73.3 |

Below about 20k boids all three modes hit the frame loop overhead (buffer map and unmap, event sync, window title), so the framerate sits near 2,500 fps with visualization off and 1,300 with it on regardless of mode. Above that: naive is O(N^2), 2.5x the boids from 20k to 50k costs 6.3x the step time and it is unusable past 50k. The scattered grid falls off faster than linear because the volume is fixed, so more boids means more neighbors per boid, and each neighbor read is an indirect random access. The coherent grid has the same neighbor counts but reads them in order, holds above 1,600 fps up to 100k, and is still at 78 fps with 1M. Visualization on shifts everything down for the VBO copy and draw but does not change the ordering.

#### Block size

![](images/fps_vs_blocksize.svg)

Framerate (fps) at 50,000 boids, visualization off

| Block size | Naive | Scattered grid | Coherent grid |
|---|---:|---:|---:|
| 32 | 55.5 | 760 | 1,976 |
| 64 | 49.9 | 729 | 2,055 |
| 128 | 50.3 | 734 | 2,020 |
| 256 | 50.5 | 744 | 2,066 |
| 512 | 55.1 | 782 | 2,077 |
| 1024 | 48.0 | 676 | 1,953 |

Block size makes almost no difference: at most about 15 percent between the best and worst size, and 64 through 512 are within a few percent. With 50k boids there are hundreds of blocks at every size, so the GPU stays full and the kernels are bound by memory reads in the neighbor loop, not by how threads are grouped. 1024 is the worst everywhere because blocks that big limit how many can be resident on an SM.

#### Coherent vs scattered grid

The coherent grid beats the scattered grid by much more than I expected: 2.8x the framerate at 50k boids, 4.7x at 100k, and about 9x at 500k and 1M. I expected a small gain from contiguous reads. The bigger win is that after sorting, the 32 threads of a warp are boids in the same or nearby cells, so they walk the same cells, hit the same cache lines, and finish together. In the scattered version a warp holds 32 random boids reading unrelated memory. At 1k boids the extra reorder kernel cancels the gain and the two tie.

#### 27 vs 8 cells

Framerate (fps), visualization off. 8 cells is cell width 2x the neighborhood distance, 27 cells is 1x.

| Boids | Scattered 8 cells | Scattered 27 cells | Coherent 8 cells | Coherent 27 cells |
|---|---:|---:|---:|---:|
| 10,000 | 2,201 | 2,396 | 2,359 | 2,410 |
| 50,000 | 734 | 779 | 2,020 | 1,302 |
| 200,000 | 152 | 313 | 703 | 1,620 |

Whether the smaller cells help depends on density. 27 cells of width d cover 27 d^3 while 8 cells of width 2d cover 64 d^3, so the 27 cell search tests fewer than half the candidate boids but does more cell lookups, many of them empty. At 200k boids fewer candidates wins clearly (scattered 152 to 313 fps, coherent 703 to 1,620). At 10k the cells are nearly empty and it hardly matters. At 50k coherent actually loses (2,020 to 1,302 fps) because its neighbor reads are so cheap that 19 extra cell lookups cost more than the boids they skip. So more cells is not automatically slower or faster, it is search volume against per cell overhead.
