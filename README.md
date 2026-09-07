**University of Pennsylvania, CIS 5650: GPU Programming and Architecture,
Project 1 - Flocking**

* Sau Lok Li
* Tested on: Windows 11, AMD Ryzen 9 270 32GB, NVIDIA GeForce RTX 5070 Laptop 8GB (Personal Laptop)

![Boid_sim](images/boid_sim11.gif)

## Overview

This project implements a flocking simulation based on the Craig Reynolds Boids algorithm in CUDA C++, accelerated on the GPU. The simulation models collective behavior through three core rules: cohesion (moving toward the local center of mass), separation (avoiding local collisions), and alignment (matching local velocity).

Three distinct neighbor-search implementations were built and evaluated:

* **Naive Neighbor Search ($O(N^2)$):** Every boid iterates through every other boid in the simulation to compute distance and velocity rule updates.
* **Scattered Uniform Grid Search:** Space is partitioned into a uniform 3D grid. Boid positions are mapped to cell indices, sorted using `thrust::sort_by_key`, and accessed via cell start/end indices with array indirection (`dev_particleArrayIndices`).
* **Coherent Uniform Grid Search:** Eliminates memory indirection by reordering boid position and velocity buffers into contiguous memory (`dev_posCoherent`, `dev_velCoherent`) matching sorted cell order, optimizing GPU L1/L2 cache line utilization.

---

## Performance Analysis

### Methodology

Performance was benchmarked using the average frame rate (FPS) captured over stable simulation runs on an NVIDIA GeForce RTX 5070 Laptop GPU. Benchmarks evaluated the performance impact of scaling boid counts from 1,000 up to 1,000,000, toggling OpenGL visualization, and comparing spatial partitioning optimization strategies.

- Build configuration: **Release x64**
- Vertical synchronization: **Off**
- NVIDIA Max Frame Rate: **Off**
- Time step: **0.2**
- Default block size: **128 threads**

### Effect of Boid Count with Visualization

When OpenGL visualization is enabled (`VISUALIZE = 1`), rendering overhead and host-GPU synchronization bottleneck frame rates as boid counts scale up.

![Chart1](images\FPSvsBoids_vis.png)

| Boid Count ($N$) | Naive (FPS) | Scattered Grid (FPS) | Coherent Grid (FPS) |
| :--- | :--- | :--- | :--- |
| **1,000** | 992 | 1136 | 1132 |
| **2,000** | 927 | 1097 | 1110 |
| **5,000** | 695 | 980 | 1034 |
| **10,000** | 457 | 956 | 1015 |
| **20,000** | 281 | 927 | 994 |
| **50,000** | 70 | 644 | 934 |
| **100,000** | 21 | 405 | 867 |
| **200,000** | 5.6 | 192 | 573 |
| **500,000** | 0.9 | 51 | 309 |
| **1,000,000** | N/A | 14 | 114 |

* **Analysis:** At smaller boid counts ($N \le 20,000$), performance is constrained primarily by OpenGL point drawing overhead and VBO buffer mapping. As $N$ exceeds 100,000, compute efficiency differences dominate: the Naive method drops below 1 FPS at 500k, whereas the Coherent Grid maintains an interactive 114 FPS even at 1,000,000 boids.

### Effect of Boid Count without Visualization

Disabling visualization (`VISUALIZE = 0`) isolates CUDA compute kernel performance and device memory bandwidth limiters.

![Chart2](images\FPSvsBoids_no_vis.png)

| Boid Count ($N$) | Naive (FPS) | Scattered Grid (FPS) | Coherent Grid (FPS) |
| :--- | :--- | :--- | :--- |
| **1,000** | 2681 | 2506 | 2409 |
| **2,000** | 1994 | 2470 | 2455 |
| **5,000** | 1157 | 2052 | 2177 |
| **10,000** | 665 | 2013 | 2138 |
| **20,000** | 319 | 1913 | 2115 |
| **50,000** | 69 | 912 | 1983 |
| **100,000** | 18 | 535 | 1622 |
| **200,000** | 5 | 259 | 1014 |
| **500,000** | 0.8 | 59 | 433 |
| **1,000,000** | N/A | 15 | 141 |

* **Analysis:** Without rendering overhead, the underlying compute scaling characteristics become clear. The Naive algorithm scales at $O(N^2)$, dropping sharply to ~0.8 FPS at 500,000 boids. Both uniform grid approaches restrict neighbor checks to localized cells, maintaining high throughput. At 1,000,000 boids, the Coherent Grid runs nearly **9.4x faster** than the Scattered Grid (141 FPS vs. 15 FPS).

### Effect of Block Size and Block Count

To evaluate thread block performance, execution speed was measured across varying block sizes ($N = 50,000$, `VISUALIZE = 0`).

![Chart3](images/Performance_blocksize.png)

| Block Size | Naive (FPS) | Scattered Grid (FPS) | Coherent Grid (FPS) |
| :--- | :--- | :--- | :--- |
| **32** | 62 | 1075 | 1843 |
| **64** | 64 | 1087 | 1911 |
| **128** | 69 | 1082 | 1958 |
| **256** | 66 | 1062 | 1987 |
| **512** | 64 | 1023 | 1977 |
| **1024** | 58 | 1010 | 1955 |

* **Analysis:** A block size of 32 reduces execution efficiency because small block configurations limit the Streaming Multiprocessor (SM) warp scheduler's ability to hide memory access latency. Performance peaks between **128 and 256 threads per block** (reaching 1987 FPS on the Coherent Grid), which corresponds to the optimal occupancy sweet spot for the GPU architecture. Block sizes above 512 display slight throughput drops due to increased register pressure and reduced active block scheduling flexibility per SM.

---

### Coherent versus Scattered Grid

The Coherent Grid drastically outperforms the Scattered Grid as $N$ increases, demonstrating a **2.17x speedup at 50k boids**, a **3.03x speedup at 100k boids**, and a **9.4x speedup at 1,000,000 boids**.

* **Scattered Grid Bottleneck:** In the scattered approach, boids within the same grid cell are contiguous in `dev_particleGridIndices`, but accessing position and velocity data requires double indirection via `dev_particleArrayIndices`. Parallel threads in a warp end up fetching non-contiguous, scattered global memory addresses, resulting in frequent cache misses and poor memory bus utilization.
* **Coherent Grid Advantage:** By reordering positions and velocities into contiguous buffers (`dev_posCoherent`, `dev_velCoherent`) prior to velocity evaluation, threads in a warp perform sequential global memory accesses. This allows the GPU to coalesce reads into single 128-byte transaction requests, dramatically improving L1/L2 cache efficiency and memory bandwidth utilization.

---

### 8-Cell versus 27-Cell Search

To evaluate spatial partitioning granularity, execution speed was compared between the 8-Cell octant search and the 27-Cell neighbor search ($N = 50,000$, `VISUALIZE = 0`, `Block Size = 128`).

![Chart4](images/Performance_cell.png)

| Cell Search Method | Naive (FPS) | Scattered Grid (FPS) | Coherent Grid (FPS) |
| :--- | :--- | :--- | :--- |
| **8-Cell** | 69 | 964 | 1983 |
| **27-Cell** | 61 | 884 | 1430 |

* **8-Cell Grid Setup:** Sets cell width to $2 \times r_{max}$. Each boid identifies its octant within its current cell and searches $2 \times 2 \times 2 = 8$ neighboring cells.
* **27-Cell Grid Setup:** Sets cell width to $r_{max}$. Each boid searches all surrounding adjacent cells in a $3 \times 3 \times 3 = 27$ cell neighborhood.

**Performance Trade-offs:**

* **Loop Branching & Indexing Overhead:** The 27-cell method requires iterating through 27 loop steps per particle compared to only 8 in the octant approach. This tripling of inner-loop branches introduces significant overhead from fetching 27 start/end pointers (`gridCellStartIndices`/`gridCellEndIndices`) per thread.
* **Bounding Volume Precision:** The 27-cell method forms a tighter search radius around each boid, checking fewer out-of-range particles than the larger 8-cell spatial volume.
* **Benchmark Result:** At $N = 50,000$, the **8-Cell search outperforms the 27-Cell search by ~38.7%** in the Coherent Grid (1983 FPS vs. 1430 FPS). Because the boid density across the simulation bounding volume is relatively sparse at 50,000 particles, the cost of checking extra boids in the 8-cell method is significantly lower than the heavy loop iteration and memory pointer fetch overhead required by the 27-cell method.

