![Boids Simulation](images/boids.gif)
![Boids Screenshot](images/boids.png)

**University of Pennsylvania, CIS 5650: GPU Programming and Architecture,
Project 1 - Flocking**

* Zi Yang
  * [LinkedIn](https://www.linkedin.com/in/zi-yang-3359653b2/)
* Tested on: Windows 11, AMD Ryzen 9 7845HX, 15 GB RAM, NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM), Personal Computer

## Performance Analysis

### 1. Number of Boids

#### Visualization Off

| Boids | Naive FPS | Scattered FPS | Coherent FPS |
| ---: | ---: | ---: | ---: |
| 1,000 | 2381.0 | 1718.0 | 1667.0 |
| 5,000 | 1080.7 | 1603.2 | 1566.3 |
| 10,000 | 570.3 | 1596.2 | 1542.7 |
| 20,000 | 183.7 | 1562.3 | 1575.6 |
| 40,000 | 52.0 | 1027.2 | 1525.5 |
| 80,000 | 14.6 | 608.2 | 1444.6 |

![Framerate vs. Number of Boids, Visualization Off](images/boids_fps_visualization_off.png)

#### Visualization On

| Boids | Naive FPS | Scattered FPS | Coherent FPS |
| ---: | ---: | ---: | ---: |
| 1,000 | 932.2 | 1116.3 | 981.7 |
| 5,000 | 618.5 | 1010.2 | 949.0 |
| 10,000 | 424.3 | 819.9 | 940.0 |
| 20,000 | 156.2 | 795.0 | 936.1 |
| 40,000 | 49.0 | 581.8 | 878.7 |
| 80,000 | 14.3 | 403.6 | 790.4 |

![Framerate vs. Number of Boids, Visualization On](images/boids_fps_visualization_on.png)

#### Analysis

The naive version drops off quickily as the boid count increases because every boid checks every other boid, giving roughly O(N^2) work. At small size, however, it can still be faster since it has no grid construction overhead.

Both grid versions scale much better by limiting neighbor checks to nearby cells. The coherent version becomes especially effective at larger size. Rearranging particles by cell gives much more coherent memory access and avoids the scattered indirection through 'particleArrayIndices'.

Turning visualization on lowers FPS for all three implementations because rendering adds extra work. For large naive cases, the difference is small since the simulation itself is already the main bottleneck.

---

### 2. Block Size

The number of boids was fixed at **40,000**.

| Block Size | Naive FPS | Scattered FPS | Coherent FPS |
| ---: | ---: | ---: | ---: |
| 32 | 51.7 | 1169.0 | 1612.3 |
| 64 | 52.6 | 1159.3 | 1531.8 |
| 128 | 52.2 | 1186.6 | 1533.9 |
| 256 | 53.4 | 1054.5 | 1593.8 |
| 512 | 48.9 | 1209.2 | 1615.9 |
| 1024 | 49.3 | 1219.8 | 1537.2 |

![Framerate vs. Block Size](images/boids_fps_block_size.png)

#### Analysis

Block size had a much smaller impact than the choice of neighbor-search algorithm. None of the three implementations showed a clear “larger is better” trend, and the best measured block size was different for each version.

With a fixed number of boids, increasing the block size means launching fewer blocks. Larger blocks provide more warps per block, but they also consume more SM resources and may reduce the number of resident blocks. Since all tested sizes already provided enough parallel work, performance stayed fairly stable across the range.

---

### Cell Width: 8 Cells vs. 27 Cells

| Implementation | 8-Cell / 2R (ms) | 27-Cell / R (ms) |
| --- | ---: | ---: |
| Scattered | 0.6687 | 0.4534 |
| Coherent | 0.2715 | 0.2432 |

#### Analysis

The 27-cell version was actually faster in both implementations. Although 27 cells are visited instead of 8, the cells are much smaller. This reduces the number of candidate boids inside the searched cells, so fewer unnecessary distance checks are performed. In this case, that saving outweighed the extra cell traversal overhead.