**University of Pennsylvania, CIS 5650: GPU Programming and Architecture,
Project 1 - Flocking**

* Hangyu Zhang
* Tested on: Windows 11, AMD Ryzen 9 5900HX, NVIDIA GeForce RTX 3080 Laptop GPU 16GB

![Boids flocking](images/cis5650_boids_pPGWJ0h1jj.gif)

## What's implemented

* **1.2 Naive**
* **2.1 Scattered uniform grid** 
* **2.3 Coherent uniform grid** 

---

# Performance Analysis

## 1. How does boid count affect performance?

![Framerate vs boid count](images/perf-boid-count.svg)

Naive is O(N²) and collapses almost immediately, while the grid versions stay
nearly flat to 25k and then climb. Because the grid has a fixed cells num, so doubling the boids just doubles the boids per cell and the work stays quadratic.

## 2. How does block count and block size affect performance?

![Framerate vs block size](images/perf-block-size.svg)

Every configuration traces the same inverted U peaking at 128–256 threads, which
is exactly the hardware occupancy ceiling.

## 3. Did the coherent grid help? Was that expected?

![Coherent speedup over scattered](images/perf-coherent-speedup.svg)

Yes,  much better than I expected - 1.0× at 5k rising to 35× at 1M

## 4. Did cell width / 27 vs 8 neighboring cells matter?

![8-cell vs 27-cell](images/perf-cell-width.svg)

27 cells is 3× *slower* at 25k, but 2× *faster* at 1M — because what matters is the
swept volume, not the cell count, and 27 cells of width r cover 3,375 cubic
units against 8,000 for 8 cells of width 2r
