**University of Pennsylvania, CIS 5650: GPU Programming and Architecture,
Project 1 - Flocking**

# CUDA Boids/Flocking

![](ShowcaseMedia/spiral.gif)

* Aidan
* Tested on: Windows 11, i7-1360P @ 2.20GHz 16GB, RTX 4060 128MB

A CUDA implementation of flocking.  Boids fly towards their neighborhood center of mass, try to avoid each other, and align their velocities.  

Boids need to look at their nearest boids every frame, to avoid each boid doing an O(n) search every frame, which is **naive neighbor search**, we split space up into 3D grid cells and search only the grid cells that could influence a boid.  This is **scattered grid**.  It's called scattered because in order to check a boid in device code, we end up having one layer of redirection (we sample an index array and use that to sample a boid array).  We can remove this layer of redirection, which is called **coherent grid**.


## Performance Answers

* Increasing the number of boids decreases framerate for all implementations because most of the work done per frame is with respect to the number of boids or boid density.
* Changing block size in powers of 2 doesn't seem to change the framerate, except for very low blockc ounts.  I think this may be because there's no shared memory and the threads in a block divide the thread capacity in an SM, avoiding low occupancy downsides of high block size.  We're not using shared memory, so the shared memory benefits lost from decreasing block size also don't affect us.  A block size of 32 causes low occupancy (half) on SMs since we hit the blocks per SM cap (12 on my computer) before we hit the warps per SM cap (24 on my computer).  Despite that, the framerate doesn't seem to change since the sorting call seems to be the bottleneck.
* The coherent uniform grid seemed to substantially improve performance over scattered uniform grid for high boid counts.  I believe this is because we're able to decrease the # of random accesses to global memory.  We don't have to index into an array before indexing into our boid array.  The access we remove also didn't benefit from caching.
* Checking the 27 neighboring small cells vs the 8 neighboring large cells didn't change the framerate for me.  This was surprising since I would think the 8 neighboring large cells would've been slower: cells are twice as large in this setting so there should be 64/27 as much volume compared to the 27 neighboring cells version.  Maybe it gets balanced out by the fact that we only have to do 8 accesses to find where our grid cell's boids are.

## Charts

![](ShowcaseMedia/perf.png)

![](ShowcaseMedia/visualize-perf.png)

![](ShowcaseMedia/blocksize-perf.png)
