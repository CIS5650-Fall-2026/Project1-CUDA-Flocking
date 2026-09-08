**University of Pennsylvania, CIS 5650: GPU Programming and Architecture,
Project 1 - Flocking**

* Ziqiu Wang
* Tested on: 
Windows 11 Home, Intel Core Ultra 9 290HX Plus @ 2.7GHz 32GB, RTX 5080 16GB (Personal Computer)

### CUDA Flocking - Results

Screenshot and gif of my flocking simulation (Naive, 5000 boids):

![](images/Boid_Sim_Screenshot.png)
![](images/Boid_Sim_gif.gif)

Another set of screenshot and gif of my flocking simulation (Coherent, 5000 boids):

![](images/Boid_Sim_Coherent_Screenshot.png)
![](images/Boid_Sim_Coherent_gif.gif)

Various graphs comparing the performance of the three implementations:

FPS vs Number of Boids With Visualization:

![](images/with_vis.png)

FPS vs Number of Boids Without Visualization:

![](images/without_vis.png)

FPS vs Block Size:

![](images/block_size.png)

### Performance Analysis

For all three implementations, increasing the number of boids tends to decrease the FPS, as shown in the first and second graphs above. This decrease is most severe for the naive method, which is expected since the naive algorithm performs brute force neighbor checking without any optimizations. For the Scattered and Coherent implementations, the drop in performance is not noticeable until the number of boids exceeds about 20000, so both of them are quite robust. Overall, the Coherent implementation performs better than Scattered, and this is expected since in the former we have eliminated the redundant indirection by reshuffling the boid data; This makes our buffer accesses more contiguous (as opposed to random accesses), thus reducing cache misses. The fact that both the Scattered and Coherent implementations perform much better than the naive method also makes sense, since we have limited the search for neighboring boids in the former methods to a smaller area around each boid, thus significantly reducing the time wasted on fetching the data from memory for boids that are far away.

Furthermore, we note that all three implementations perform much better with visualization off. This is also expected since rendering the visualization induces extra overhead and may lock the frame rate.

For all three implementations, changing the block size does not seem to have a noticeable effect on the performance, as shown in the third graph above. This is because the performance of flocking simulation is mostly influenced by the amount of memory reads of boid data (as we have seen with how much better the Coherent implementation performs than the naive method), rather than occupancy issues induced by inappropriate block sizes.

Finally, changing cell width and checking 27 vs 8 neighboring cells did not appear to have a noticeable effect on the performance. For the Coherent implementation with 10000 boids (without visualization), checking 27 cells resulted in an FPS of 2325 while checking 8 cells led to an FPS of 2348. No significant differences in performance are observed for other boid counts either. Intuitively, we would expect checking 27 cells to perform better than checking 8 cells; the effective volume occupied by 27 cells with the grid cell size being the neighborhood distance is smaller than that occupied by 8 cells with double the grid cell size, so the former often entails checking fewer boids and thus spending less time on fetching boid data from memory. However, the reason why we do not see a very significant difference in the actual performance is likely that the time saved on memory reads of boid data is roughly cancelled out by the overhead of extra buffer accesses and loop iterations for retrieving data for more cells.

