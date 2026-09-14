**University of Pennsylvania, CIS 5650: GPU Programming and Architecture,
Project 1 - Flocking**

![Boids simulation](images/Boids.gif)

* Jacob Mollot

  * [LinkedIn](www.linkedin.com/in/jacob-mollot-840129182), [Social Media](https://www.instagram.com/come0ndeath27), [Youtube](https://youtu.be/QC5NqphEY24?si=FwLU1xXCVy8uT3Yv), etc.
* Tested on Personal Computer:

  * Windows 11
  * AMD Ryzen 9 7950X 16-core Processor @ 4.50 GHz
  * 128 GB RAM @ 3600 MT/s
  * NVIDIA GeForce RTX 4090 (24GB), cc: 8.9

# 

<p align="center">
  <img src="images/boids.png" width="300">
</p>

* For each implementation, how does changing the number of boids affect
performance? Why do you think this is?

  * **Changing the number of boids only affects the naive grid. This is because its $O(n^2)$ runtime scales badly. Meanwhile, the scattered and coherent grids are practically $O(1)$ (at least until thread count becomes a bottleneck.** 

* For each implementation, how does changing the block count and block size
affect performance? Why do you think this is?

  * **It doesn't have any affect on performance because it is just a different distribution of threads which is negligible in this project.**

* For the coherent uniform grid: did you experience any performance improvements
with the more coherent uniform grid? Was this the outcome you expected?
Why or why not?

  * **Compared to the naive approach it was drastic. Compared to the scattered approach, it was maginal, likely because the removal of one level of indirection is not significant.**

* Did changing cell width and checking 27 vs 8 neighboring cells affect performance?
Why or why not? Be careful: it is insufficient (and possibly incorrect) to say
that 27-cell is slower simply because there are more cells to check!

  * **This test was not run.**

#

<h3 align="center">Images</h3>

**Visualization On**
![Visualization On](images/vizOn.png)

* Naive gets worse with increase in boids due to scaling being $O(n^2)$.

**Visualization Off**
![Visualization Off](images/vizOff.png)

* scattered and coherent grids continue to scale without diminishing performance, implying $O(1)$ runtime.

**Block Size**
![Block Size](images/blocks.png)

* Block Size scaling does not affect FPS much, if at all.
