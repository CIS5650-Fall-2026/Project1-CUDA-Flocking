**University of Pennsylvania, CIS 5650: GPU Programming and Architecture,
Project 1 - Flocking**

* Walson Li
  * [LinkedIn](https://www.linkedin.com/in/walsonli), [personal website](https://www.walsonli.com)
* Tested on: Windows 11 Home, i5-10300H @ 2.50GHz, RTX 2060 6GB (Personal Laptop)

### Boid Simulation

This one is with 125,000 boids:

![Boid GIF](images/uniform_coherent_125000boid.gif)

#### The boids follow three rules:

1. Go towards the center of mass of neighboring boids
2. Don't get too close to other boids
3. Go in the direction of nearby boids

### Here are three kernel implementations:

#### Version 1: Check all boids in parallel

This was the naive approach, and it had the worst performance.
Each boid was checking all other boid locations even though there were distance caps for the three boid rules.

#### Version 2: Split up volume with spatial grid and only check nearby

This was an improvement on version 1 because the volume was separated into little sections, and only the sections that can be affected by the boid rules (accounting for max distance) are checked.
This results in way less comparisons and better performance.

#### Version 3: Enhancement of version 2, with position and velocity in contiguous memory

This further improved the performance, by putting position and velocity in contiguous memory to match boid ordering in the grids.

### Run results

![Boids vs FPS visualization on](images/boidsFpsOn.png)

| Boid count | Naive approach (fps) | Uniform Grid (fps) | Coherent Grid (fps) |
|-|-|-|-|
| 5000 | 378 | 770 |780 |
|45000|	18.5 | 565 | 710 |
|85000|	5.5 | 403 | 640 |
|125000| 2.7 | 270 | 470 |

With visualization on, at 5000 boids, the uniform and coherent kernels had nearly 800 frames per second.
The naive approach consistently did worse, and was hit hard by an increase in boid count.

![Boids vs FPS visualization off](images/boidsFpsOff.png)

| Boid count | Naive approach (fps) | Uniform Grid (fps) | Coherent Grid (fps) |
|-|-|-|-|
| 5000 | 470 | 2000 |2140 |
|45000|	18.7 | 913 | 1600 |
|85000|	5.5 | 530 | 1200 |
|125000| 2.7 | 330 | 800 |

With visualization off, the frames per second was way higher for uniform and coherent.
The naive approach also had frame increases, but once boid count increased, it had basically the same performance as the non-visualization runs.

As expected, for all the approaches, increasing the boid number caused decreased performance.
The naive approach was hit really hard though because it's checking so many neighbors.
It even froze a few times and hit 0 fps.

Similarly, with the coherent approach, I think it did better than the uniform grid because memory was contiguous so most of the time it is already in cache,
while the uniform approach had many cache misses.

![Block size vs fps](images/blockSize_fps.png)

In terms of block size, it doesn't seem to have too big of an affect on the performance (tested on 5000 boids).
I think that's because blocks actually run side by side on the GPU instead of one after another, so it's more about how many blocks can run at once rather than how big each block is.

![Neighboring cells vs fps](images/neighbors_vs_fps.png)

The number of neighboring cells also doesn't seem to have too big of an affect on the performance (tested on 5000 boids).
I think it's because with the same amount of boids, there will be less boids per cell, so there will be extra loops, but less time per loop.

### Some more boid gifs

I adjusted the wall logic and some settings for a "bouncy" ball:

![Boid GIF](images/bouncy_ball.gif)

This is the normal one with 5000 boids:

![Boid GIF](images/uniform_coherent_5000boid.gif)

This is with rule 1 (move to closest mass) enhanced:

![Boid GIF](images/enhanced_rule1.gif)