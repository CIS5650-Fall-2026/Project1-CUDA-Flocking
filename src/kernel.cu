#define GLM_FORCE_CUDA

#include <cuda.h>
#include "kernel.h"
#include "utilityCore.hpp"

#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>

#include <thrust/sort.h>
#include <thrust/execution_policy.h>
#include <thrust/random.h>
#include <thrust/device_vector.h>

#include <glm/glm.hpp>

// LOOK-2.1 potentially useful for doing grid-based neighbor search
#ifndef imax
#define imax( a, b ) ( ((a) > (b)) ? (a) : (b) )
#endif

#ifndef imin
#define imin( a, b ) ( ((a) < (b)) ? (a) : (b) )
#endif

#define checkCUDAErrorWithLine(msg) checkCUDAError(msg, __LINE__)

/**
* Check for CUDA errors; print and exit if there was a problem.
*/
void checkCUDAError(const char *msg, int line = -1) {
  cudaError_t err = cudaGetLastError();
  if (cudaSuccess != err) {
    if (line >= 0) {
      fprintf(stderr, "Line %d: ", line);
    }
    fprintf(stderr, "Cuda error: %s: %s.\n", msg, cudaGetErrorString(err));
    exit(EXIT_FAILURE);
  }
}


/*****************
* Configuration *
*****************/

/*! Block size used for CUDA kernel launch. */
#define blockSize 128

// LOOK-1.2 Parameters for the boids algorithm.
// These worked well in our reference implementation.
#define rule1Distance 5.0f
#define rule2Distance 3.0f
#define rule3Distance 5.0f

#define rule1Scale 0.01f
#define rule2Scale 0.1f
#define rule3Scale 0.1f

#define maxSpeed 1.0f

/*! Size of the starting area in simulation space. */
#define scene_scale 100.0f

/***********************************************
* Kernel state (pointers are device pointers) *
***********************************************/

int numObjects;
dim3 threadsPerBlock(blockSize);

// LOOK-1.2 - These buffers are here to hold all your boid information.
// These get allocated for you in Boids::initSimulation.
// Consider why you would need two velocity buffers in a simulation where each
// boid cares about its neighbors' velocities.
// These are called ping-pong buffers.
glm::vec3 *dev_pos;
glm::vec3 *dev_vel1;
glm::vec3 *dev_vel2;

// LOOK-2.1 - these are NOT allocated for you. You'll have to set up the thrust
// pointers on your own too.

// For efficient sorting and the uniform grid. These should always be parallel.
int *dev_particleArrayIndices; // What index in dev_pos and dev_velX represents this particle?
int *dev_particleGridIndices; // What grid cell is this particle in?
// needed for use with thrust
thrust::device_ptr<int> dev_thrust_particleArrayIndices;
thrust::device_ptr<int> dev_thrust_particleGridIndices;

int *dev_gridCellStartIndices; // What part of dev_particleArrayIndices belongs
int *dev_gridCellEndIndices;   // to this cell?

// consider what additional buffers you might need to reshuffle
// the position and velocity data to be coherent within cells.
glm::vec3* dev_pos_coherent;
glm::vec3* dev_vel_coherent;

// LOOK-2.1 - Grid parameters based on simulation parameters.
// These are automatically computed for you in Boids::initSimulation
int gridCellCount;
int gridSideCount;
float gridCellWidth;
float gridInverseCellWidth;
glm::vec3 gridMinimum;

/******************
* initSimulation *
******************/

__host__ __device__ unsigned int hash(unsigned int a) {
  a = (a + 0x7ed55d16) + (a << 12);
  a = (a ^ 0xc761c23c) ^ (a >> 19);
  a = (a + 0x165667b1) + (a << 5);
  a = (a + 0xd3a2646c) ^ (a << 9);
  a = (a + 0xfd7046c5) + (a << 3);
  a = (a ^ 0xb55a4f09) ^ (a >> 16);
  return a;
}

/**
* LOOK-1.2 - this is a typical helper function for a CUDA kernel.
* Function for generating a random vec3.
*/
__host__ __device__ glm::vec3 generateRandomVec3(float time, int index) {
  thrust::default_random_engine rng(hash((int)(index * time)));
  thrust::uniform_real_distribution<float> unitDistrib(-1, 1);

  return glm::vec3((float)unitDistrib(rng), (float)unitDistrib(rng), (float)unitDistrib(rng));
}

/**
* LOOK-1.2 - This is a basic CUDA kernel.
* CUDA kernel for generating boids with a specified mass randomly around the star.
*/
__global__ void kernGenerateRandomPosArray(int time, int N, glm::vec3 * arr, float scale) {
  int index = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (index < N) {
    glm::vec3 rand = generateRandomVec3(time, index);
    arr[index].x = scale * rand.x;
    arr[index].y = scale * rand.y;
    arr[index].z = scale * rand.z;
  }
}

/**
* Initialize memory, update some globals
*/
void Boids::initSimulation(int N) {
  numObjects = N;
  dim3 fullBlocksPerGrid((N + blockSize - 1) / blockSize);

  // LOOK-1.2 - This is basic CUDA memory management and error checking.
  // Don't forget to cudaFree in  Boids::endSimulation.
  cudaMalloc((void**)&dev_pos, N * sizeof(glm::vec3));
  checkCUDAErrorWithLine("cudaMalloc dev_pos failed!");

  cudaMalloc((void**)&dev_vel1, N * sizeof(glm::vec3));
  checkCUDAErrorWithLine("cudaMalloc dev_vel1 failed!");

  cudaMalloc((void**)&dev_vel2, N * sizeof(glm::vec3));
  checkCUDAErrorWithLine("cudaMalloc dev_vel2 failed!");

  // Initialize velocity to 0
  cudaMemset(dev_vel1, 0, N * sizeof(glm::vec3));
  checkCUDAErrorWithLine("cudaMemset dev_vel1 failed!");

  cudaMemset(dev_vel2, 0, N * sizeof(glm::vec3));
  checkCUDAErrorWithLine("cudaMemset dev_vel2 failed!");

  // LOOK-1.2 - This is a typical CUDA kernel invocation.
  kernGenerateRandomPosArray<<<fullBlocksPerGrid, blockSize>>>(1, numObjects,
    dev_pos, scene_scale);
  checkCUDAErrorWithLine("kernGenerateRandomPosArray failed!");

  // LOOK-2.1 computing grid params
  gridCellWidth =
      2.0f * std::max(
          std::max(rule1Distance, rule2Distance),
          rule3Distance);

  int halfSideCount = (int)(scene_scale / gridCellWidth) + 1;
  gridSideCount = 2 * halfSideCount;

  gridCellCount = gridSideCount * gridSideCount * gridSideCount;
  gridInverseCellWidth = 1.0f / gridCellWidth;
  float halfGridWidth = gridCellWidth * halfSideCount;
  gridMinimum.x -= halfGridWidth;
  gridMinimum.y -= halfGridWidth;
  gridMinimum.z -= halfGridWidth;

  // Part 2.1 grid buffers
  cudaMalloc((void**)&dev_particleArrayIndices,
      N * sizeof(int));
  checkCUDAErrorWithLine(
      "cudaMalloc dev_particleArrayIndices failed!");

  cudaMalloc((void**)&dev_particleGridIndices,
      N * sizeof(int));
  checkCUDAErrorWithLine(
      "cudaMalloc dev_particleGridIndices failed!");

  cudaMalloc((void**)&dev_gridCellStartIndices,
      gridCellCount * sizeof(int));
  checkCUDAErrorWithLine(
      "cudaMalloc dev_gridCellStartIndices failed!");

  cudaMalloc((void**)&dev_gridCellEndIndices,
      gridCellCount * sizeof(int));
  checkCUDAErrorWithLine(
      "cudaMalloc dev_gridCellEndIndices failed!");

  // Thrust wrappers around our raw CUDA arrays
  dev_thrust_particleArrayIndices =
      thrust::device_ptr<int>(dev_particleArrayIndices);

  dev_thrust_particleGridIndices =
      thrust::device_ptr<int>(dev_particleGridIndices);

  // Allocate coherent-grid buffers
  cudaMalloc((void**)&dev_pos_coherent,
      N * sizeof(glm::vec3));
  checkCUDAErrorWithLine(
      "cudaMalloc dev_pos_coherent failed!");

  cudaMalloc((void**)&dev_vel_coherent,
      N * sizeof(glm::vec3));
  checkCUDAErrorWithLine(
      "cudaMalloc dev_vel_coherent failed!");

  cudaDeviceSynchronize();
}


/******************
* copyBoidsToVBO *
******************/

/**
* Copy the boid positions into the VBO so that they can be drawn by OpenGL.
*/
__global__ void kernCopyPositionsToVBO(int N, glm::vec3 *pos, float *vbo, float s_scale) {
  int index = threadIdx.x + (blockIdx.x * blockDim.x);

  float c_scale = -1.0f / s_scale;

  if (index < N) {
    vbo[4 * index + 0] = pos[index].x * c_scale;
    vbo[4 * index + 1] = pos[index].y * c_scale;
    vbo[4 * index + 2] = pos[index].z * c_scale;
    vbo[4 * index + 3] = 1.0f;
  }
}

__global__ void kernCopyVelocitiesToVBO(int N, glm::vec3 *vel, float *vbo, float s_scale) {
  int index = threadIdx.x + (blockIdx.x * blockDim.x);

  if (index < N) {
    vbo[4 * index + 0] = vel[index].x + 0.3f;
    vbo[4 * index + 1] = vel[index].y + 0.3f;
    vbo[4 * index + 2] = vel[index].z + 0.3f;
    vbo[4 * index + 3] = 1.0f;
  }
}

/**
* Wrapper for call to the kernCopyboidsToVBO CUDA kernel.
*/
void Boids::copyBoidsToVBO(float *vbodptr_positions, float *vbodptr_velocities) {
  dim3 fullBlocksPerGrid((numObjects + blockSize - 1) / blockSize);

  kernCopyPositionsToVBO << <fullBlocksPerGrid, blockSize >> >(numObjects, dev_pos, vbodptr_positions, scene_scale);
  kernCopyVelocitiesToVBO << <fullBlocksPerGrid, blockSize >> >(numObjects, dev_vel1, vbodptr_velocities, scene_scale);

  checkCUDAErrorWithLine("copyBoidsToVBO failed!");

  cudaDeviceSynchronize();
}


/******************
* stepSimulation *
******************/

/**
* LOOK-1.2 You can use this as a helper for kernUpdateVelocityBruteForce.
* __device__ code can be called from a __global__ context
* Compute the new velocity on the body with index `iSelf` due to the `N` boids
* in the `pos` and `vel` arrays.
*/
__device__ glm::vec3 computeVelocityChange(int N, int iSelf, const glm::vec3 *pos, const glm::vec3 *vel) {
  // Rule 1: boids fly towards their local perceived center of mass, which excludes themselves
  // Rule 2: boids try to stay a distance d away from each other
  // Rule 3: boids try to match the speed of surrounding boids
    glm::vec3 perceivedCenter(0.0f);
    glm::vec3 separation(0.0f);
    glm::vec3 perceivedVelocity(0.0f);

    int numNeighborsRule1 = 0;
    int numNeighborsRule3 = 0;

    glm::vec3 selfPos = pos[iSelf];

    for (int i = 0; i < N; i++) {

        if (i == iSelf) {
            continue;
        }

        glm::vec3 difference = pos[i] - selfPos;
        float distance = glm::length(difference);

        // Rule 1: cohesion
        if (distance < rule1Distance) {
            perceivedCenter += pos[i];
            numNeighborsRule1++;
        }

        // Rule 2: separation
        if (distance < rule2Distance) {
            separation -= difference;
        }

        // Rule 3: alignment
        if (distance < rule3Distance) {
            perceivedVelocity += vel[i];
            numNeighborsRule3++;
        }
    }

    glm::vec3 velocityChange(0.0f);

    // Rule 1
    if (numNeighborsRule1 > 0) {
        perceivedCenter /= (float)numNeighborsRule1;
        velocityChange +=
            (perceivedCenter - selfPos) * rule1Scale;
    }

    // Rule 2
    velocityChange += separation * rule2Scale;

    // Rule 3
    if (numNeighborsRule3 > 0) {
        perceivedVelocity /= (float)numNeighborsRule3;
        velocityChange += perceivedVelocity * rule3Scale;
    }

    return velocityChange;
}

/**
* For each of the `N` bodies, update its position based on its current velocity.
*/
__global__ void kernUpdateVelocityBruteForce(int N, glm::vec3 *pos,
  glm::vec3 *vel1, glm::vec3 *vel2) {
    int index = threadIdx.x + blockIdx.x * blockDim.x;

    if (index >= N) {
        return;
    }

    glm::vec3 newVelocity =
        vel1[index] + computeVelocityChange(N, index, pos, vel1);

    float speed = glm::length(newVelocity);

    if (speed > maxSpeed) {
        newVelocity = glm::normalize(newVelocity) * maxSpeed;
    }

    vel2[index] = newVelocity;
}

/**
* LOOK-1.2 Since this is pretty trivial, we implemented it for you.
* For each of the `N` bodies, update its position based on its current velocity.
*/
__global__ void kernUpdatePos(int N, float dt, glm::vec3 *pos, glm::vec3 *vel) {
  // Update position by velocity
  int index = threadIdx.x + (blockIdx.x * blockDim.x);
  if (index >= N) {
    return;
  }
  glm::vec3 thisPos = pos[index];
  thisPos += vel[index] * dt;

  // Wrap the boids around so we don't lose them
  thisPos.x = thisPos.x < -scene_scale ? scene_scale : thisPos.x;
  thisPos.y = thisPos.y < -scene_scale ? scene_scale : thisPos.y;
  thisPos.z = thisPos.z < -scene_scale ? scene_scale : thisPos.z;

  thisPos.x = thisPos.x > scene_scale ? -scene_scale : thisPos.x;
  thisPos.y = thisPos.y > scene_scale ? -scene_scale : thisPos.y;
  thisPos.z = thisPos.z > scene_scale ? -scene_scale : thisPos.z;

  pos[index] = thisPos;
}

// LOOK-2.1 Consider this method of computing a 1D index from a 3D grid index.
// LOOK-2.3 Looking at this method, what would be the most memory efficient
//          order for iterating over neighboring grid cells?
//          for(x)
//            for(y)
//             for(z)? Or some other order?
__device__ int gridIndex3Dto1D(int x, int y, int z, int gridResolution) {
  return x + y * gridResolution + z * gridResolution * gridResolution;
}

__global__ void kernComputeIndices(int N, int gridResolution,
  glm::vec3 gridMin, float inverseCellWidth,
  glm::vec3 *pos, int *indices, int *gridIndices) {
    int index = threadIdx.x + blockIdx.x * blockDim.x;

    if (index >= N) {
        return;
    }

    glm::vec3 relativePos = pos[index] - gridMin;

    int x = (int)floorf(relativePos.x * inverseCellWidth);
    int y = (int)floorf(relativePos.y * inverseCellWidth);
    int z = (int)floorf(relativePos.z * inverseCellWidth);

    // Defensive clamping in case a particle is exactly on an edge.
    x = imax(0, imin(x, gridResolution - 1));
    y = imax(0, imin(y, gridResolution - 1));
    z = imax(0, imin(z, gridResolution - 1));

    // Pointer back to the original particle.
    indices[index] = index;

    // Which uniform-grid cell contains this particle?
    gridIndices[index] =
        gridIndex3Dto1D(x, y, z, gridResolution);
}

// LOOK-2.1 Consider how this could be useful for indicating that a cell
//          does not enclose any boids
__global__ void kernResetIntBuffer(int N, int *intBuffer, int value) {
  int index = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (index < N) {
    intBuffer[index] = value;
  }
}

__global__ void kernIdentifyCellStartEnd(int N, int *particleGridIndices,
  int *gridCellStartIndices, int *gridCellEndIndices) {
    int index = threadIdx.x + blockIdx.x * blockDim.x;

    if (index >= N) {
        return;
    }

    int currentGridIndex = particleGridIndices[index];

    // First particle always begins a cell.
    if (index == 0) {
        gridCellStartIndices[currentGridIndex] = 0;
    }
    else {
        int previousGridIndex =
            particleGridIndices[index - 1];

        // Crossing from one cell to another.
        if (currentGridIndex != previousGridIndex) {
            gridCellStartIndices[currentGridIndex] = index;

            // End is EXCLUSIVE.
            gridCellEndIndices[previousGridIndex] = index;
        }
    }

    // Last particle closes its cell.
    if (index == N - 1) {
        gridCellEndIndices[currentGridIndex] = N;
    }
}

__global__ void kernReshuffleCoherent(
    int N,
    int* particleArrayIndices,
    glm::vec3* pos,
    glm::vec3* vel,
    glm::vec3* posCoherent,
    glm::vec3* velCoherent) {

    int index = threadIdx.x + blockIdx.x * blockDim.x;

    if (index >= N) {
        return;
    }

    int originalIndex = particleArrayIndices[index];

    posCoherent[index] = pos[originalIndex];
    velCoherent[index] = vel[originalIndex];
}

__global__ void kernUpdateVelNeighborSearchScattered(
  int N, int gridResolution, glm::vec3 gridMin,
  float inverseCellWidth, float cellWidth,
  int *gridCellStartIndices, int *gridCellEndIndices,
  int *particleArrayIndices,
  glm::vec3 *pos, glm::vec3 *vel1, glm::vec3 *vel2) {
  // Update a boid's velocity using the uniform grid to reduce
  // the number of boids that need to be checked.
  // - Identify the grid cell that this particle is in
  // - Identify which cells may contain neighbors. This isn't always 8.
  // - For each cell, read the start/end indices in the boid pointer array.
  // - Access each boid in the cell and compute velocity change from
  //   the boids rules, if this boid is within the neighborhood distance.
  // - Clamp the speed change before putting the new speed in vel2
    int index = threadIdx.x + blockIdx.x * blockDim.x;

    if (index >= N) {
        return;
    }

    glm::vec3 selfPos = pos[index];

    // Determine this boid's cell.
    glm::vec3 relativePos = selfPos - gridMin;

    int gridX =
        (int)floorf(relativePos.x * inverseCellWidth);
    int gridY =
        (int)floorf(relativePos.y * inverseCellWidth);
    int gridZ =
        (int)floorf(relativePos.z * inverseCellWidth);

    gridX = imax(0, imin(gridX, gridResolution - 1));
    gridY = imax(0, imin(gridY, gridResolution - 1));
    gridZ = imax(0, imin(gridZ, gridResolution - 1));

    // Find the center of our current cell.
    float centerX =
        gridMin.x + (gridX + 0.5f) * cellWidth;

    float centerY =
        gridMin.y + (gridY + 0.5f) * cellWidth;

    float centerZ =
        gridMin.z + (gridZ + 0.5f) * cellWidth;

    /*
     * Cell width is twice the maximum neighborhood distance.
     *
     * Therefore, for each axis, a boid can only possibly
     * interact with particles in:
     *
     *   current cell + ONE adjacent cell.
     *
     * Which adjacent cell matters depends on which half of
     * the current cell the boid occupies.
     *
     * 2 choices in X *
     * 2 choices in Y *
     * 2 choices in Z = 8 possible cells.
     */

    int startX =
    selfPos.x < centerX ? gridX - 1 : gridX;
    
    int startY =
    selfPos.y < centerY ? gridY - 1 : gridY;
    
    int startZ =
    selfPos.z < centerZ ? gridZ - 1 : gridZ;

    glm::vec3 perceivedCenter(0.0f);
    glm::vec3 separation(0.0f);
    glm::vec3 perceivedVelocity(0.0f);

    int numNeighborsRule1 = 0;
    int numNeighborsRule3 = 0;

    // z outer / x inner because X is contiguous in the
    // gridIndex3Dto1D layout.
    for (int zOffset = 0; zOffset <= 1; zOffset++) {

        int z = startZ + zOffset;

        if (z < 0 || z >= gridResolution) {
            continue;
        }

        for (int yOffset = 0; yOffset <= 1; yOffset++) {

            int y = startY + yOffset;

            if (y < 0 || y >= gridResolution) {
                continue;
            }

            for (int xOffset = 0; xOffset <= 1; xOffset++) {

                int x = startX + xOffset;

                if (x < 0 || x >= gridResolution) {
                    continue;
                }

                int cellIndex =
                    gridIndex3Dto1D(
                        x,
                        y,
                        z,
                        gridResolution);

                int cellStart =
                    gridCellStartIndices[cellIndex];

                // -1 means this cell contains no particles.
                if (cellStart == -1) {
                    continue;
                }

                int cellEnd =
                    gridCellEndIndices[cellIndex];

                for (int i = cellStart; i < cellEnd; i++) {

                    int neighborIndex =
                        particleArrayIndices[i];

                    if (neighborIndex == index) {
                        continue;
                    }

                    glm::vec3 difference =
                        pos[neighborIndex] - selfPos;

                    float distance =
                        glm::length(difference);

                    // Rule 1: cohesion
                    if (distance < rule1Distance) {
                        perceivedCenter += pos[neighborIndex];
                        numNeighborsRule1++;
                    }

                    // Rule 2: separation
                    if (distance < rule2Distance) {
                        separation -= difference;
                    }

                    // Rule 3: alignment
                    if (distance < rule3Distance) {
                        perceivedVelocity += vel1[neighborIndex];
                        numNeighborsRule3++;
                    }
                }
            }
        }
    }

    glm::vec3 velocityChange(0.0f);

    if (numNeighborsRule1 > 0) {
        perceivedCenter /= (float)numNeighborsRule1;

        velocityChange +=
            (perceivedCenter - selfPos)
            * rule1Scale;
    }

    velocityChange +=
        separation * rule2Scale;

    if (numNeighborsRule3 > 0) {
        perceivedVelocity /=
            (float)numNeighborsRule3;

        velocityChange +=
            perceivedVelocity * rule3Scale;
    }

    glm::vec3 newVelocity =
        vel1[index] + velocityChange;

    float speed =
        glm::length(newVelocity);

    if (speed > maxSpeed) {
        newVelocity =
            glm::normalize(newVelocity) * maxSpeed;
    }

    vel2[index] = newVelocity;
}

__global__ void kernUpdateVelNeighborSearchCoherent(
  int N, int gridResolution, glm::vec3 gridMin,
  float inverseCellWidth, float cellWidth,
  int *gridCellStartIndices, int *gridCellEndIndices,
  glm::vec3 *pos, glm::vec3 *vel1, glm::vec3 *vel2) {
  // TODO-2.3 - This should be very similar to kernUpdateVelNeighborSearchScattered,
  // except with one less level of indirection.
  // This should expect gridCellStartIndices and gridCellEndIndices to refer
  // directly to pos and vel1.
  // - Identify the grid cell that this particle is in
  // - Identify which cells may contain neighbors. This isn't always 8.
  // - For each cell, read the start/end indices in the boid pointer array.
  //   DIFFERENCE: For best results, consider what order the cells should be
  //   checked in to maximize the memory benefits of reordering the boids data.
  // - Access each boid in the cell and compute velocity change from
  //   the boids rules, if this boid is within the neighborhood distance.
  // - Clamp the speed change before putting the new speed in vel2
    int index = threadIdx.x + blockIdx.x * blockDim.x;

    if (index >= N) {
        return;
    }

    glm::vec3 selfPos = pos[index];

    // Determine this boid's grid cell
    glm::vec3 relativePos = selfPos - gridMin;

    int gridX =
        (int)floorf(relativePos.x * inverseCellWidth);

    int gridY =
        (int)floorf(relativePos.y * inverseCellWidth);

    int gridZ =
        (int)floorf(relativePos.z * inverseCellWidth);

    gridX = imax(0, imin(gridX, gridResolution - 1));
    gridY = imax(0, imin(gridY, gridResolution - 1));
    gridZ = imax(0, imin(gridZ, gridResolution - 1));

    // Find the center of the current cell
    float centerX =
        gridMin.x + (gridX + 0.5f) * cellWidth;

    float centerY =
        gridMin.y + (gridY + 0.5f) * cellWidth;

    float centerZ =
        gridMin.z + (gridZ + 0.5f) * cellWidth;

    // Choose the neighboring cell in each direction
    int startX =
        selfPos.x < centerX ? gridX - 1 : gridX;

    int startY =
        selfPos.y < centerY ? gridY - 1 : gridY;

    int startZ =
        selfPos.z < centerZ ? gridZ - 1 : gridZ;

    glm::vec3 perceivedCenter(0.0f);
    glm::vec3 separation(0.0f);
    glm::vec3 perceivedVelocity(0.0f);

    int numNeighborsRule1 = 0;
    int numNeighborsRule3 = 0;

    // Search the possible neighboring cells
    for (int zOffset = 0; zOffset <= 1; zOffset++) {

        int z = startZ + zOffset;

        if (z < 0 || z >= gridResolution) {
            continue;
        }

        for (int yOffset = 0; yOffset <= 1; yOffset++) {

            int y = startY + yOffset;

            if (y < 0 || y >= gridResolution) {
                continue;
            }

            for (int xOffset = 0; xOffset <= 1; xOffset++) {

                int x = startX + xOffset;

                if (x < 0 || x >= gridResolution) {
                    continue;
                }

                int cellIndex =
                    gridIndex3Dto1D(
                        x,
                        y,
                        z,
                        gridResolution);

                int cellStart =
                    gridCellStartIndices[cellIndex];

                if (cellStart == -1) {
                    continue;
                }

                int cellEnd =
                    gridCellEndIndices[cellIndex];

                // Particle data is already coherent
                for (int i = cellStart; i < cellEnd; i++) {

                    if (i == index) {
                        continue;
                    }

                    glm::vec3 difference =
                        pos[i] - selfPos;

                    float distance =
                        glm::length(difference);

                    // Rule 1: cohesion
                    if (distance < rule1Distance) {
                        perceivedCenter += pos[i];
                        numNeighborsRule1++;
                    }

                    // Rule 2: separation
                    if (distance < rule2Distance) {
                        separation -= difference;
                    }

                    // Rule 3: alignment
                    if (distance < rule3Distance) {
                        perceivedVelocity += vel1[i];
                        numNeighborsRule3++;
                    }
                }
            }
        }
    }

    glm::vec3 velocityChange(0.0f);

    if (numNeighborsRule1 > 0) {
        perceivedCenter /=
            (float)numNeighborsRule1;

        velocityChange +=
            (perceivedCenter - selfPos)
            * rule1Scale;
    }

    velocityChange +=
        separation * rule2Scale;

    if (numNeighborsRule3 > 0) {
        perceivedVelocity /=
            (float)numNeighborsRule3;

        velocityChange +=
            perceivedVelocity * rule3Scale;
    }

    glm::vec3 newVelocity =
        vel1[index] + velocityChange;

    float speed =
        glm::length(newVelocity);

    if (speed > maxSpeed) {
        newVelocity =
            glm::normalize(newVelocity) * maxSpeed;
    }

    vel2[index] = newVelocity;
}

/**
* Step the entire N-body simulation by `dt` seconds.
*/
void Boids::stepSimulationNaive(float dt) {
    dim3 fullBlocksPerGrid(
        (numObjects + blockSize - 1) / blockSize);

    // Compute new velocities into dev_vel2
    kernUpdateVelocityBruteForce << <fullBlocksPerGrid, blockSize >> > (
        numObjects,
        dev_pos,
        dev_vel1,
        dev_vel2);

    checkCUDAErrorWithLine(
        "kernUpdateVelocityBruteForce failed!");

    // Update positions using the newly computed velocities
    kernUpdatePos << <fullBlocksPerGrid, blockSize >> > (
        numObjects,
        dt,
        dev_pos,
        dev_vel2);

    checkCUDAErrorWithLine(
        "kernUpdatePos failed!");

    // Ping-pong velocity buffers
    glm::vec3* temp = dev_vel1;
    dev_vel1 = dev_vel2;
    dev_vel2 = temp;

    cudaDeviceSynchronize();
}

void Boids::stepSimulationScatteredGrid(float dt) {
  // Uniform Grid Neighbor search using Thrust sort.
  // In Parallel:
  // - label each particle with its array index as well as its grid index.
  //   Use 2x width grids.
  // - Unstable key sort using Thrust. A stable sort isn't necessary, but you
  //   are welcome to do a performance comparison.
  // - Naively unroll the loop for finding the start and end indices of each
  //   cell's data pointers in the array of boid indices
  // - Perform velocity updates using neighbor search
  // - Update positions
  // - Ping-pong buffers as needed
    dim3 fullBlocksPerGrid(
        (numObjects + blockSize - 1) / blockSize);

    dim3 fullBlocksForCells(
        (gridCellCount + blockSize - 1) / blockSize);

    // 1. Compute each particle's array index + grid-cell index.

    kernComputeIndices << <fullBlocksPerGrid, blockSize >> > (
        numObjects,
        gridSideCount,
        gridMinimum,
        gridInverseCellWidth,
        dev_pos,
        dev_particleArrayIndices,
        dev_particleGridIndices);

    checkCUDAErrorWithLine(
        "kernComputeIndices failed!");

    // 2. Sort particles by grid-cell index.

    thrust::sort_by_key(
        dev_thrust_particleGridIndices,
        dev_thrust_particleGridIndices + numObjects,
        dev_thrust_particleArrayIndices);

    checkCUDAErrorWithLine(
        "thrust sort_by_key failed!");

    // 3. Reset cell start/end arrays.

    kernResetIntBuffer << <fullBlocksForCells, blockSize >> > (
        gridCellCount,
        dev_gridCellStartIndices,
        -1);

    kernResetIntBuffer << <fullBlocksForCells, blockSize >> > (
        gridCellCount,
        dev_gridCellEndIndices,
        -1);

    checkCUDAErrorWithLine(
        "kernResetIntBuffer failed!");

    // 4. Determine the beginning/end of every occupied cell.

    kernIdentifyCellStartEnd << <fullBlocksPerGrid, blockSize >> > (
        numObjects,
        dev_particleGridIndices,
        dev_gridCellStartIndices,
        dev_gridCellEndIndices);

    checkCUDAErrorWithLine(
        "kernIdentifyCellStartEnd failed!");

    // 5. Compute velocities using only nearby grid cells.

    kernUpdateVelNeighborSearchScattered
        << <fullBlocksPerGrid, blockSize >> > (
            numObjects,
            gridSideCount,
            gridMinimum,
            gridInverseCellWidth,
            gridCellWidth,
            dev_gridCellStartIndices,
            dev_gridCellEndIndices,
            dev_particleArrayIndices,
            dev_pos,
            dev_vel1,
            dev_vel2);

    checkCUDAErrorWithLine(
        "kernUpdateVelNeighborSearchScattered failed!");

    // 6. Move particles using the new velocities.

    kernUpdatePos << <fullBlocksPerGrid, blockSize >> > (
        numObjects,
        dt,
        dev_pos,
        dev_vel2);

    checkCUDAErrorWithLine(
        "kernUpdatePos scattered failed!");

    // 7. Ping-pong velocity buffers.

    glm::vec3* temp = dev_vel1;
    dev_vel1 = dev_vel2;
    dev_vel2 = temp;


    cudaDeviceSynchronize();

    checkCUDAErrorWithLine(
        "stepSimulationScatteredGrid failed!");
}

void Boids::stepSimulationCoherentGrid(float dt) {
  // TODO-2.3 - start by copying Boids::stepSimulationNaiveGrid
  // Uniform Grid Neighbor search using Thrust sort on cell-coherent data.
  // In Parallel:
  // - Label each particle with its array index as well as its grid index.
  //   Use 2x width grids
  // - Unstable key sort using Thrust. A stable sort isn't necessary, but you
  //   are welcome to do a performance comparison.
  // - Naively unroll the loop for finding the start and end indices of each
  //   cell's data pointers in the array of boid indices
  // - BIG DIFFERENCE: use the rearranged array index buffer to reshuffle all
  //   the particle data in the simulation array.
  //   CONSIDER WHAT ADDITIONAL BUFFERS YOU NEED
  // - Perform velocity updates using neighbor search
  // - Update positions
  // - Ping-pong buffers as needed. THIS MAY BE DIFFERENT FROM BEFORE.
    dim3 fullBlocksPerGrid(
        (numObjects + blockSize - 1) / blockSize);

    dim3 fullBlocksForCells(
        (gridCellCount + blockSize - 1) / blockSize);

    // Compute particle and grid indices
    kernComputeIndices << <fullBlocksPerGrid, blockSize >> > (
        numObjects,
        gridSideCount,
        gridMinimum,
        gridInverseCellWidth,
        dev_pos,
        dev_particleArrayIndices,
        dev_particleGridIndices);

    checkCUDAErrorWithLine(
        "coherent kernComputeIndices failed!");

    // Sort particles by grid cell
    thrust::sort_by_key(
        dev_thrust_particleGridIndices,
        dev_thrust_particleGridIndices + numObjects,
        dev_thrust_particleArrayIndices);

    checkCUDAErrorWithLine(
        "coherent thrust sort_by_key failed!");

    // Reset cell start/end arrays
    kernResetIntBuffer << <fullBlocksForCells, blockSize >> > (
        gridCellCount,
        dev_gridCellStartIndices,
        -1);

    kernResetIntBuffer << <fullBlocksForCells, blockSize >> > (
        gridCellCount,
        dev_gridCellEndIndices,
        -1);

    checkCUDAErrorWithLine(
        "coherent kernResetIntBuffer failed!");

    // Find the particle range belonging to each cell
    kernIdentifyCellStartEnd << <fullBlocksPerGrid, blockSize >> > (
        numObjects,
        dev_particleGridIndices,
        dev_gridCellStartIndices,
        dev_gridCellEndIndices);

    checkCUDAErrorWithLine(
        "coherent kernIdentifyCellStartEnd failed!");

    // Reorder positions and velocities by grid cell
    kernReshuffleCoherent << <fullBlocksPerGrid, blockSize >> > (
        numObjects,
        dev_particleArrayIndices,
        dev_pos,
        dev_vel1,
        dev_pos_coherent,
        dev_vel_coherent);

    checkCUDAErrorWithLine(
        "kernReshuffleCoherent failed!");

    // Compute new velocities using coherent data
    kernUpdateVelNeighborSearchCoherent
        << <fullBlocksPerGrid, blockSize >> > (
            numObjects,
            gridSideCount,
            gridMinimum,
            gridInverseCellWidth,
            gridCellWidth,
            dev_gridCellStartIndices,
            dev_gridCellEndIndices,
            dev_pos_coherent,
            dev_vel_coherent,
            dev_vel2);

    checkCUDAErrorWithLine(
        "kernUpdateVelNeighborSearchCoherent failed!");

    // Update coherent positions
    kernUpdatePos << <fullBlocksPerGrid, blockSize >> > (
        numObjects,
        dt,
        dev_pos_coherent,
        dev_vel2);

    checkCUDAErrorWithLine(
        "kernUpdatePos coherent failed!");

    // Make the coherent positions the current positions
    glm::vec3* tempPos = dev_pos;
    dev_pos = dev_pos_coherent;
    dev_pos_coherent = tempPos;

    // Make the new velocities the current velocities
    glm::vec3* tempVel = dev_vel1;
    dev_vel1 = dev_vel2;
    dev_vel2 = tempVel;

    cudaDeviceSynchronize();

    checkCUDAErrorWithLine(
        "stepSimulationCoherentGrid failed!");
}

void Boids::endSimulation() {
  cudaFree(dev_vel1);
  cudaFree(dev_vel2);
  cudaFree(dev_pos);

  cudaFree(dev_particleArrayIndices);
  cudaFree(dev_particleGridIndices);

  cudaFree(dev_gridCellStartIndices);
  cudaFree(dev_gridCellEndIndices);

  cudaFree(dev_pos_coherent);
  cudaFree(dev_vel_coherent);
}

void Boids::unitTest() {
  // LOOK-1.2 Feel free to write additional tests here.

  // test unstable sort
  int *dev_intKeys;
  int *dev_intValues;
  int N = 10;

  std::unique_ptr<int[]>intKeys{ new int[N] };
  std::unique_ptr<int[]>intValues{ new int[N] };

  intKeys[0] = 0; intValues[0] = 0;
  intKeys[1] = 1; intValues[1] = 1;
  intKeys[2] = 0; intValues[2] = 2;
  intKeys[3] = 3; intValues[3] = 3;
  intKeys[4] = 0; intValues[4] = 4;
  intKeys[5] = 2; intValues[5] = 5;
  intKeys[6] = 2; intValues[6] = 6;
  intKeys[7] = 0; intValues[7] = 7;
  intKeys[8] = 5; intValues[8] = 8;
  intKeys[9] = 6; intValues[9] = 9;

  cudaMalloc((void**)&dev_intKeys, N * sizeof(int));
  checkCUDAErrorWithLine("cudaMalloc dev_intKeys failed!");

  cudaMalloc((void**)&dev_intValues, N * sizeof(int));
  checkCUDAErrorWithLine("cudaMalloc dev_intValues failed!");

  dim3 fullBlocksPerGrid((N + blockSize - 1) / blockSize);

  std::cout << "before unstable sort: " << std::endl;
  for (int i = 0; i < N; i++) {
    std::cout << "  key: " << intKeys[i];
    std::cout << " value: " << intValues[i] << std::endl;
  }

  // How to copy data to the GPU
  cudaMemcpy(dev_intKeys, intKeys.get(), sizeof(int) * N, cudaMemcpyHostToDevice);
  cudaMemcpy(dev_intValues, intValues.get(), sizeof(int) * N, cudaMemcpyHostToDevice);

  // Wrap device vectors in thrust iterators for use with thrust.
  thrust::device_ptr<int> dev_thrust_keys(dev_intKeys);
  thrust::device_ptr<int> dev_thrust_values(dev_intValues);
  // LOOK-2.1 Example for using thrust::sort_by_key
  thrust::sort_by_key(dev_thrust_keys, dev_thrust_keys + N, dev_thrust_values);

  // How to copy data back to the CPU side from the GPU
  cudaMemcpy(intKeys.get(), dev_intKeys, sizeof(int) * N, cudaMemcpyDeviceToHost);
  cudaMemcpy(intValues.get(), dev_intValues, sizeof(int) * N, cudaMemcpyDeviceToHost);
  checkCUDAErrorWithLine("memcpy back failed!");

  std::cout << "after unstable sort: " << std::endl;
  for (int i = 0; i < N; i++) {
    std::cout << "  key: " << intKeys[i];
    std::cout << " value: " << intValues[i] << std::endl;
  }

  // cleanup
  cudaFree(dev_intKeys);
  cudaFree(dev_intValues);
  checkCUDAErrorWithLine("cudaFree failed!");

  // Test brute-force boids velocity update

  std::cout << std::endl;
  std::cout << "=== TEST: Brute Force Velocity ===" << std::endl;

  const int testN = 2;

  glm::vec3 hostPos[testN] = {
      glm::vec3(0.0f, 0.0f, 0.0f),
      glm::vec3(2.0f, 0.0f, 0.0f)
  };

  glm::vec3 hostVel1[testN] = {
      glm::vec3(0.0f, 0.0f, 0.0f),
      glm::vec3(0.0f, 0.0f, 0.0f)
  };

  glm::vec3 hostVel2[testN];

  glm::vec3* testDevPos = nullptr;
  glm::vec3* testDevVel1 = nullptr;
  glm::vec3* testDevVel2 = nullptr;

  cudaMalloc((void**)&testDevPos,
      testN * sizeof(glm::vec3));

  cudaMalloc((void**)&testDevVel1,
      testN * sizeof(glm::vec3));

  cudaMalloc((void**)&testDevVel2,
      testN * sizeof(glm::vec3));

  checkCUDAErrorWithLine(
      "unit test cudaMalloc failed!");

  cudaMemcpy(
      testDevPos,
      hostPos,
      testN * sizeof(glm::vec3),
      cudaMemcpyHostToDevice);

  cudaMemcpy(
      testDevVel1,
      hostVel1,
      testN * sizeof(glm::vec3),
      cudaMemcpyHostToDevice);

  checkCUDAErrorWithLine(
      "unit test cudaMemcpy to device failed!");

  kernUpdateVelocityBruteForce << <1, blockSize >> > (
      testN,
      testDevPos,
      testDevVel1,
      testDevVel2);

  cudaDeviceSynchronize();

  checkCUDAErrorWithLine(
      "unit test brute force kernel failed!");

  cudaMemcpy(
      hostVel2,
      testDevVel2,
      testN * sizeof(glm::vec3),
      cudaMemcpyDeviceToHost);

  checkCUDAErrorWithLine(
      "unit test cudaMemcpy back failed!");

  for (int i = 0; i < testN; i++) {
      std::cout
          << "Boid " << i
          << ": ("
          << hostVel2[i].x << ", "
          << hostVel2[i].y << ", "
          << hostVel2[i].z
          << ")"
          << std::endl;
  }

  const float epsilon = 0.0001f;

  bool pass =
      fabs(hostVel2[0].x - (-0.18f)) < epsilon &&
      fabs(hostVel2[0].y) < epsilon &&
      fabs(hostVel2[0].z) < epsilon &&
      fabs(hostVel2[1].x - 0.18f) < epsilon &&
      fabs(hostVel2[1].y) < epsilon &&
      fabs(hostVel2[1].z) < epsilon;

  if (pass) {
      std::cout << "PASS: brute-force velocity test" << std::endl;
  }
  else {
      std::cout << "FAIL: brute-force velocity test" << std::endl;
      std::cout << "Expected approximately:" << std::endl;
      std::cout << "Boid 0: (-0.18, 0, 0)" << std::endl;
      std::cout << "Boid 1: (0.18, 0, 0)" << std::endl;
  }

  cudaFree(testDevPos);
  cudaFree(testDevVel1);
  cudaFree(testDevVel2);

  checkCUDAErrorWithLine(
      "unit test cleanup failed!");

  // Test Part 2.1 uniform grid

  std::cout << std::endl;
  std::cout << "=== TEST: Part 2.1 Uniform Grid ===" << std::endl;

  dim3 testParticleBlocks(
      (numObjects + blockSize - 1) / blockSize);

  dim3 testCellBlocks(
      (gridCellCount + blockSize - 1) / blockSize);

  // Compute particle and grid indices
  kernComputeIndices << <testParticleBlocks, blockSize >> > (
      numObjects,
      gridSideCount,
      gridMinimum,
      gridInverseCellWidth,
      dev_pos,
      dev_particleArrayIndices,
      dev_particleGridIndices);

  // Sort particles by grid cell
  thrust::sort_by_key(
      dev_thrust_particleGridIndices,
      dev_thrust_particleGridIndices + numObjects,
      dev_thrust_particleArrayIndices);

  // Reset cell start/end arrays
  kernResetIntBuffer << <testCellBlocks, blockSize >> > (
      gridCellCount,
      dev_gridCellStartIndices,
      -1);

  kernResetIntBuffer << <testCellBlocks, blockSize >> > (
      gridCellCount,
      dev_gridCellEndIndices,
      -1);

  // Identify occupied cell ranges
  kernIdentifyCellStartEnd << <testParticleBlocks, blockSize >> > (
      numObjects,
      dev_particleGridIndices,
      dev_gridCellStartIndices,
      dev_gridCellEndIndices);

  cudaDeviceSynchronize();

  checkCUDAErrorWithLine(
      "uniform grid unit test kernels failed!");

  // Copy results back to CPU
  std::vector<int> hostGridIndices(numObjects);
  std::vector<int> hostParticleIndices(numObjects);
  std::vector<int> hostCellStarts(gridCellCount);
  std::vector<int> hostCellEnds(gridCellCount);
  std::vector<glm::vec3> hostSimulationPos(numObjects);

  cudaMemcpy(
      hostGridIndices.data(),
      dev_particleGridIndices,
      numObjects * sizeof(int),
      cudaMemcpyDeviceToHost);

  cudaMemcpy(
      hostParticleIndices.data(),
      dev_particleArrayIndices,
      numObjects * sizeof(int),
      cudaMemcpyDeviceToHost);

  cudaMemcpy(
      hostCellStarts.data(),
      dev_gridCellStartIndices,
      gridCellCount * sizeof(int),
      cudaMemcpyDeviceToHost);

  cudaMemcpy(
      hostCellEnds.data(),
      dev_gridCellEndIndices,
      gridCellCount * sizeof(int),
      cudaMemcpyDeviceToHost);

  cudaMemcpy(
      hostSimulationPos.data(),
      dev_pos,
      numObjects * sizeof(glm::vec3),
      cudaMemcpyDeviceToHost);

  checkCUDAErrorWithLine(
      "uniform grid unit test memcpy failed!");

  // Test that grid indices are sorted
  bool sortedPass = true;

  for (int i = 1; i < numObjects; i++) {
      if (hostGridIndices[i] < hostGridIndices[i - 1]) {
          sortedPass = false;
          break;
      }
  }

  // Test that each particle maps to the correct grid cell
  bool mappingPass = true;

  for (int i = 0; i < numObjects; i++) {
      int particleIndex = hostParticleIndices[i];

      glm::vec3 relative =
          hostSimulationPos[particleIndex] - gridMinimum;

      int x =
          (int)floorf(relative.x * gridInverseCellWidth);

      int y =
          (int)floorf(relative.y * gridInverseCellWidth);

      int z =
          (int)floorf(relative.z * gridInverseCellWidth);

      x = imax(0, imin(x, gridSideCount - 1));
      y = imax(0, imin(y, gridSideCount - 1));
      z = imax(0, imin(z, gridSideCount - 1));

      int expectedGridIndex =
          x
          + y * gridSideCount
          + z * gridSideCount * gridSideCount;

      if (hostGridIndices[i] != expectedGridIndex) {
          mappingPass = false;
          break;
      }
  }

  // Test cell start/end ranges
  bool rangePass = true;

  for (int cell = 0; cell < gridCellCount; cell++) {
      int start = hostCellStarts[cell];
      int end = hostCellEnds[cell];

      if (start == -1 || end == -1) {
          if (!(start == -1 && end == -1)) {
              rangePass = false;
              break;
          }

          continue;
      }

      if (start < 0 || end > numObjects || start >= end) {
          rangePass = false;
          break;
      }

      for (int i = start; i < end; i++) {
          if (hostGridIndices[i] != cell) {
              rangePass = false;
              break;
          }
      }

      if (!rangePass) {
          break;
      }
  }

  // Print results
  std::cout
      << "Sorted grid indices: "
      << (sortedPass ? "PASS" : "FAIL")
      << std::endl;

  std::cout
      << "Particle-to-cell mapping: "
      << (mappingPass ? "PASS" : "FAIL")
      << std::endl;

  std::cout
      << "Cell start/end ranges: "
      << (rangePass ? "PASS" : "FAIL")
      << std::endl;

  if (sortedPass && mappingPass && rangePass) {
      std::cout
          << "PASS: Part 2.1 uniform grid"
          << std::endl;
  }
  else {
      std::cout
          << "FAIL: Part 2.1 uniform grid"
          << std::endl;
  }

  // Compare naive and scattered-grid velocity results

  std::cout << std::endl;
  std::cout << "=== TEST: Naive vs Scattered Grid ===" << std::endl;

  glm::vec3* testNaiveVel = nullptr;
  glm::vec3* testScatteredVel = nullptr;

  cudaMalloc((void**)&testNaiveVel,
      numObjects * sizeof(glm::vec3));

  cudaMalloc((void**)&testScatteredVel,
      numObjects * sizeof(glm::vec3));

  checkCUDAErrorWithLine(
      "naive vs scattered cudaMalloc failed!");

  // Compute naive velocities
  kernUpdateVelocityBruteForce << <testParticleBlocks, blockSize >> > (
      numObjects,
      dev_pos,
      dev_vel1,
      testNaiveVel);

  // Compute scattered-grid velocities
  kernUpdateVelNeighborSearchScattered
      << <testParticleBlocks, blockSize >> > (
          numObjects,
          gridSideCount,
          gridMinimum,
          gridInverseCellWidth,
          gridCellWidth,
          dev_gridCellStartIndices,
          dev_gridCellEndIndices,
          dev_particleArrayIndices,
          dev_pos,
          dev_vel1,
          testScatteredVel);

  cudaDeviceSynchronize();

  checkCUDAErrorWithLine(
      "naive vs scattered kernels failed!");

  std::vector<glm::vec3> hostNaiveVel(numObjects);
  std::vector<glm::vec3> hostScatteredVel(numObjects);

  cudaMemcpy(
      hostNaiveVel.data(),
      testNaiveVel,
      numObjects * sizeof(glm::vec3),
      cudaMemcpyDeviceToHost);

  cudaMemcpy(
      hostScatteredVel.data(),
      testScatteredVel,
      numObjects * sizeof(glm::vec3),
      cudaMemcpyDeviceToHost);

  checkCUDAErrorWithLine(
      "naive vs scattered memcpy failed!");

  bool velocityMatchPass = true;
  float maxDifference = 0.0f;
  int worstParticle = -1;

  for (int i = 0; i < numObjects; i++) {
      float dx = fabs(
          hostNaiveVel[i].x - hostScatteredVel[i].x);

      float dy = fabs(
          hostNaiveVel[i].y - hostScatteredVel[i].y);

      float dz = fabs(
          hostNaiveVel[i].z - hostScatteredVel[i].z);

      float difference = std::max(dx, std::max(dy, dz));

      if (difference > maxDifference) {
          maxDifference = difference;
          worstParticle = i;
      }

      if (difference > 0.001f) {
          velocityMatchPass = false;
      }
  }

  std::cout
      << "Maximum velocity difference: "
      << maxDifference
      << std::endl;

  if (worstParticle >= 0) {
      std::cout
          << "Worst particle: "
          << worstParticle
          << std::endl;
  }

  if (velocityMatchPass) {
      std::cout
          << "PASS: scattered grid matches naive"
          << std::endl;
  }
  else {
      std::cout
          << "FAIL: scattered grid does not match naive"
          << std::endl;
  }

  cudaFree(testNaiveVel);
  cudaFree(testScatteredVel);

  checkCUDAErrorWithLine(
      "naive vs scattered cleanup failed!");

  // Compare naive and coherent-grid velocity results

  std::cout << std::endl;
  std::cout << "=== TEST: Naive vs Coherent Grid ===" << std::endl;

  glm::vec3* testNaiveCoherentVel = nullptr;
  glm::vec3* testCoherentVel = nullptr;

  cudaMalloc((void**)&testNaiveCoherentVel,
      numObjects * sizeof(glm::vec3));

  cudaMalloc((void**)&testCoherentVel,
      numObjects * sizeof(glm::vec3));

  checkCUDAErrorWithLine(
      "naive vs coherent cudaMalloc failed!");

  // Compute naive velocities in original particle order
  kernUpdateVelocityBruteForce << <testParticleBlocks, blockSize >> > (
      numObjects,
      dev_pos,
      dev_vel1,
      testNaiveCoherentVel);

  // Rebuild grid information for the current particle state
  kernComputeIndices << <testParticleBlocks, blockSize >> > (
      numObjects,
      gridSideCount,
      gridMinimum,
      gridInverseCellWidth,
      dev_pos,
      dev_particleArrayIndices,
      dev_particleGridIndices);

  thrust::sort_by_key(
      dev_thrust_particleGridIndices,
      dev_thrust_particleGridIndices + numObjects,
      dev_thrust_particleArrayIndices);

  kernResetIntBuffer << <testCellBlocks, blockSize >> > (
      gridCellCount,
      dev_gridCellStartIndices,
      -1);

  kernResetIntBuffer << <testCellBlocks, blockSize >> > (
      gridCellCount,
      dev_gridCellEndIndices,
      -1);

  kernIdentifyCellStartEnd << <testParticleBlocks, blockSize >> > (
      numObjects,
      dev_particleGridIndices,
      dev_gridCellStartIndices,
      dev_gridCellEndIndices);

  // Reorder positions and old velocities
  kernReshuffleCoherent << <testParticleBlocks, blockSize >> > (
      numObjects,
      dev_particleArrayIndices,
      dev_pos,
      dev_vel1,
      dev_pos_coherent,
      dev_vel_coherent);

  // Compute coherent velocities
  kernUpdateVelNeighborSearchCoherent
      << <testParticleBlocks, blockSize >> > (
          numObjects,
          gridSideCount,
          gridMinimum,
          gridInverseCellWidth,
          gridCellWidth,
          dev_gridCellStartIndices,
          dev_gridCellEndIndices,
          dev_pos_coherent,
          dev_vel_coherent,
          testCoherentVel);

  cudaDeviceSynchronize();

  checkCUDAErrorWithLine(
      "naive vs coherent kernels failed!");

  std::vector<glm::vec3> hostNaiveCoherentVel(numObjects);
  std::vector<glm::vec3> hostCoherentVel(numObjects);
  std::vector<int> hostCoherentParticleIndices(numObjects);

  cudaMemcpy(
      hostNaiveCoherentVel.data(),
      testNaiveCoherentVel,
      numObjects * sizeof(glm::vec3),
      cudaMemcpyDeviceToHost);

  cudaMemcpy(
      hostCoherentVel.data(),
      testCoherentVel,
      numObjects * sizeof(glm::vec3),
      cudaMemcpyDeviceToHost);

  cudaMemcpy(
      hostCoherentParticleIndices.data(),
      dev_particleArrayIndices,
      numObjects * sizeof(int),
      cudaMemcpyDeviceToHost);

  checkCUDAErrorWithLine(
      "naive vs coherent memcpy failed!");

  bool coherentMatchPass = true;
  float coherentMaxDifference = 0.0f;
  int coherentWorstParticle = -1;

  for (int sortedIndex = 0;
      sortedIndex < numObjects;
      sortedIndex++) {

      int originalIndex =
          hostCoherentParticleIndices[sortedIndex];

      float dx = fabs(
          hostNaiveCoherentVel[originalIndex].x
          - hostCoherentVel[sortedIndex].x);

      float dy = fabs(
          hostNaiveCoherentVel[originalIndex].y
          - hostCoherentVel[sortedIndex].y);

      float dz = fabs(
          hostNaiveCoherentVel[originalIndex].z
          - hostCoherentVel[sortedIndex].z);

      float difference =
          std::max(dx, std::max(dy, dz));

      if (difference > coherentMaxDifference) {
          coherentMaxDifference = difference;
          coherentWorstParticle = originalIndex;
      }

      if (difference > 0.001f) {
          coherentMatchPass = false;
      }
  }

  std::cout
      << "Maximum velocity difference: "
      << coherentMaxDifference
      << std::endl;

  if (coherentWorstParticle >= 0) {
      std::cout
          << "Worst particle: "
          << coherentWorstParticle
          << std::endl;
  }

  if (coherentMatchPass) {
      std::cout
          << "PASS: coherent grid matches naive"
          << std::endl;
  }
  else {
      std::cout
          << "FAIL: coherent grid does not match naive"
          << std::endl;
  }

  cudaFree(testNaiveCoherentVel);
  cudaFree(testCoherentVel);

  checkCUDAErrorWithLine(
      "naive vs coherent cleanup failed!");

  return;
}
