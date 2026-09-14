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

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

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

#define eps 1e-10f;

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
glm::vec3 *dev_pos1;
glm::vec3* dev_pos2;
glm::vec3 *dev_vel1;
glm::vec3 *dev_vel2;

// LOOK-2.1 - these are NOT allocated for you. You'll have to set up the thrust
// pointers on your own too.

// For efficient sorting and the uniform grid. These should always be parallel.
int *dev_particleArrayIndices; // What index in dev_pos1 and dev_velX represents this particle?
int *dev_particleGridIndices; // What grid cell is this particle in?
// needed for use with thrust
thrust::device_ptr<int> dev_thrust_particleArrayIndices;
thrust::device_ptr<int> dev_thrust_particleGridIndices;

int *dev_gridCellStartIndices; // What part of dev_particleArrayIndices belongs
int *dev_gridCellEndIndices;   // to this cell?

// TODO-2.3 - consider what additional buffers you might need to reshuffle
// the position and velocity data to be coherent within cells.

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
  cudaMalloc((void**)&dev_pos1, N * sizeof(glm::vec3));
  checkCUDAErrorWithLine("cudaMalloc dev_pos1 failed!");

  cudaMalloc((void**)&dev_pos2, N * sizeof(glm::vec3));
  checkCUDAErrorWithLine("cudaMalloc dev_pos1 failed!");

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
    dev_pos1, scene_scale);
  checkCUDAErrorWithLine("kernGenerateRandomPosArray failed!");

  // LOOK-2.1 computing grid params
  gridCellWidth = 2.0f * std::max(std::max(rule1Distance, rule2Distance), rule3Distance);
  int halfSideCount = (int)(scene_scale / gridCellWidth) + 1;
  gridSideCount = 2 * halfSideCount;

  gridCellCount = gridSideCount * gridSideCount * gridSideCount;
  gridInverseCellWidth = 1.0f / gridCellWidth;
  float halfGridWidth = gridCellWidth * halfSideCount;
  gridMinimum.x -= halfGridWidth;
  gridMinimum.y -= halfGridWidth;
  gridMinimum.z -= halfGridWidth;

  // TODO-2.1 TODO-2.3 - Allocate additional buffers here.
  // 
  // For efficient sorting and the uniform grid. These should always be parallel.
  // What index in dev_pos1 and dev_velX represents 
  cudaMalloc((void**)&dev_particleArrayIndices, N * sizeof(int));
  checkCUDAErrorWithLine("cudaMalloc dev_pos1 failed!"); 
  // What grid cell is this particle in?
  cudaMalloc((void**)&dev_particleGridIndices, N * sizeof(int));
  checkCUDAErrorWithLine("cudaMalloc dev_pos1 failed!");
  // thrust assignments
  dev_thrust_particleArrayIndices = thrust::device_ptr<int>(dev_particleArrayIndices);
  dev_thrust_particleGridIndices = thrust::device_ptr<int>(dev_particleGridIndices);
  //
  // What part of dev_particleArrayIndices belongs to this cell?
  cudaMalloc((void**)&dev_gridCellStartIndices, gridCellCount * sizeof(int));
  checkCUDAErrorWithLine("cudaMalloc dev_pos1 failed!");
  cudaMalloc((void**)&dev_gridCellEndIndices, gridCellCount * sizeof(int));
  checkCUDAErrorWithLine("cudaMalloc dev_pos1 failed!");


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

  kernCopyPositionsToVBO << <fullBlocksPerGrid, blockSize >> >(numObjects, dev_pos1, vbodptr_positions, scene_scale);
  kernCopyVelocitiesToVBO << <fullBlocksPerGrid, blockSize >> >(numObjects, dev_vel1, vbodptr_velocities, scene_scale);

  checkCUDAErrorWithLine("copyBoidsToVBO failed!");

  cudaDeviceSynchronize();
}


/******************
* stepSimulation *
******************/

// length helper
__device__ float safeLength(glm::vec3 s)
{
    float len2 = s.x * s.x + s.y * s.y + s.z * s.z;
    if (len2 > 1e-20f) {
        return std::sqrt(len2);
    }
    return 1e-10f;
}

// length check + clamp helper
__device__ glm::vec3 speedClamp(glm::vec3 s)
{
    float len2 = s.x * s.x + s.y * s.y + s.z * s.z;
    if (len2 > maxSpeed * maxSpeed) {
        return s / std::sqrt(len2);
    }
    return s;
}

// BRUTE FORCE RULES

__device__ glm::vec3 computeVelocityOffset_Rule1_BruteForce(int N, int iSelf, const glm::vec3* pos, const glm::vec3* vel)
{
    glm::vec3 perceived_center(0.f, 0.f, 0.f);
    glm::vec3 currentBoid = pos[iSelf];
    int numNeighbors = 0;

    for (int i = 0; i < N; i++)
    {
        if (i == iSelf) {
            continue;
        }
        glm::vec3 posTemp = pos[i];
        float dist = safeLength(posTemp - currentBoid);
        if (std::abs(dist) < rule1Distance)
        {
            perceived_center += posTemp;
            numNeighbors++;
        }
    }

    if (numNeighbors != 0)
    {
        perceived_center /= numNeighbors;
        return (perceived_center - currentBoid) * rule1Scale;
    }
    return glm::vec3(0.f, 0.f, 0.f);
}


__device__ glm::vec3 computeVelocityOffset_Rule2_BruteForce(int N, int iSelf, const glm::vec3* pos, const glm::vec3* vel)
{
    glm::vec3 backOff(0.f, 0.f, 0.f);
    glm::vec3 currentBoid = pos[iSelf];

    for (int i = 0; i < N; i++)
    {
        if (i == iSelf) {
            continue;
        }
        glm::vec3 posTemp = pos[i];
        float dist = safeLength(posTemp - currentBoid);
        if (std::abs(dist) < rule2Distance)
        {
            backOff -= (posTemp - currentBoid);
        }
    }

    return backOff * rule2Scale;
}

__device__ glm::vec3 computeVelocityOffset_Rule3_BruteForce(int N, int iSelf, const glm::vec3* pos, const glm::vec3* vel)
{
    glm::vec3 perceived_velocity(0.f, 0.f, 0.f);
    glm::vec3 currentBoidPos = pos[iSelf];
    int numNeighbors = 0;

    for (int i = 0; i < N; i++)
    {
        if (i == iSelf) {
            continue;
        }
        glm::vec3 otherBoidPos = pos[i];
        float dist = safeLength(otherBoidPos - currentBoidPos);
        if (std::abs(dist) < rule3Distance)
        {
            glm::vec3 otherBoidVel = vel[i];
            perceived_velocity += otherBoidVel;
            ++numNeighbors;
        }
    }

    if (numNeighbors != 0)
    {
        perceived_velocity /= numNeighbors;
        return perceived_velocity * rule3Scale;
    }
    return glm::vec3(0.f, 0.f, 0.f);
}

// NEIGHBOR SEARCH RULES HELPERS
__device__ void updateRule1_NeighborSearch(int dataIdx, glm::vec3 posVal, const glm::vec3* pos,
                                           glm::vec3& perceived_center, int& numNeighbors) {
    glm::vec3 posTemp = pos[dataIdx];
    float dist = safeLength(posTemp - posVal);
    if (std::abs(dist) < rule1Distance)
    {
        perceived_center += posTemp;
        numNeighbors++;
    }
}

__device__ void updateRule2_NeighborSearch(int dataIdx, glm::vec3 posVal,
                                           const glm::vec3* pos, glm::vec3& backOff) {
    glm::vec3 posTemp = pos[dataIdx];
    float dist = safeLength(posTemp - posVal);
    if (std::abs(dist) < rule2Distance)
    {
        backOff -= (posTemp - posVal);
    }
}

__device__ void updateRule3_NeighborSearch(int dataIdx, glm::vec3 posVal,
                                           const glm::vec3* pos, const glm::vec3* vel, 
                                           glm::vec3& perceived_velocity, int& numNeighbors) {
    glm::vec3 otherBoidPos = pos[dataIdx];
    float dist = safeLength(otherBoidPos - posVal);
    if (std::abs(dist) < rule3Distance)
    {
        glm::vec3 otherBoidVel = vel[dataIdx];
        perceived_velocity += otherBoidVel;
        ++numNeighbors;
    }
}
// forward declare
__device__ int gridIndex3Dto1D(int x, int y, int z, int gridResolution);

// Function for running neighborhood search and sending data to rules
__device__ glm::vec3 computeRulesNeighborSearchScattered(int iSelf, const glm::vec3* pos, const glm::vec3* vel,
    glm::ivec3 gridIdx, int3 searchDirection, int gridResolution,
    glm::vec3 gridMin, int* gridCellStartIndices, int* gridCellEndIndices,
    int* particleArrayIndices)
{
    // rule 1 ref vars
    glm::vec3 perceived_center(0.f, 0.f, 0.f);
    int numNeighborsRule1 = 0;
    // rule 2 ref vars
    glm::vec3 backOff(0.f, 0.f, 0.f);
    // rule 3 ref vars
    glm::vec3 perceived_velocity(0.f, 0.f, 0.f);
    int numNeighborsRule3 = 0;
    // shared/copied vars
    glm::vec3 posVal = pos[iSelf];

    int x0 = gridIdx.x;
    int x1 = x0 + searchDirection.x;
    int minX = imax(imin(x0, x1), 0);
    int maxX = imin(imax(x0, x1), gridResolution - 1);

    int y0 = gridIdx.y;
    int y1 = y0 + searchDirection.y;
    int minY = imax(imin(y0, y1), 0);
    int maxY = imin(imax(y0, y1), gridResolution - 1);

    int z0 = gridIdx.z;
    int z1 = z0 + searchDirection.z;
    int minZ = imax(imin(z0, z1), 0);
    int maxZ = imin(imax(z0, z1), gridResolution - 1);

    for (int z = minZ; z <= maxZ; z++) {
        for (int y = minY; y <= maxY; y++) {
            for (int x = minX; x <= maxX; x++) {
                int cell1D = gridIndex3Dto1D(x, y, z, gridResolution);
                int boidFirst = gridCellStartIndices[cell1D];
                int boidLast = gridCellEndIndices[cell1D];
                if (boidFirst == -1 || boidLast == -1) { continue; }
                int dataIdx;
                do
                {
                    // MAIN LOOP
                    dataIdx = particleArrayIndices[boidFirst];
                    if (dataIdx != iSelf) {
                        updateRule1_NeighborSearch(dataIdx, posVal, pos, perceived_center, numNeighborsRule1);
                        updateRule2_NeighborSearch(dataIdx, posVal, pos, backOff);
                        updateRule3_NeighborSearch(dataIdx, posVal, pos, vel, perceived_velocity, numNeighborsRule3);
                    }
                    boidFirst++;

                } while (boidFirst != (boidLast + 1));
            }
        }
    }
    // rule1
    glm::vec3 offsetRule1(0.f, 0.f, 0.f);
    if (numNeighborsRule1 != 0)
    {
        perceived_center /= numNeighborsRule1;
        offsetRule1 = (perceived_center - posVal) * rule1Scale;
    }
    // rule2
    glm::vec3 offsetRule2 = backOff * rule2Scale;
    // rule3
    glm::vec3 offsetRule3(0.f, 0.f, 0.f);
    if (numNeighborsRule3 != 0)
    {
        perceived_velocity /= numNeighborsRule3;
        offsetRule3 = perceived_velocity * rule3Scale;
    }

    return offsetRule1 + offsetRule2 + offsetRule3;
}

__device__ glm::vec3 computeRulesNeighborSearchCoherent(int iSelf, const glm::vec3* pos, const glm::vec3* vel,
    glm::ivec3 gridIdx, int3 searchDirection, int gridResolution,
    glm::vec3 gridMin, int* gridCellStartIndices, int* gridCellEndIndices)
{
    // rule 1 ref vars
    glm::vec3 perceived_center(0.f, 0.f, 0.f);
    int numNeighborsRule1 = 0;
    // rule 2 ref vars
    glm::vec3 backOff(0.f, 0.f, 0.f);
    // rule 3 ref vars
    glm::vec3 perceived_velocity(0.f, 0.f, 0.f);
    int numNeighborsRule3 = 0;
    // shared/copied vars
    glm::vec3 posVal = pos[iSelf];

    int x0 = gridIdx.x;
    int x1 = x0 + searchDirection.x;
    int minX = imax(imin(x0, x1), 0);
    int maxX = imin(imax(x0, x1), gridResolution - 1);

    int y0 = gridIdx.y;
    int y1 = y0 + searchDirection.y;
    int minY = imax(imin(y0, y1), 0);
    int maxY = imin(imax(y0, y1), gridResolution - 1);

    int z0 = gridIdx.z;
    int z1 = z0 + searchDirection.z;
    int minZ = imax(imin(z0, z1), 0);
    int maxZ = imin(imax(z0, z1), gridResolution - 1);

    for (int z = minZ; z <= maxZ; z++) {
        for (int y = minY; y <= maxY; y++) {
            for (int x = minX; x <= maxX; x++) {
                int cell1D = gridIndex3Dto1D(x, y, z, gridResolution);
                int boidFirst = gridCellStartIndices[cell1D];
                int boidLast = gridCellEndIndices[cell1D];
                if (boidFirst == -1 || boidLast == -1) { continue; }
                do
                {
                    // MAIN LOOP
                    if (boidFirst != iSelf) {
                        updateRule1_NeighborSearch(boidFirst, posVal, pos, perceived_center, numNeighborsRule1);
                        updateRule2_NeighborSearch(boidFirst, posVal, pos, backOff);
                        updateRule3_NeighborSearch(boidFirst, posVal, pos, vel, perceived_velocity, numNeighborsRule3);
                    }
                    boidFirst++;

                } while (boidFirst != (boidLast + 1));
            }
        }
    }
    // rule1
    glm::vec3 offsetRule1(0.f, 0.f, 0.f);
    if (numNeighborsRule1 != 0)
    {
        perceived_center /= numNeighborsRule1;
        offsetRule1 = (perceived_center - posVal) * rule1Scale;
    }
    // rule2
    glm::vec3 offsetRule2 = backOff * rule2Scale;
    // rule3
    glm::vec3 offsetRule3(0.f, 0.f, 0.f);
    if (numNeighborsRule3 != 0)
    {
        perceived_velocity /= numNeighborsRule3;
        offsetRule3 = perceived_velocity * rule3Scale;
    }

    return offsetRule1 + offsetRule2 + offsetRule3;
}

/**
* LOOK-1.2 You can use this as a helper for kernUpdateVelocityBruteForce.
* __device__ code can be called from a __global__ context
* Compute the new velocity on the body with index `iSelf` due to the `N` boids
* in the `pos` and `vel` arrays.
*/
__device__ glm::vec3 computeVelocityChange_BruteForce(int N, int iSelf, const glm::vec3 *pos, const glm::vec3 *vel) 
{

    glm::vec3 velocityOffset(0.f, 0.f, 0.f);
    // Rule 1: boids fly towards their local perceived center of mass, which excludes themselves
    velocityOffset += computeVelocityOffset_Rule1_BruteForce(N, iSelf, pos, vel);
    // Rule 2: boids try to stay a distance d away from each other
    velocityOffset += computeVelocityOffset_Rule2_BruteForce(N, iSelf, pos, vel);
    // Rule 3: boids try to match the speed of surrounding boids
    velocityOffset += computeVelocityOffset_Rule3_BruteForce(N, iSelf, pos, vel);

    return vel[iSelf] + velocityOffset;
}

// send data to new intermediary function - 'computeRulesNeighborSearch'
__device__ glm::vec3 computeVelocityChange_NeighborSearchScattered(int iSelf, const glm::vec3* pos, const glm::vec3* vel, 
                                                          glm::vec3 gridMin, float inverseCellWidth, int gridResolution, 
                                                          int* gridCellStartIndices, int* gridCellEndIndices, int* particleArrayIndices)
{
    // find grid half once so each rule doesn't have to
    glm::vec3 posVal = pos[iSelf];
    glm::vec3 realGridVal = (posVal - gridMin) * inverseCellWidth;
    glm::ivec3 flooredGridIdx = glm::floor(realGridVal);

    // std::roundf(realGridVal.x) - realGridVal.x will return:
    // positive if should go in + search direction
    // negative if should go in - search direction
    // 0 if should go in - search direction (unlikely)
    // (this strategy also avoids unnecesary branches in the loop)
    int3 searchDirectionPerAxis;
    float signX = std::roundf(realGridVal.x) - realGridVal.x;
    searchDirectionPerAxis.x = (signX <= 0) ? -1 : 1;
    float signY = std::roundf(realGridVal.y) - realGridVal.y;
    searchDirectionPerAxis.y = (signY <= 0) ? -1 : 1;
    float signZ = std::roundf(realGridVal.z) - realGridVal.z;
    searchDirectionPerAxis.z = (signZ <= 0) ? -1 : 1;

    glm::vec3 velocityOffset = computeRulesNeighborSearchScattered(
                                iSelf, pos, vel, flooredGridIdx, searchDirectionPerAxis,
                                gridResolution, gridMin, gridCellStartIndices,
                                gridCellEndIndices, particleArrayIndices
                                );
    return vel[iSelf] + velocityOffset;
}

__device__ glm::vec3 computeVelocityChange_NeighborSearchCoherent(int iSelf, const glm::vec3* pos, const glm::vec3* vel,
                                                                  glm::vec3 gridMin, float inverseCellWidth, int gridResolution,
                                                                  int* gridCellStartIndices, int* gridCellEndIndices)
{
    // find grid half once so each rule doesn't have to
    glm::vec3 posVal = pos[iSelf];
    glm::vec3 realGridVal = (posVal - gridMin) * inverseCellWidth;
    glm::ivec3 flooredGridIdx = glm::floor(realGridVal);

    // std::roundf(realGridVal.x) - realGridVal.x will return:
    // positive if should go in + search direction
    // negative if should go in - search direction
    // 0 if should go in - search direction (unlikely)
    // (this strategy also avoids unnecesary branches in the loop)
    int3 searchDirectionPerAxis;
    float signX = std::roundf(realGridVal.x) - realGridVal.x;
    searchDirectionPerAxis.x = (signX <= 0) ? -1 : 1;
    float signY = std::roundf(realGridVal.y) - realGridVal.y;
    searchDirectionPerAxis.y = (signY <= 0) ? -1 : 1;
    float signZ = std::roundf(realGridVal.z) - realGridVal.z;
    searchDirectionPerAxis.z = (signZ <= 0) ? -1 : 1;

    glm::vec3 velocityOffset = computeRulesNeighborSearchCoherent(
        iSelf, pos, vel, flooredGridIdx, searchDirectionPerAxis,
        gridResolution, gridMin, gridCellStartIndices,
        gridCellEndIndices
    );
    return vel[iSelf] + velocityOffset;
}

/**
* TODO-1.2 implement basic flocking
* For each of the `N` bodies, update its position based on its current velocity.
*/
__global__ void kernUpdateVelocityBruteForce(
    int N, glm::vec3 *pos,
    glm::vec3 *vel1, glm::vec3 *vel2) 
{
    // Compute a new velocity based on pos and vel1
    // Clamp the speed
    // Record the new velocity into vel2. Question: why NOT vel1?

    int index = threadIdx.x + (blockIdx.x * blockDim.x);
    if (index >= N) {
        return;
    }

    glm::vec3 s = computeVelocityChange_BruteForce(N, index, pos, vel1);
    vel2[index] = speedClamp(s);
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

__device__ bool indexIsValid(int N, int& index) {
    index = blockIdx.x * blockDim.x + threadIdx.x;
    return index < N;
}

__global__ void kernComputeIndices(int N, int gridResolution,
  glm::vec3 gridMin, float inverseCellWidth,
  glm::vec3 *pos, int *indices, int *gridIndices) {
    // TODO-2.1
    // - Label each boid with the index of its grid cell.
    // - Set up a parallel array of integer indices as pointers to the actual
    //   boid data in pos and vel1/vel2
    int index;
    if (!indexIsValid(N, index)) {
        return;
    }

    glm::ivec3 grid3DIdx = glm::floor((pos[index] - gridMin) * inverseCellWidth);
    int grid1DIdx = gridIndex3Dto1D(grid3DIdx.x, grid3DIdx.y, grid3DIdx.z, gridResolution);
    gridIndices[index] = grid1DIdx;

    indices[index] = index;
}

// LOOK-2.1 Consider how this could be useful for indicating that a cell
//          does not enclose any boids
__global__ void kernResetIntBuffer(int N, int *intBuffer, int value) {
  int index;
  if (indexIsValid(N, index)) {
    intBuffer[index] = value;
  }
}

__global__ void kernIdentifyCellStartEnd(int N, int *particleGridIndices,
  int *gridCellStartIndices, int *gridCellEndIndices) {
  // TODO-2.1
  // Identify the start point of each cell in the gridIndices array.
  // This is basically a parallel unrolling of a loop that goes
  // "this index doesn't match the one before it, must be a new cell!"
    int index;
    if (!indexIsValid(N, index)) { return; }

    int currGridCellIdx = particleGridIndices[index];

    // avoid out of bounds index
    if (index == 0) {
        gridCellStartIndices[currGridCellIdx] = 0;
        return;
    }

    int prevGridCellIdx = particleGridIndices[index - 1];
    if (index == N - 1) {
        if (currGridCellIdx != prevGridCellIdx) {
            gridCellStartIndices[currGridCellIdx] = index;
            gridCellEndIndices[prevGridCellIdx] = index - 1;
        }
        gridCellEndIndices[currGridCellIdx] = index;
        return;
    }

    if (particleGridIndices[index] != prevGridCellIdx) {
        gridCellStartIndices[currGridCellIdx] = index;
        gridCellEndIndices[prevGridCellIdx] = index - 1;
    }
}

__global__ void kernUpdateVelNeighborSearchScattered(
  int N, int gridResolution, glm::vec3 gridMin,
  float inverseCellWidth, float cellWidth,
  int *gridCellStartIndices, int *gridCellEndIndices,
  int *particleArrayIndices,
  glm::vec3 *pos, glm::vec3 *vel1, glm::vec3 *vel2) {
    // TODO-2.1 - Update a boid's velocity using the uniform grid to reduce
    // the number of boids that need to be checked.
    // - Identify the grid cell that this particle is in
    // - Identify which cells may contain neighbors. This isn't always 8.
    // - For each cell, read the start/end indices in the boid pointer array.
    // - Access each boid in the cell and compute velocity change from
    //   the boids rules, if this boid is within the neighborhood distance.
    // - Clamp the speed change before putting the new speed in vel2

    int index;
    if (!indexIsValid(N, index)) { return; }

    glm::vec3 s = computeVelocityChange_NeighborSearchScattered(index, pos, vel1, gridMin, inverseCellWidth, gridResolution,
                                                       gridCellStartIndices, gridCellEndIndices, particleArrayIndices);
    vel2[index] = speedClamp(s);
}

__global__ void kernUpdateVelNeighborSearchCoherent(
  int N, int gridResolution, glm::vec3 gridMin,
  float inverseCellWidth, float cellWidth,
  int *gridCellStartIndices, int *gridCellEndIndices,
  glm::vec3 *pos1, glm::vec3 *vel1, glm::vec3 *vel2) {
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

    int index;
    if (!indexIsValid(N, index)) { return; }

    glm::vec3 s = computeVelocityChange_NeighborSearchCoherent(index, pos1, vel1, gridMin, inverseCellWidth, gridResolution,
                                                       gridCellStartIndices, gridCellEndIndices);
    vel2[index] = speedClamp(s);
}

/**
* Step the entire N-body simulation by `dt` seconds.
*/

__host__ __device__ void swapBuffers(glm::vec3*& fbo1, glm::vec3*& fbo2)
{
    glm::vec3* temp = fbo1;
    fbo1 = fbo2;
    fbo2 = temp;
}

void Boids::stepSimulationNaive(float dt) {
  // TODO-1.2 - use the kernels you wrote to step the simulation forward in time.
  // TODO-1.2 ping-pong the velocity buffers
    dim3 fullBlocksPerGrid((numObjects + blockSize - 1) / blockSize);

    kernUpdateVelocityBruteForce<<<fullBlocksPerGrid, blockSize>>>(numObjects, dev_pos1, dev_vel1, dev_vel2);
    kernUpdatePos<<<fullBlocksPerGrid, blockSize>>>(numObjects, dt, dev_pos1, dev_vel2);
    swapBuffers(dev_vel1, dev_vel2);
}

void Boids::stepSimulationScatteredGrid(float dt) {
  // TODO-2.1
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
    dim3 cellBlocks((gridCellCount + blockSize - 1) / blockSize);
    dim3 particleBlocks((numObjects + blockSize - 1) / blockSize);

    kernResetIntBuffer<<<cellBlocks, blockSize>>>(
        gridCellCount, dev_gridCellStartIndices, -1);

    kernResetIntBuffer<<<cellBlocks, blockSize>>>(
        gridCellCount, dev_gridCellEndIndices, -1);

    kernComputeIndices<<<particleBlocks, blockSize>>>(
        numObjects, gridSideCount, gridMinimum,
        gridInverseCellWidth, dev_pos1,
        dev_particleArrayIndices, dev_particleGridIndices);
    thrust::sort_by_key(
        dev_thrust_particleGridIndices,
        dev_thrust_particleGridIndices + numObjects,
        dev_thrust_particleArrayIndices
    );
    kernIdentifyCellStartEnd<<<particleBlocks, blockSize>>>(
        numObjects, dev_particleGridIndices,
        dev_gridCellStartIndices, dev_gridCellEndIndices);

    kernUpdateVelNeighborSearchScattered<<<particleBlocks, blockSize>>>(
        numObjects, gridSideCount, gridMinimum,
        gridInverseCellWidth, gridCellWidth, dev_gridCellStartIndices,
        dev_gridCellEndIndices, dev_particleArrayIndices,
        dev_pos1, dev_vel1, dev_vel2
        );
    kernUpdatePos<<<particleBlocks, blockSize>>>(numObjects, dt, dev_pos1, dev_vel2);
    swapBuffers(dev_vel1, dev_vel2);
}

__global__ void sortPosVel(int N, int* particleArrayIndices,
                      glm::vec3* pos1, glm::vec3* pos2,
                      glm::vec3* vel1, glm::vec3* vel2) {
    int index;
    if (indexIsValid(N, index)) {
        int source = particleArrayIndices[index];
        pos2[index] = pos1[source];
        vel2[index] = vel1[source];
    }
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

    dim3 cellBlocks((gridCellCount + blockSize - 1) / blockSize);
    dim3 particleBlocks((numObjects + blockSize - 1) / blockSize);

    kernResetIntBuffer<<<cellBlocks, blockSize>>>(
        gridCellCount, dev_gridCellStartIndices, -1);

    kernResetIntBuffer<<<cellBlocks, blockSize>>>(
        gridCellCount, dev_gridCellEndIndices, -1);

    kernComputeIndices<<<particleBlocks, blockSize>>>(
        numObjects, gridSideCount, gridMinimum,
        gridInverseCellWidth, dev_pos1,
        dev_particleArrayIndices, dev_particleGridIndices);
    thrust::sort_by_key(
        dev_thrust_particleGridIndices,
        dev_thrust_particleGridIndices + numObjects,
        dev_thrust_particleArrayIndices
    );
    kernIdentifyCellStartEnd<<<particleBlocks, blockSize>>>(
        numObjects, dev_particleGridIndices,
        dev_gridCellStartIndices, dev_gridCellEndIndices);

    sortPosVel<<<particleBlocks, blockSize>>>(
        numObjects, dev_particleArrayIndices,
        dev_pos1, dev_pos2, dev_vel1, dev_vel2);

    swapBuffers(dev_pos1, dev_pos2);

    kernUpdateVelNeighborSearchCoherent<<<particleBlocks, blockSize>>>(
        numObjects, gridSideCount, gridMinimum,
        gridInverseCellWidth, gridCellWidth, dev_gridCellStartIndices,
        dev_gridCellEndIndices, dev_pos1, dev_vel2, dev_vel1
        );

    kernUpdatePos<<<particleBlocks, blockSize>>>(numObjects, dt, dev_pos1, dev_vel1);
}

void Boids::endSimulation() {
  // TODO-2.1 TODO-2.3 - Free any additional buffers here.
  cudaFree(dev_vel1);
  cudaFree(dev_vel2);
  cudaFree(dev_pos1);
  cudaFree(dev_pos2);
  cudaFree(dev_particleArrayIndices);
  cudaFree(dev_particleGridIndices);
  cudaFree(dev_gridCellStartIndices);
  cudaFree(dev_gridCellEndIndices);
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
  return;
}
