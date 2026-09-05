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

#include <cub/device/device_radix_sort.cuh>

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

/*! Widest rule radius: bounds the neighborhood a boid can be influenced by. */
#define maxRuleDistance imax(rule1Distance, imax(rule2Distance, rule3Distance))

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

// For efficient sorting and the uniform grid. These should always be parallel.
int *dev_particleArrayIndices; // What index in dev_pos and dev_velX represents this particle?
int *dev_particleGridIndices; // What grid cell is this particle in?

int *dev_gridCellStartIndices; // What part of dev_particleArrayIndices belongs
int *dev_gridCellEndIndices;   // to this cell?

// 2.3 - pos/vel reordered into sorted (cell-coherent) order
glm::vec3 *dev_pos_sorted;
glm::vec3 *dev_vel_sorted;

// CUB radix sort: separate outputs plus scratch, all preallocated
int *dev_particleGridIndicesAlt;
int *dev_particleArrayIndicesAlt;
void *dev_sortTemp;
size_t dev_sortTempBytes;
int gridIndexBits;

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
  gridCellWidth = 2.0f * std::max(std::max(rule1Distance, rule2Distance), rule3Distance);
  int halfSideCount = (int)(scene_scale / gridCellWidth) + 1;
  gridSideCount = 2 * halfSideCount;

  gridCellCount = gridSideCount * gridSideCount * gridSideCount;
  gridInverseCellWidth = 1.0f / gridCellWidth;
  // assigned, not decremented: re-initializing would shift the grid
  float halfGridWidth = gridCellWidth * halfSideCount;
  gridMinimum = glm::vec3(-halfGridWidth);

  cudaMalloc((void**)&dev_particleArrayIndices, N * sizeof(int));
  checkCUDAErrorWithLine("cudaMalloc dev_particleArrayIndices failed!");

  cudaMalloc((void**)&dev_particleGridIndices, N * sizeof(int));
  checkCUDAErrorWithLine("cudaMalloc dev_particleGridIndices failed!");

  cudaMalloc((void**)&dev_gridCellStartIndices, gridCellCount * sizeof(int));
  checkCUDAErrorWithLine("cudaMalloc dev_gridCellStartIndices failed!");

  cudaMalloc((void**)&dev_gridCellEndIndices, gridCellCount * sizeof(int));
  checkCUDAErrorWithLine("cudaMalloc dev_gridCellEndIndices failed!");

  cudaMalloc((void**)&dev_pos_sorted, N * sizeof(glm::vec3));
  checkCUDAErrorWithLine("cudaMalloc dev_pos_sorted failed!");

  cudaMalloc((void**)&dev_vel_sorted, N * sizeof(glm::vec3));
  checkCUDAErrorWithLine("cudaMalloc dev_vel_sorted failed!");

  cudaMalloc((void**)&dev_particleGridIndicesAlt, N * sizeof(int));
  checkCUDAErrorWithLine("cudaMalloc dev_particleGridIndicesAlt failed!");

  cudaMalloc((void**)&dev_particleArrayIndicesAlt, N * sizeof(int));
  checkCUDAErrorWithLine("cudaMalloc dev_particleArrayIndicesAlt failed!");

  // cell indices fit in far fewer than 32 bits; skipping the rest saves a pass
  gridIndexBits = 1;
  while ((1 << gridIndexBits) < gridCellCount)
  {
    gridIndexBits++;
  }

  dev_sortTemp = nullptr;
  dev_sortTempBytes = 0;
  cub::DeviceRadixSort::SortPairs(nullptr, dev_sortTempBytes,
    dev_particleGridIndices, dev_particleGridIndicesAlt,
    dev_particleArrayIndices, dev_particleArrayIndicesAlt,
    N, 0, gridIndexBits);
  cudaMalloc(&dev_sortTemp, dev_sortTempBytes);
  checkCUDAErrorWithLine("cudaMalloc dev_sortTemp failed!");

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
struct FlockAccum
{
    glm::vec3 center = glm::vec3(0.0f);
    glm::vec3 separate = glm::vec3(0.0f);
    glm::vec3 velocity = glm::vec3(0.0f);
    int centerCount = 0;
    int velocityCount = 0;
};

// one pass folds all three rules: each neighbor is fetched once
__device__ void accumulateNeighbor(glm::vec3 thisPos, glm::vec3 otherPos, glm::vec3 otherVel, FlockAccum &acc)
{
    float distance = glm::distance(otherPos, thisPos);

    if (distance < rule1Distance)
    {
        acc.center += otherPos;
        acc.centerCount++;
    }
    if (distance < rule2Distance)
    {
        acc.separate -= otherPos - thisPos;
    }
    if (distance < rule3Distance)
    {
        acc.velocity += otherVel;
        acc.velocityCount++;
    }
}

// count guards: dividing by zero neighbors yields NaN, which spreads
__device__ glm::vec3 resolveRules(glm::vec3 thisPos, const FlockAccum &acc)
{
    glm::vec3 change = acc.separate * rule2Scale;

    if (acc.centerCount > 0)
    {
        change += (acc.center / (float)acc.centerCount - thisPos) * rule1Scale;
    }
    if (acc.velocityCount > 0)
    {
        change += (acc.velocity / (float)acc.velocityCount) * rule3Scale;
    }
    return change;
}

// reuses the measured length; normalize() is NaN at zero
__device__ glm::vec3 clampSpeed(glm::vec3 v)
{
    float speed = glm::length(v);
    return speed > maxSpeed ? v * (maxSpeed / speed) : v;
}

__device__ glm::vec3 computeVelocityChange(int N, int iSelf, const glm::vec3 *pos, const glm::vec3 *vel)
{
    glm::vec3 thisPos = pos[iSelf];
    FlockAccum acc;

    for (int j = 0; j < N; j++)
    {
        if (j == iSelf)
        {
            continue;
        }
        accumulateNeighbor(thisPos, pos[j], vel[j], acc);
    }
    return resolveRules(thisPos, acc);
}

/**
* TODO-1.2 implement basic flocking
* For each of the `N` bodies, update its position based on its current velocity.
*/
__global__ void kernUpdateVelocityBruteForce(int N, glm::vec3 *pos,
  glm::vec3 *vel1, glm::vec3 *vel2)
{
    int index = threadIdx.x + (blockIdx.x * blockDim.x);
    if (index >= N)
    {
        return;
    }

    // writing to vel1 would race: other threads are still reading it
    vel2[index] = clampSpeed(vel1[index] + computeVelocityChange(N, index, pos, vel1));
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

__device__ glm::ivec3 gridCellOf(glm::vec3 p, glm::vec3 gridMin, float inverseCellWidth, int gridResolution)
{
    glm::ivec3 cell = glm::ivec3(glm::floor((p - gridMin) * inverseCellWidth));
    return glm::clamp(cell, glm::ivec3(0), glm::ivec3(gridResolution - 1));
}

__global__ void kernComputeIndices(int N, int gridResolution,
  glm::vec3 gridMin, float inverseCellWidth,
  glm::vec3 *pos, int *indices, int *gridIndices)
{
    int index = threadIdx.x + (blockIdx.x * blockDim.x);
    if (index >= N)
    {
        return;
    }

    glm::ivec3 cell = gridCellOf(pos[index], gridMin, inverseCellWidth, gridResolution);
    indices[index] = index;
    gridIndices[index] = gridIndex3Dto1D(cell.x, cell.y, cell.z, gridResolution);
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
  int *gridCellStartIndices, int *gridCellEndIndices)
{
    int index = threadIdx.x + (blockIdx.x * blockDim.x);
    if (index >= N)
    {
        return;
    }

    // end is inclusive
    int cell = particleGridIndices[index];

    if (index == 0 || particleGridIndices[index - 1] != cell)
    {
        gridCellStartIndices[cell] = index;
    }
    if (index == N - 1 || particleGridIndices[index + 1] != cell)
    {
        gridCellEndIndices[cell] = index;
    }
}

__global__ void kernUpdateVelNeighborSearchScattered(
  int N, int gridResolution, glm::vec3 gridMin,
  float inverseCellWidth, float cellWidth,
  int *gridCellStartIndices, int *gridCellEndIndices,
  int *particleArrayIndices,
  glm::vec3 *pos, glm::vec3 *vel1, glm::vec3 *vel2)
{
    int index = threadIdx.x + (blockIdx.x * blockDim.x);
    if (index >= N)
    {
        return;
    }

    glm::vec3 thisPos = pos[index];

    // cells overlapped by the influence sphere; 8 when cellWidth == 2 * maxRuleDistance
    glm::ivec3 lo = gridCellOf(thisPos - glm::vec3(maxRuleDistance), gridMin, inverseCellWidth, gridResolution);
    glm::ivec3 hi = gridCellOf(thisPos + glm::vec3(maxRuleDistance), gridMin, inverseCellWidth, gridResolution);

    FlockAccum acc;

    // x innermost: consecutive x are adjacent in gridIndex3Dto1D
    for (int z = lo.z; z <= hi.z; z++)
    {
        for (int y = lo.y; y <= hi.y; y++)
        {
            for (int x = lo.x; x <= hi.x; x++)
            {
                int cell = gridIndex3Dto1D(x, y, z, gridResolution);
                int start = gridCellStartIndices[cell];
                if (start < 0)
                {
                    continue;
                }

                int end = gridCellEndIndices[cell];
                for (int i = start; i <= end; i++)
                {
                    int b = particleArrayIndices[i];
                    if (b == index)
                    {
                        continue;
                    }
                    accumulateNeighbor(thisPos, pos[b], vel1[b], acc);
                }
            }
        }
    }

    vel2[index] = clampSpeed(vel1[index] + resolveRules(thisPos, acc));
}

__global__ void kernUpdateVelNeighborSearchCoherent(
  int N, int gridResolution, glm::vec3 gridMin,
  float inverseCellWidth, float cellWidth,
  int *gridCellStartIndices, int *gridCellEndIndices,
  glm::vec3 *pos, glm::vec3 *vel1, glm::vec3 *vel2)
{
    int index = threadIdx.x + (blockIdx.x * blockDim.x);
    if (index >= N)
    {
        return;
    }

    glm::vec3 thisPos = pos[index];

    glm::ivec3 lo = gridCellOf(thisPos - glm::vec3(maxRuleDistance), gridMin, inverseCellWidth, gridResolution);
    glm::ivec3 hi = gridCellOf(thisPos + glm::vec3(maxRuleDistance), gridMin, inverseCellWidth, gridResolution);

    FlockAccum acc;

    for (int z = lo.z; z <= hi.z; z++)
    {
        for (int y = lo.y; y <= hi.y; y++)
        {
            for (int x = lo.x; x <= hi.x; x++)
            {
                int cell = gridIndex3Dto1D(x, y, z, gridResolution);
                int start = gridCellStartIndices[cell];
                if (start < 0)
                {
                    continue;
                }

                // pos/vel are pre-sorted, so this range is contiguous
                int end = gridCellEndIndices[cell];
                for (int i = start; i <= end; i++)
                {
                    if (i == index)
                    {
                        continue;
                    }
                    accumulateNeighbor(thisPos, pos[i], vel1[i], acc);
                }
            }
        }
    }

    vel2[index] = clampSpeed(vel1[index] + resolveRules(thisPos, acc));
}

__global__ void kernReshuffleParticleData(int N, int *particleArrayIndices,
  glm::vec3 *pos, glm::vec3 *vel, glm::vec3 *posSorted, glm::vec3 *velSorted)
{
    int index = threadIdx.x + (blockIdx.x * blockDim.x);
    if (index >= N)
    {
        return;
    }

    int b = particleArrayIndices[index];
    posSorted[index] = pos[b];
    velSorted[index] = vel[b];
}

/**
* Step the entire N-body simulation by `dt` seconds.
*/
void Boids::stepSimulationNaive(float dt)
{
    dim3 fullBlocksPerGrid((numObjects + blockSize - 1) / blockSize);

    kernUpdateVelocityBruteForce<<<fullBlocksPerGrid, blockSize>>>(numObjects, dev_pos, dev_vel1, dev_vel2);
    checkCUDAErrorWithLine("kernUpdateVelocityBruteForce failed!");

    // same stream, so velocities are complete before anything moves
    kernUpdatePos<<<fullBlocksPerGrid, blockSize>>>(numObjects, dt, dev_pos, dev_vel2);
    checkCUDAErrorWithLine("kernUpdatePos failed!");

    std::swap(dev_vel1, dev_vel2);
}

// bucket every boid into a cell, then find each cell's range
static void buildUniformGrid(const dim3 &blocksPerBoid, const dim3 &blocksPerCell)
{
    kernComputeIndices<<<blocksPerBoid, blockSize>>>(numObjects, gridSideCount,
        gridMinimum, gridInverseCellWidth, dev_pos,
        dev_particleArrayIndices, dev_particleGridIndices);
    checkCUDAErrorWithLine("kernComputeIndices failed!");

    cub::DeviceRadixSort::SortPairs(dev_sortTemp, dev_sortTempBytes,
        dev_particleGridIndices, dev_particleGridIndicesAlt,
        dev_particleArrayIndices, dev_particleArrayIndicesAlt,
        numObjects, 0, gridIndexBits);
    std::swap(dev_particleGridIndices, dev_particleGridIndicesAlt);
    std::swap(dev_particleArrayIndices, dev_particleArrayIndicesAlt);
    checkCUDAErrorWithLine("sort failed!");

    // -1 marks an empty cell; end is only read when start is valid
    kernResetIntBuffer<<<blocksPerCell, blockSize>>>(gridCellCount, dev_gridCellStartIndices, -1);
    checkCUDAErrorWithLine("kernResetIntBuffer failed!");

    kernIdentifyCellStartEnd<<<blocksPerBoid, blockSize>>>(numObjects,
        dev_particleGridIndices, dev_gridCellStartIndices, dev_gridCellEndIndices);
    checkCUDAErrorWithLine("kernIdentifyCellStartEnd failed!");
}

void Boids::stepSimulationScatteredGrid(float dt)
{
    dim3 blocksPerBoid((numObjects + blockSize - 1) / blockSize);
    dim3 blocksPerCell((gridCellCount + blockSize - 1) / blockSize);

    buildUniformGrid(blocksPerBoid, blocksPerCell);

    kernUpdateVelNeighborSearchScattered<<<blocksPerBoid, blockSize>>>(numObjects,
        gridSideCount, gridMinimum, gridInverseCellWidth, gridCellWidth,
        dev_gridCellStartIndices, dev_gridCellEndIndices, dev_particleArrayIndices,
        dev_pos, dev_vel1, dev_vel2);
    checkCUDAErrorWithLine("kernUpdateVelNeighborSearchScattered failed!");

    kernUpdatePos<<<blocksPerBoid, blockSize>>>(numObjects, dt, dev_pos, dev_vel2);
    checkCUDAErrorWithLine("kernUpdatePos failed!");

    std::swap(dev_vel1, dev_vel2);
}

void Boids::stepSimulationCoherentGrid(float dt)
{
    dim3 blocksPerBoid((numObjects + blockSize - 1) / blockSize);
    dim3 blocksPerCell((gridCellCount + blockSize - 1) / blockSize);

    buildUniformGrid(blocksPerBoid, blocksPerCell);

    kernReshuffleParticleData<<<blocksPerBoid, blockSize>>>(numObjects,
        dev_particleArrayIndices, dev_pos, dev_vel1, dev_pos_sorted, dev_vel_sorted);
    checkCUDAErrorWithLine("kernReshuffleParticleData failed!");

    kernUpdateVelNeighborSearchCoherent<<<blocksPerBoid, blockSize>>>(numObjects,
        gridSideCount, gridMinimum, gridInverseCellWidth, gridCellWidth,
        dev_gridCellStartIndices, dev_gridCellEndIndices,
        dev_pos_sorted, dev_vel_sorted, dev_vel2);
    checkCUDAErrorWithLine("kernUpdateVelNeighborSearchCoherent failed!");

    kernUpdatePos<<<blocksPerBoid, blockSize>>>(numObjects, dt, dev_pos_sorted, dev_vel2);
    checkCUDAErrorWithLine("kernUpdatePos failed!");

    // sorted order becomes the new canonical order; boid identity is irrelevant
    std::swap(dev_pos, dev_pos_sorted);
    std::swap(dev_vel1, dev_vel2);
}

void Boids::endSimulation()
{
    cudaFree(dev_vel1);
    cudaFree(dev_vel2);
    cudaFree(dev_pos);

    cudaFree(dev_particleArrayIndices);
    cudaFree(dev_particleGridIndices);
    cudaFree(dev_gridCellStartIndices);
    cudaFree(dev_gridCellEndIndices);
    cudaFree(dev_pos_sorted);
    cudaFree(dev_vel_sorted);
    cudaFree(dev_particleGridIndicesAlt);
    cudaFree(dev_particleArrayIndicesAlt);
    cudaFree(dev_sortTemp);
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