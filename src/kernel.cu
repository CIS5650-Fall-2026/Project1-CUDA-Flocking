#define GLM_FORCE_CUDA

#include <cuda.h>
#include "kernel.h"
#include "utilityCore.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <cstdio>
#include <iostream>
#include <vector>

#include <thrust/sort.h>
#include <thrust/execution_policy.h>
#include <thrust/random.h>
#include <thrust/device_vector.h>
#include <thrust/device_ptr.h>

#include <glm/glm.hpp>

// Integer bounds used by grid indexing and neighbor traversal.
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
#ifndef BOIDS_BLOCK_SIZE
#define BOIDS_BLOCK_SIZE 128
#endif

#if BOIDS_BLOCK_SIZE < 1 || BOIDS_BLOCK_SIZE > 1024
#error "BOIDS_BLOCK_SIZE must be between 1 and 1024"
#endif

#define blockSize BOIDS_BLOCK_SIZE

#ifndef BOIDS_GRID_NEIGHBOR_COUNT
#define BOIDS_GRID_NEIGHBOR_COUNT 8
#endif

#if BOIDS_GRID_NEIGHBOR_COUNT != 8 && BOIDS_GRID_NEIGHBOR_COUNT != 27
#error "BOIDS_GRID_NEIGHBOR_COUNT must be 8 or 27"
#endif

#ifndef BOIDS_GRID_LOOPING
#define BOIDS_GRID_LOOPING 0
#endif

#if BOIDS_GRID_LOOPING != 0 && BOIDS_GRID_LOOPING != 1
#error "BOIDS_GRID_LOOPING must be 0 or 1"
#endif
#if defined(BOIDS_GRID_CELL_WIDTH) && !BOIDS_GRID_LOOPING
#error "BOIDS_GRID_CELL_WIDTH requires BOIDS_GRID_LOOPING=1"
#endif

// 0: original particle mapping, 1: grouped global control, 2: grouped shared.
#ifndef BOIDS_COHERENT_KERNEL
#define BOIDS_COHERENT_KERNEL 0
#endif
#ifndef BOIDS_SHARED_TILE_SIZE
#define BOIDS_SHARED_TILE_SIZE 32
#endif
#if BOIDS_COHERENT_KERNEL < 0 || BOIDS_COHERENT_KERNEL > 2
#error "BOIDS_COHERENT_KERNEL must be 0, 1, or 2"
#endif
#if BOIDS_SHARED_TILE_SIZE != 32 && BOIDS_SHARED_TILE_SIZE != 64 && BOIDS_SHARED_TILE_SIZE != 128
#error "BOIDS_SHARED_TILE_SIZE must be 32, 64, or 128"
#endif
#if BOIDS_COHERENT_KERNEL == 2 && (BOIDS_BLOCK_SIZE / 32) * 6 * BOIDS_SHARED_TILE_SIZE * 4 > 49152
#error "Shared Coherent kernel exceeds the 48 KiB static shared-memory limit"
#endif
#if BOIDS_COHERENT_KERNEL > 0 && (BOIDS_GRID_LOOPING || BOIDS_GRID_NEIGHBOR_COUNT != 27 || BOIDS_BLOCK_SIZE % 32 != 0)
#error "Grouped Coherent kernels require fixed 27-cell search and a block size divisible by 32"
#endif

// Flocking parameters from the course reference implementation.
#define rule1Distance 5.0f
#define rule2Distance 3.0f
#define rule3Distance 5.0f

constexpr float maxRuleDistance =
    rule1Distance > rule2Distance
        ? (rule1Distance > rule3Distance ? rule1Distance : rule3Distance)
        : (rule2Distance > rule3Distance ? rule2Distance : rule3Distance);

#define rule1Scale 0.01f
#define rule2Scale 0.1f
#define rule3Scale 0.1f

#define maxSpeed 1.0f

/*! Half-extent of the initial cube and the position-wrapping domain. */
#define scene_scale 100.0f

constexpr int initializationSeed = 1;

/***********************************************
* Kernel state (pointers are device pointers) *
***********************************************/

int numObjects;
dim3 threadsPerBlock(blockSize);

// Current positions and ping-pong velocity buffers, allocated in initSimulation.
// Each step reads old velocities from dev_vel1 and writes new ones to dev_vel2.
glm::vec3 *dev_pos;
glm::vec3 *dev_vel1;
glm::vec3 *dev_vel2;

// Parallel arrays sorted together by cell key. The carried indices refer to
// particles in the current position and velocity arrays before reordering.
int *dev_particleArrayIndices; // Particle indices carried by the sort.
int *dev_particleGridIndices; // Cell keys used for sorting.
// Thrust views of the same device allocations.
thrust::device_ptr<int> dev_thrust_particleArrayIndices;
thrust::device_ptr<int> dev_thrust_particleGridIndices;

// Occupied cells use half-open sorted ranges [start, end); empty cells use -1.
int *dev_gridCellStartIndices;
int *dev_gridCellEndIndices;

// Grid geometry computed from the configured cell width in initSimulation.
int gridCellCount;
int gridSideCount;
float gridCellWidth;
float gridInverseCellWidth;
glm::vec3 gridMinimum;
// Scratch buffers for gathering positions and old velocities in cell order.
glm::vec3 *dev_posCoherent = nullptr;
glm::vec3 *dev_velCoherent = nullptr;
// Each task stores (cell key, first sorted query); at most one task per boid.
glm::ivec2 *dev_coherentTasks = nullptr;
int *dev_coherentTaskCount = nullptr;
int coherentWorkerBlockCount = 0;

Boids::BenchmarkConfig Boids::getBenchmarkConfig() {
  return {
      blockSize,
      BOIDS_GRID_LOOPING ? 0 : BOIDS_GRID_NEIGHBOR_COUNT,
      BOIDS_GRID_LOOPING != 0,
      initializationSeed,
      gridCellWidth,
      gridSideCount,
      gridCellCount,
      BOIDS_COHERENT_KERNEL,
      BOIDS_SHARED_TILE_SIZE};
}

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
* Generate a reproducible random vector from the seed and particle index.
*/
__host__ __device__ glm::vec3 generateRandomVec3(float time, int index) {
  thrust::default_random_engine rng(hash((int)(index * time)));
  thrust::uniform_real_distribution<float> unitDistrib(-1, 1);

  return glm::vec3((float)unitDistrib(rng), (float)unitDistrib(rng), (float)unitDistrib(rng));
}

/**
* Initialize boid positions inside the cube bounded by -scale and +scale.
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
* Validate grid geometry, allocate device buffers, and initialize the state.
*/
void Boids::initSimulation(int N) {
  // Validate configurable geometry before allocating any device buffers.
#if BOIDS_GRID_LOOPING && defined(BOIDS_GRID_CELL_WIDTH)
  gridCellWidth = static_cast<float>(BOIDS_GRID_CELL_WIDTH);
#elif BOIDS_GRID_LOOPING || BOIDS_GRID_NEIGHBOR_COUNT == 8
  gridCellWidth = 2.0f * maxRuleDistance;
#else
  gridCellWidth = maxRuleDistance;
#endif
  if (!std::isfinite(gridCellWidth) || gridCellWidth <= 0.0f) {
    throw std::invalid_argument("Grid cell width must be finite and positive");
  }
  const double halfSide = std::floor(
      static_cast<double>(scene_scale) / static_cast<double>(gridCellWidth)) + 1.0;
  // Bound before converting or cubing, so even tiny widths cannot overflow.
  const int maxIndex = std::numeric_limits<int>::max();
  if (!std::isfinite(halfSide) || halfSide > maxIndex / 2) {
    throw std::invalid_argument("Grid resolution exceeds the integer indexing range");
  }
  const int64_t side = 2 * static_cast<int64_t>(halfSide);
  if (side > maxIndex / side / side) {
    throw std::invalid_argument("Grid cell count exceeds the integer indexing range");
  }
  const int64_t count = side * side * side;
  if (static_cast<uint64_t>(count) > std::numeric_limits<size_t>::max() / sizeof(int)) {
    throw std::invalid_argument("Grid buffer size exceeds the allocation size range");
  }
  const double halfWidth = static_cast<double>(gridCellWidth) * (side / 2);
  if (halfWidth > std::numeric_limits<float>::max()) {
    throw std::invalid_argument("Grid extent exceeds the finite coordinate range");
  }
  gridSideCount = static_cast<int>(side);
  gridCellCount = static_cast<int>(count);
  gridInverseCellWidth = 1.0f / gridCellWidth;
  gridMinimum = glm::vec3(-static_cast<float>(halfWidth));

  numObjects = N;
  dim3 fullBlocksPerGrid((N + blockSize - 1) / blockSize);

  // Allocate simulation state; endSimulation releases these buffers.
  cudaMalloc((void**)&dev_pos, N * sizeof(glm::vec3));
  checkCUDAErrorWithLine("cudaMalloc dev_pos failed!");

  cudaMalloc((void**)&dev_vel1, N * sizeof(glm::vec3));
  checkCUDAErrorWithLine("cudaMalloc dev_vel1 failed!");

  cudaMalloc((void**)&dev_vel2, N * sizeof(glm::vec3));
  checkCUDAErrorWithLine("cudaMalloc dev_vel2 failed!");

  // Start both velocity buffers at zero.
  cudaMemset(dev_vel1, 0, N * sizeof(glm::vec3));
  checkCUDAErrorWithLine("cudaMemset dev_vel1 failed!");

  cudaMemset(dev_vel2, 0, N * sizeof(glm::vec3));
  checkCUDAErrorWithLine("cudaMemset dev_vel2 failed!");

  // Initialize positions using the fixed simulation seed.
  kernGenerateRandomPosArray<<<fullBlocksPerGrid, blockSize>>>(initializationSeed, numObjects,
    dev_pos, scene_scale);
  checkCUDAErrorWithLine("kernGenerateRandomPosArray failed!");

  // Allocate cell keys, particle indices, cell ranges, and Coherent scratch buffers.
  cudaMalloc(
      (void**)&dev_particleArrayIndices,
      N * sizeof(int));
  checkCUDAErrorWithLine("cudaMalloc particleArrayIndices failed!");

  cudaMalloc(
      (void**)&dev_particleGridIndices,
      N * sizeof(int));
  checkCUDAErrorWithLine("cudaMalloc particleGridIndices failed!");

  cudaMalloc(
      (void**)&dev_gridCellStartIndices,
      gridCellCount * sizeof(int));
  checkCUDAErrorWithLine("cudaMalloc gridCellStartIndices failed!");

  cudaMalloc(
      (void**)&dev_gridCellEndIndices,
      gridCellCount * sizeof(int));
  checkCUDAErrorWithLine("cudaMalloc gridCellEndIndices failed!");

  dev_thrust_particleArrayIndices =
      thrust::device_ptr<int>(dev_particleArrayIndices);

  dev_thrust_particleGridIndices =
      thrust::device_ptr<int>(dev_particleGridIndices);
  cudaMalloc(
      (void**)&dev_posCoherent,
      N * sizeof(glm::vec3));
  checkCUDAErrorWithLine("cudaMalloc dev_posCoherent failed!");

  cudaMalloc(
      (void**)&dev_velCoherent,
      N * sizeof(glm::vec3));
  checkCUDAErrorWithLine("cudaMalloc dev_velCoherent failed!");
#if BOIDS_COHERENT_KERNEL > 0
  int activeDevice = 0;
  cudaDeviceProp deviceProperties{};
  const cudaError_t deviceStatus = cudaGetDevice(&activeDevice);
  if (deviceStatus != cudaSuccess) throw std::runtime_error(cudaGetErrorString(deviceStatus));
  const cudaError_t propertiesStatus = cudaGetDeviceProperties(&deviceProperties, activeDevice);
  if (propertiesStatus != cudaSuccess) throw std::runtime_error(cudaGetErrorString(propertiesStatus));
  // Sparse scenes can have almost N tasks. Use that upper bound, with a bounded
  // pool of worker warps; each warp continues through the GPU task list.
  coherentWorkerBlockCount = imin((N - 1) / (blockSize / 32) + 1,
                                  deviceProperties.multiProcessorCount * 4);
  cudaMalloc((void**)&dev_coherentTasks, static_cast<size_t>(N) * sizeof(glm::ivec2));
  checkCUDAErrorWithLine("cudaMalloc coherent tasks failed!");
  cudaMalloc((void**)&dev_coherentTaskCount, sizeof(int));
  checkCUDAErrorWithLine("cudaMalloc coherent task count failed!");
#endif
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
* Copy current positions and velocities to the mapped OpenGL VBOs.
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
* Sum the cohesion, separation, and alignment velocity changes for iSelf
* by scanning all other boids in the current position and velocity arrays.
*/
__device__ glm::vec3 computeVelocityChange(
    int N,
    int iSelf,
    const glm::vec3 *pos,
    const glm::vec3 *vel) {
  const glm::vec3 selfPos = pos[iSelf];

  glm::vec3 positionSum(0.0f);
  glm::vec3 separationSum(0.0f);
  glm::vec3 velocitySum(0.0f);

  int cohesionCount = 0;
  int alignmentCount = 0;

  const float rule1DistanceSquared = rule1Distance * rule1Distance;
  const float rule2DistanceSquared = rule2Distance * rule2Distance;
  const float rule3DistanceSquared = rule3Distance * rule3Distance;

  for (int j = 0; j < N; ++j) {
    if (j == iSelf) {
      continue;
    }

    const glm::vec3 neighborPos = pos[j];
    const glm::vec3 offset = neighborPos - selfPos;
    const float distanceSquared = glm::dot(offset, offset);

    // Rule 1: cohesion.
    if (distanceSquared < rule1DistanceSquared) {
      positionSum += neighborPos;
      ++cohesionCount;
    }

    // Rule 2: separation.
    if (distanceSquared < rule2DistanceSquared) {
      separationSum -= offset;
    }

    // Rule 3: alignment.
    if (distanceSquared < rule3DistanceSquared) {
      velocitySum += vel[j];
      ++alignmentCount;
    }
  }

  glm::vec3 velocityChange(0.0f);

  if (cohesionCount > 0) {
    const glm::vec3 averagePosition =
        positionSum / static_cast<float>(cohesionCount);
    velocityChange += (averagePosition - selfPos) * rule1Scale;
  }

  velocityChange += separationSum * rule2Scale;

  if (alignmentCount > 0) {
    const glm::vec3 averageVelocity =
        velocitySum / static_cast<float>(alignmentCount);
    velocityChange += averageVelocity * rule3Scale;
  }

  return velocityChange;
}

/**
* Compute and clamp each boid's new velocity using all-pairs neighbor search.
*/
__global__ void kernUpdateVelocityBruteForce(
    int N,
    glm::vec3 *pos,
    glm::vec3 *vel1,
    glm::vec3 *vel2) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;

  if (index >= N) {
    return;
  }

  glm::vec3 newVelocity =
      vel1[index] + computeVelocityChange(N, index, pos, vel1);

  // Clamp the magnitude while preserving the direction.
  const float speedSquared = glm::dot(newVelocity, newVelocity);
  const float maxSpeedSquared = maxSpeed * maxSpeed;

  if (speedSquared > maxSpeedSquared) {
    newVelocity *= maxSpeed / sqrtf(speedSquared);
  }

  // Read old velocities from vel1; write new velocities to vel2.
  vel2[index] = newVelocity;
}

/**
* Advance positions by dt using the supplied velocities, then wrap scene edges.
*/
__global__ void kernUpdatePos(int N, float dt, glm::vec3 *pos, glm::vec3 *vel) {
  // One thread advances one boid.
  int index = threadIdx.x + (blockIdx.x * blockDim.x);
  if (index >= N) {
    return;
  }
  glm::vec3 thisPos = pos[index];
  thisPos += vel[index] * dt;

  // Move an out-of-bounds coordinate to the opposite scene face.
  thisPos.x = thisPos.x < -scene_scale ? scene_scale : thisPos.x;
  thisPos.y = thisPos.y < -scene_scale ? scene_scale : thisPos.y;
  thisPos.z = thisPos.z < -scene_scale ? scene_scale : thisPos.z;

  thisPos.x = thisPos.x > scene_scale ? -scene_scale : thisPos.x;
  thisPos.y = thisPos.y > scene_scale ? -scene_scale : thisPos.y;
  thisPos.z = thisPos.z > scene_scale ? -scene_scale : thisPos.z;

  pos[index] = thisPos;
}

// Linearize grid coordinates with x varying fastest. Neighbor loops therefore
// traverse x inside y and z when visiting cells in increasing coordinate order.
__device__ int gridIndex3Dto1D(int x, int y, int z, int gridResolution) {
  return x + y * gridResolution + z * gridResolution * gridResolution;
}

__device__ glm::ivec3 positionToGridCell(
    const glm::vec3 &position,
    const glm::vec3 &gridMin,
    float cellWidth,
    int gridResolution) {
  // Promote before subtracting so float rounding does not move a boid
  // across a cell boundary. Divide by the width, not a rounded float inverse.
  glm::ivec3 cell(
      static_cast<int>(floor(
          (static_cast<double>(position.x) - static_cast<double>(gridMin.x))
          / static_cast<double>(cellWidth))),
      static_cast<int>(floor(
          (static_cast<double>(position.y) - static_cast<double>(gridMin.y))
          / static_cast<double>(cellWidth))),
      static_cast<int>(floor(
          (static_cast<double>(position.z) - static_cast<double>(gridMin.z))
          / static_cast<double>(cellWidth))));

  cell.x = imax(0, imin(cell.x, gridResolution - 1));
  cell.y = imax(0, imin(cell.y, gridResolution - 1));
  cell.z = imax(0, imin(cell.z, gridResolution - 1));

  return cell;
}

struct GridSearchRange {
  glm::ivec3 first;
  glm::ivec3 step;
  int countX;
  int countY;
  int countZ;
};

__device__ __forceinline__ GridSearchRange computeGridSearchRange(
    const glm::vec3 &position, const glm::vec3 &gridMin,
    float cellWidth, int gridResolution) {
#if BOIDS_GRID_LOOPING
  glm::ivec3 first, last;
  for (int axis = 0; axis < 3; ++axis) {
    // Promote before arithmetic, consistently with positionToGridCell.
    const double p = static_cast<double>(position[axis]);
    const double origin = static_cast<double>(gridMin[axis]);
    const double width = static_cast<double>(cellWidth);
    const double radius = static_cast<double>(maxRuleDistance);
    const double lower = floor((p - radius - origin) / width);
    const double upper = floor((p + radius - origin) / width);
    const double lastIndex = static_cast<double>(gridResolution - 1);
    first[axis] = static_cast<int>(fmax(0.0, fmin(lower, lastIndex)));
    last[axis] = static_cast<int>(fmax(0.0, fmin(upper, lastIndex)));
  }
  // Inclusive upper bound conservatively retains tangent cells; rule predicates
  // below still decide membership using their original strict distances.
  return {first, glm::ivec3(1), last.x - first.x + 1,
      last.y - first.y + 1, last.z - first.z + 1};
#else
  const glm::ivec3 cell = positionToGridCell(
      position, gridMin, cellWidth, gridResolution);
#if BOIDS_GRID_NEIGHBOR_COUNT == 27
  return {cell - glm::ivec3(1), glm::ivec3(1), 3, 3, 3};
#else
  const glm::vec3 cellMin = gridMin + glm::vec3(cell) * cellWidth;
  const glm::vec3 localPos = position - cellMin;
  const float halfCellWidth = 0.5f * cellWidth;
  const glm::ivec3 step(
      localPos.x < halfCellWidth ? -1 : 1,
      localPos.y < halfCellWidth ? -1 : 1,
      localPos.z < halfCellWidth ? -1 : 1);
  return {cell, step, 2, 2, 2};
#endif
#endif
}

__global__ void kernComputeIndices(
    int N,
    int gridResolution,
    glm::vec3 gridMin,
    float cellWidth,
    glm::vec3 *pos,
    int *indices,
    int *gridIndices) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;

  if (index >= N) {
    return;
  }

  const glm::ivec3 cell = positionToGridCell(
      pos[index], gridMin, cellWidth, gridResolution);

  indices[index] = index;

  gridIndices[index] = gridIndex3Dto1D(
      cell.x, cell.y, cell.z, gridResolution);
}

// Fill an integer buffer; cell ranges are reset to -1 before each grid rebuild.
__global__ void kernResetIntBuffer(int N, int *intBuffer, int value) {
  int index = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (index < N) {
    intBuffer[index] = value;
  }
}

__global__ void kernIdentifyCellStartEnd(
    int N,
    int *particleGridIndices,
    int *gridCellStartIndices,
    int *gridCellEndIndices) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;

  if (index >= N) {
    return;
  }

  const int cell = particleGridIndices[index];

  if (index == 0 || particleGridIndices[index - 1] != cell) {
    gridCellStartIndices[cell] = index;
  }

  if (index == N - 1 || particleGridIndices[index + 1] != cell) {
    gridCellEndIndices[cell] = index + 1;
  }
}

__global__ void kernUpdateVelNeighborSearchScattered(
    int N,
    int gridResolution,
    glm::vec3 gridMin,
    float cellWidth,
    int *gridCellStartIndices,
    int *gridCellEndIndices,
    int *particleArrayIndices,
    glm::vec3 *pos,
    glm::vec3 *vel1,
    glm::vec3 *vel2) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;

  if (index >= N) {
    return;
  }

  const glm::vec3 selfPos = pos[index];

  const GridSearchRange search = computeGridSearchRange(
      selfPos, gridMin, cellWidth, gridResolution);

  glm::vec3 positionSum(0.0f);
  glm::vec3 separationSum(0.0f);
  glm::vec3 velocitySum(0.0f);

  int cohesionCount = 0;
  int alignmentCount = 0;

  for (int oz = 0; oz < search.countZ; ++oz) {
    const int z = search.first.z + oz * search.step.z;
    if (z < 0 || z >= gridResolution) {
      continue;
    }

    for (int oy = 0; oy < search.countY; ++oy) {
      const int y = search.first.y + oy * search.step.y;
      if (y < 0 || y >= gridResolution) {
        continue;
      }

      for (int ox = 0; ox < search.countX; ++ox) {
        const int x = search.first.x + ox * search.step.x;
        if (x < 0 || x >= gridResolution) {
          continue;
        }

        const int neighborCell =
            gridIndex3Dto1D(x, y, z, gridResolution);

        const int start = gridCellStartIndices[neighborCell];
        if (start < 0) {
          continue;
        }

        const int end = gridCellEndIndices[neighborCell];

        for (int slot = start; slot < end; ++slot) {
          const int j = particleArrayIndices[slot];

          if (j == index) {
            continue;
          }

          const glm::vec3 neighborPos = pos[j];
          const glm::vec3 offset = neighborPos - selfPos;
          const float distanceSquared = glm::dot(offset, offset);

          if (distanceSquared < rule1Distance * rule1Distance) {
            positionSum += neighborPos;
            ++cohesionCount;
          }

          if (distanceSquared < rule2Distance * rule2Distance) {
            separationSum -= offset;
          }

          if (distanceSquared < rule3Distance * rule3Distance) {
            velocitySum += vel1[j];
            ++alignmentCount;
          }
        }
      }
    }
  }

  glm::vec3 velocityChange(0.0f);

  if (cohesionCount > 0) {
    const glm::vec3 averagePosition =
        positionSum / static_cast<float>(cohesionCount);

    velocityChange += (averagePosition - selfPos) * rule1Scale;
  }

  velocityChange += separationSum * rule2Scale;

  if (alignmentCount > 0) {
    const glm::vec3 averageVelocity =
        velocitySum / static_cast<float>(alignmentCount);

    velocityChange += averageVelocity * rule3Scale;
  }

  glm::vec3 newVelocity = vel1[index] + velocityChange;

  const float speedSquared = glm::dot(newVelocity, newVelocity);

  if (speedSquared > maxSpeed * maxSpeed) {
    newVelocity *= maxSpeed / sqrtf(speedSquared);
  }

  vel2[index] = newVelocity;
}

__global__ void kernReorderBoids(
    int N,
    const int *particleArrayIndices,
    const glm::vec3 *pos,
    const glm::vec3 *vel,
    glm::vec3 *sortedPos,
    glm::vec3 *sortedVel) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;

  if (index >= N) {
    return;
  }

  const int originalIndex = particleArrayIndices[index];

  sortedPos[index] = pos[originalIndex];
  sortedVel[index] = vel[originalIndex];
}

__global__ void kernUpdateVelNeighborSearchCoherent(
    int N,
    int gridResolution,
    glm::vec3 gridMin,
    float cellWidth,
    const int *gridCellStartIndices,
    const int *gridCellEndIndices,
    const glm::vec3 *pos,
    const glm::vec3 *vel1,
    glm::vec3 *vel2) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;

  if (index >= N) {
    return;
  }

  const glm::vec3 selfPos = pos[index];

  const GridSearchRange search = computeGridSearchRange(
      selfPos, gridMin, cellWidth, gridResolution);

  glm::vec3 positionSum(0.0f);
  glm::vec3 separationSum(0.0f);
  glm::vec3 velocitySum(0.0f);

  int cohesionCount = 0;
  int alignmentCount = 0;

  for (int oz = 0; oz < search.countZ; ++oz) {
    const int z = search.first.z + oz * search.step.z;
    if (z < 0 || z >= gridResolution) {
      continue;
    }

    for (int oy = 0; oy < search.countY; ++oy) {
      const int y = search.first.y + oy * search.step.y;
      if (y < 0 || y >= gridResolution) {
        continue;
      }

      for (int ox = 0; ox < search.countX; ++ox) {
        const int x = search.first.x + ox * search.step.x;
        if (x < 0 || x >= gridResolution) {
          continue;
        }

        const int neighborCell =
            gridIndex3Dto1D(x, y, z, gridResolution);

        const int start = gridCellStartIndices[neighborCell];
        if (start < 0) {
          continue;
        }

        const int end = gridCellEndIndices[neighborCell];

        // Positions and old velocities are already sorted by cell.
        for (int j = start; j < end; ++j) {
          if (j == index) {
            continue;
          }

          const glm::vec3 neighborPos = pos[j];
          const glm::vec3 offset = neighborPos - selfPos;
          const float distanceSquared = glm::dot(offset, offset);

          if (distanceSquared < rule1Distance * rule1Distance) {
            positionSum += neighborPos;
            ++cohesionCount;
          }

          if (distanceSquared < rule2Distance * rule2Distance) {
            separationSum -= offset;
          }

          if (distanceSquared < rule3Distance * rule3Distance) {
            velocitySum += vel1[j];
            ++alignmentCount;
          }
        }
      }
    }
  }

  glm::vec3 velocityChange(0.0f);

  if (cohesionCount > 0) {
    const glm::vec3 averagePosition =
        positionSum / static_cast<float>(cohesionCount);

    velocityChange += (averagePosition - selfPos) * rule1Scale;
  }

  velocityChange += separationSum * rule2Scale;

  if (alignmentCount > 0) {
    const glm::vec3 averageVelocity =
        velocitySum / static_cast<float>(alignmentCount);

    velocityChange += averageVelocity * rule3Scale;
  }

  glm::vec3 newVelocity = vel1[index] + velocityChange;

  const float speedSquared = glm::dot(newVelocity, newVelocity);

  if (speedSquared > maxSpeed * maxSpeed) {
    newVelocity *= maxSpeed / sqrtf(speedSquared);
  }

  vel2[index] = newVelocity;
}

#if BOIDS_COHERENT_KERNEL > 0
// Fuse task creation with the existing gather. Only the first query in each
// occupied cell reserves task slots, so the sum of chunks cannot exceed N.
__global__ void kernReorderAndBuildTasks(
    int N, const int *permutation, const int *cellKeys,
    const int *cellStarts, const int *cellEnds,
    const glm::vec3 *pos, const glm::vec3 *vel,
    glm::vec3 *sortedPos, glm::vec3 *sortedVel,
    glm::ivec2 *tasks, int *taskCount) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= N) return;
  sortedPos[index] = pos[permutation[index]];
  sortedVel[index] = vel[permutation[index]];
  const int cell = cellKeys[index];
  if (index != cellStarts[cell]) return;
  const int count = cellEnds[cell] - index;
  const int chunks = (count - 1) / 32 + 1;
  const int slot = atomicAdd(taskCount, chunks);
  for (int chunk = 0; chunk < chunks; ++chunk) {
    tasks[slot + chunk] = glm::ivec2(cell, index + chunk * 32);
  }
}

// Every task belongs to one cell: its 27 candidate cells are identical for all
// 32 lanes, even in a partially filled query chunk. Different warps have private
// shared slices and never require a block-wide barrier.
template<bool UseShared>
__global__ void kernUpdateVelCoherentGrouped(
    int gridResolution, const int *cellStarts, const int *cellEnds,
    const glm::vec3 *pos, const glm::vec3 *vel1, glm::vec3 *vel2,
    const glm::ivec2 *tasks, const int *taskCount) {
  constexpr unsigned fullWarp = 0xffffffffu;
  constexpr int tileSize = BOIDS_SHARED_TILE_SIZE;
  constexpr int warpsPerBlock = blockSize / 32;
  // Structure of arrays: scalar cooperative stores and broadcast reads; no
  // assumption about glm::vec3 padding or alignment is needed.
  __shared__ float tile[UseShared ? warpsPerBlock : 1][6][UseShared ? tileSize : 1];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x / 32;
  const int globalWarp = blockIdx.x * warpsPerBlock + warp;
  const int warpStride = gridDim.x * warpsPerBlock;
  const int totalTasks = *taskCount;

  for (int task = globalWarp; task < totalTasks; task += warpStride) {
    int cell = 0, firstQuery = 0;
    if (lane == 0) {
      const glm::ivec2 item = tasks[task];
      cell = item.x;
      firstQuery = item.y;
    }
    cell = __shfl_sync(fullWarp, cell, 0);
    firstQuery = __shfl_sync(fullWarp, firstQuery, 0);
    const int query = firstQuery + lane;
    const bool active = query < cellEnds[cell];
    const glm::vec3 selfPos = active ? pos[query] : glm::vec3(0.0f);
    const int cellX = cell % gridResolution;
    const int cellY = (cell / gridResolution) % gridResolution;
    const int cellZ = cell / (gridResolution * gridResolution);
    glm::vec3 positionSum(0.0f), separationSum(0.0f), velocitySum(0.0f);
    int cohesionCount = 0, alignmentCount = 0;

    for (int z = imax(0, cellZ - 1); z <= imin(gridResolution - 1, cellZ + 1); ++z) {
      for (int y = imax(0, cellY - 1); y <= imin(gridResolution - 1, cellY + 1); ++y) {
        for (int x = imax(0, cellX - 1); x <= imin(gridResolution - 1, cellX + 1); ++x) {
          const int neighborCell = gridIndex3Dto1D(x, y, z, gridResolution);
          const int start = cellStarts[neighborCell];
          if (start < 0) continue; // Uniform within this warp.
          const int end = cellEnds[neighborCell];
          for (int base = start; base < end; base += tileSize) {
            const int count = imin(tileSize, end - base);
            if constexpr (UseShared) {
              // Inactive query lanes still load and synchronize. The first
              // barrier publishes the tile; the second protects its reuse.
              for (int t = lane; t < count; t += 32) {
                const glm::vec3 p = pos[base + t], v = vel1[base + t];
                tile[warp][0][t] = p.x; tile[warp][1][t] = p.y; tile[warp][2][t] = p.z;
                tile[warp][3][t] = v.x; tile[warp][4][t] = v.y; tile[warp][5][t] = v.z;
              }
              __syncwarp(fullWarp);
            }
            if (active) {
              for (int t = 0; t < count; ++t) {
                const int j = base + t;
                if (j == query) continue;
                glm::vec3 neighborPos;
                if constexpr (UseShared) {
                  neighborPos = glm::vec3(tile[warp][0][t], tile[warp][1][t], tile[warp][2][t]);
                } else {
                  neighborPos = pos[j];
                }
                const glm::vec3 offset = neighborPos - selfPos;
                const float distanceSquared = glm::dot(offset, offset);
                if (distanceSquared < rule1Distance * rule1Distance) {
                  positionSum += neighborPos;
                  ++cohesionCount;
                }
                if (distanceSquared < rule2Distance * rule2Distance) {
                  separationSum -= offset;
                }
                if (distanceSquared < rule3Distance * rule3Distance) {
                  if constexpr (UseShared) {
                    velocitySum += glm::vec3(tile[warp][3][t], tile[warp][4][t], tile[warp][5][t]);
                  } else {
                    velocitySum += vel1[j];
                  }
                  ++alignmentCount;
                }
              }
            }
            if constexpr (UseShared) __syncwarp(fullWarp);
          }
        }
      }
    }
    if (active) {
      glm::vec3 change(0.0f);
      if (cohesionCount > 0) {
        change += (positionSum / static_cast<float>(cohesionCount) - selfPos) * rule1Scale;
      }
      change += separationSum * rule2Scale;
      if (alignmentCount > 0) {
        change += (velocitySum / static_cast<float>(alignmentCount)) * rule3Scale;
      }
      glm::vec3 velocity = vel1[query] + change;
      const float speedSquared = glm::dot(velocity, velocity);
      if (speedSquared > maxSpeed * maxSpeed) velocity *= maxSpeed / sqrtf(speedSquared);
      vel2[query] = velocity;
    }
  }
}
#endif

/**
* Advance the Boids simulation by dt using all-pairs neighbor search.
*/
void Boids::stepSimulationNaive(float dt) {
  if (numObjects <= 0) {
    return;
  }

  const dim3 fullBlocksPerGrid(
      (numObjects + blockSize - 1) / blockSize);

  // Compute next-step velocities from the current state.
  kernUpdateVelocityBruteForce<<<fullBlocksPerGrid, blockSize>>>(
      numObjects, dev_pos, dev_vel1, dev_vel2);
  checkCUDAErrorWithLine("kernUpdateVelocityBruteForce failed!");

  // Move the boids using the newly computed velocities.
  kernUpdatePos<<<fullBlocksPerGrid, blockSize>>>(
      numObjects, dt, dev_pos, dev_vel2);
  checkCUDAErrorWithLine("kernUpdatePos failed!");

  // Make dev_vel1 the current velocity buffer for the next frame.
  glm::vec3 *temp = dev_vel1;
  dev_vel1 = dev_vel2;
  dev_vel2 = temp;
}

void Boids::stepSimulationScatteredGrid(float dt) {
  if (numObjects <= 0) {
    return;
  }

  const dim3 particleBlocks(
      (numObjects + blockSize - 1) / blockSize);

  const dim3 cellBlocks(
      (gridCellCount + blockSize - 1) / blockSize);

  // 1. Compute cell keys and original particle indices.
  kernComputeIndices<<<particleBlocks, blockSize>>>(
      numObjects,
      gridSideCount,
      gridMinimum,
      gridCellWidth,
      dev_pos,
      dev_particleArrayIndices,
      dev_particleGridIndices);
  checkCUDAErrorWithLine("kernComputeIndices failed!");

  // 2. Sort cell keys and carry the particle indices with them.
  thrust::sort_by_key(
      thrust::device,
      dev_thrust_particleGridIndices,
      dev_thrust_particleGridIndices + numObjects,
      dev_thrust_particleArrayIndices);
  checkCUDAErrorWithLine("sort_by_key failed!");

  // 3. Clear every cell, including cells that became empty.
  kernResetIntBuffer<<<cellBlocks, blockSize>>>(
      gridCellCount, dev_gridCellStartIndices, -1);
  checkCUDAErrorWithLine("reset gridCellStartIndices failed!");

  kernResetIntBuffer<<<cellBlocks, blockSize>>>(
      gridCellCount, dev_gridCellEndIndices, -1);
  checkCUDAErrorWithLine("reset gridCellEndIndices failed!");

  // 4. Identify each occupied cell's half-open range.
  kernIdentifyCellStartEnd<<<particleBlocks, blockSize>>>(
      numObjects,
      dev_particleGridIndices,
      dev_gridCellStartIndices,
      dev_gridCellEndIndices);
  checkCUDAErrorWithLine("kernIdentifyCellStartEnd failed!");

  // 5. Compute new velocities using nearby cells.
  kernUpdateVelNeighborSearchScattered<<<particleBlocks, blockSize>>>(
      numObjects,
      gridSideCount,
      gridMinimum,
      gridCellWidth,
      dev_gridCellStartIndices,
      dev_gridCellEndIndices,
      dev_particleArrayIndices,
      dev_pos,
      dev_vel1,
      dev_vel2);
  checkCUDAErrorWithLine("scattered velocity update failed!");

  // 6. Update positions using the new velocities.
  kernUpdatePos<<<particleBlocks, blockSize>>>(
      numObjects, dt, dev_pos, dev_vel2);
  checkCUDAErrorWithLine("kernUpdatePos failed!");

  // 7. Make dev_vel1 the current velocity buffer.
  glm::vec3 *temp = dev_vel1;
  dev_vel1 = dev_vel2;
  dev_vel2 = temp;
}

void Boids::stepSimulationCoherentGrid(float dt) {
  if (numObjects <= 0) {
    return;
  }

  const dim3 particleBlocks(
      (numObjects + blockSize - 1) / blockSize);

  const dim3 cellBlocks(
      (gridCellCount + blockSize - 1) / blockSize);

  // 1. Compute cell keys and indices in the current particle arrays.
  kernComputeIndices<<<particleBlocks, blockSize>>>(
      numObjects,
      gridSideCount,
      gridMinimum,
      gridCellWidth,
      dev_pos,
      dev_particleArrayIndices,
      dev_particleGridIndices);
  checkCUDAErrorWithLine("coherent kernComputeIndices failed!");

  // 2. Sort cell keys and carry the current particle indices.
  thrust::sort_by_key(
      thrust::device,
      dev_thrust_particleGridIndices,
      dev_thrust_particleGridIndices + numObjects,
      dev_thrust_particleArrayIndices);
  checkCUDAErrorWithLine("coherent sort_by_key failed!");

  // 3. Clear all cell ranges.
  kernResetIntBuffer<<<cellBlocks, blockSize>>>(
      gridCellCount, dev_gridCellStartIndices, -1);
  checkCUDAErrorWithLine("coherent reset start indices failed!");

  kernResetIntBuffer<<<cellBlocks, blockSize>>>(
      gridCellCount, dev_gridCellEndIndices, -1);
  checkCUDAErrorWithLine("coherent reset end indices failed!");

  // 4. Identify each occupied cell's half-open range.
  kernIdentifyCellStartEnd<<<particleBlocks, blockSize>>>(
      numObjects,
      dev_particleGridIndices,
      dev_gridCellStartIndices,
      dev_gridCellEndIndices);
  checkCUDAErrorWithLine("coherent identify cell ranges failed!");

  // 5-6. The default path retains its original particle mapping. Grouped
  // modes construct a GPU-only query queue while gathering the sorted state.
#if BOIDS_COHERENT_KERNEL > 0
  cudaMemsetAsync(dev_coherentTaskCount, 0, sizeof(int));
  checkCUDAErrorWithLine("reset coherent task count failed!");
  kernReorderAndBuildTasks<<<particleBlocks, blockSize>>>(
      numObjects, dev_particleArrayIndices, dev_particleGridIndices,
      dev_gridCellStartIndices, dev_gridCellEndIndices, dev_pos, dev_vel1,
      dev_posCoherent, dev_velCoherent, dev_coherentTasks, dev_coherentTaskCount);
  checkCUDAErrorWithLine("coherent gather and build tasks failed!");
  kernUpdateVelCoherentGrouped<BOIDS_COHERENT_KERNEL == 2><<<coherentWorkerBlockCount, blockSize>>>(
      gridSideCount, dev_gridCellStartIndices, dev_gridCellEndIndices,
      dev_posCoherent, dev_velCoherent, dev_vel2,
      dev_coherentTasks, dev_coherentTaskCount);
#else
  // 5. Reorder positions and old velocities using the same permutation.
  kernReorderBoids<<<particleBlocks, blockSize>>>(
      numObjects,
      dev_particleArrayIndices,
      dev_pos,
      dev_vel1,
      dev_posCoherent,
      dev_velCoherent);
  checkCUDAErrorWithLine("kernReorderBoids failed!");

  // 6. Read sorted old state and write new velocities in sorted order.
  kernUpdateVelNeighborSearchCoherent<<<particleBlocks, blockSize>>>(
      numObjects,
      gridSideCount,
      gridMinimum,
      gridCellWidth,
      dev_gridCellStartIndices,
      dev_gridCellEndIndices,
      dev_posCoherent,
      dev_velCoherent,
      dev_vel2);
#endif
  checkCUDAErrorWithLine("coherent velocity update failed!");

  // 7. Update the sorted positions using the new sorted velocities.
  kernUpdatePos<<<particleBlocks, blockSize>>>(
      numObjects,
      dt,
      dev_posCoherent,
      dev_vel2);
  checkCUDAErrorWithLine("coherent position update failed!");

  // 8. Publish the new position and velocity arrays.
  glm::vec3 *tempPos = dev_pos;
  dev_pos = dev_posCoherent;
  dev_posCoherent = tempPos;

  glm::vec3 *tempVel = dev_vel1;
  dev_vel1 = dev_vel2;
  dev_vel2 = tempVel;
}

void Boids::endSimulation() {
  cudaFree(dev_coherentTasks);
  cudaFree(dev_coherentTaskCount);
  dev_coherentTasks = nullptr;
  dev_coherentTaskCount = nullptr;
  cudaFree(dev_vel1);
  cudaFree(dev_vel2);
  cudaFree(dev_pos);

  cudaFree(dev_posCoherent);
  cudaFree(dev_velCoherent);

  cudaFree(dev_particleArrayIndices);
  cudaFree(dev_particleGridIndices);
  cudaFree(dev_gridCellStartIndices);
  cudaFree(dev_gridCellEndIndices);
}

void Boids::unitTest() {
  // Retain the starter's Thrust key/value sorting demonstration for the viewer.
  // Numerical simulation checks are in tests/grid_looping_validation.cu.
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

  // Upload keys and their associated values.
  cudaMemcpy(dev_intKeys, intKeys.get(), sizeof(int) * N, cudaMemcpyHostToDevice);
  cudaMemcpy(dev_intValues, intValues.get(), sizeof(int) * N, cudaMemcpyHostToDevice);

  // Wrap the raw device arrays in Thrust iterators.
  thrust::device_ptr<int> dev_thrust_keys(dev_intKeys);
  thrust::device_ptr<int> dev_thrust_values(dev_intValues);
  // Sort keys while carrying the associated values.
  thrust::sort_by_key(dev_thrust_keys, dev_thrust_keys + N, dev_thrust_values);

  // Download the sorted pairs for display.
  cudaMemcpy(intKeys.get(), dev_intKeys, sizeof(int) * N, cudaMemcpyDeviceToHost);
  cudaMemcpy(intValues.get(), dev_intValues, sizeof(int) * N, cudaMemcpyDeviceToHost);
  checkCUDAErrorWithLine("memcpy back failed!");

  std::cout << "after unstable sort: " << std::endl;
  for (int i = 0; i < N; i++) {
    std::cout << "  key: " << intKeys[i];
    std::cout << " value: " << intValues[i] << std::endl;
  }

  // Release the demonstration buffers.
  cudaFree(dev_intKeys);
  cudaFree(dev_intValues);
  checkCUDAErrorWithLine("cudaFree failed!");
  return;
}
