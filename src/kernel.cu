#define GLM_FORCE_CUDA

#include <cuda.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include "kernel.h"

#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <thrust/sort.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr float kRule1Distance = 5.0f;
constexpr float kRule2Distance = 3.0f;
constexpr float kRule3Distance = 5.0f;
constexpr float kRule1DistanceSquared = kRule1Distance * kRule1Distance;
constexpr float kRule2DistanceSquared = kRule2Distance * kRule2Distance;
constexpr float kRule3DistanceSquared = kRule3Distance * kRule3Distance;
constexpr float kBoundedCullDistanceSquared =
    kRule1DistanceSquared *
    (1.0f + 8.0f * std::numeric_limits<float>::epsilon());
constexpr float kRule1Scale = 0.01f;
constexpr float kRule2Scale = 0.1f;
constexpr float kRule3Scale = 0.1f;
constexpr float kMaximumSpeed = 1.0f;
constexpr float kSceneScale = 100.0f;
constexpr int kWarpTaskSize = 32;
constexpr unsigned int kFullWarpMask = 0xffffffffu;

// A limit makes bad cell widths fail predictably instead of attempting a cubic
// allocation. 16M cells already require roughly 256 MiB of grid metadata.
constexpr std::uint64_t kPracticalGridCellLimit = 16ull * 1024ull * 1024ull;
constexpr float kMaximumPracticalCellWidth = 1000000.0f;

static_assert(sizeof(glm::vec3) == 12,
              "The shared kernels require 12-byte, tightly packed glm::vec3 values");

enum class ProfileStage : int {
    Keys = 0,
    Sort,
    Ranges,
    Gather,
    Tasks,
    Velocity,
    Integrate,
    Count
};

constexpr int kProfileStageCount = static_cast<int>(ProfileStage::Count);

struct EventSet {
    cudaEvent_t totalStart = nullptr;
    cudaEvent_t totalEnd = nullptr;
    std::array<cudaEvent_t, kProfileStageCount> stageStart{};
    std::array<cudaEvent_t, kProfileStageCount> stageEnd{};
    bool created = false;
};

struct GridSpec {
    int sideCount = 0;
    int cellCount = 0;
    float cellWidth = 0.0f;
    float inverseCellWidth = 0.0f;
    glm::vec3 minimum = glm::vec3(0.0f);
};

int g_numObjects = 0;
bool g_initialized = false;
Boids::SimulationConfig g_config;
Boids::StepTimings g_lastTimings;
int g_lastVelocityBlockCount = 0;
GridSpec g_grid;

glm::vec3* g_positions = nullptr;
glm::vec3* g_positionScratch = nullptr;
glm::vec3* g_velocityCurrent = nullptr;
glm::vec3* g_velocityScratch = nullptr;
int* g_ids = nullptr;
int* g_idScratch = nullptr;

int* g_particleArrayIndices = nullptr;
int* g_particleGridIndices = nullptr;
int* g_gridCellStarts = nullptr;
int* g_gridCellEnds = nullptr;

// Shared-memory scheduling data. Counts and offsets include a sentinel entry;
// offsets[cellCount] is the device-resident actual task count.
int* g_taskCounts = nullptr;
int* g_taskOffsets = nullptr;
int* g_taskCells = nullptr;
int* g_taskStarts = nullptr;
int g_taskCapacity = 0;

EventSet g_events;
std::array<bool, kProfileStageCount> g_profiledStages{};

[[noreturn]] void throwCudaError(cudaError_t error, const std::string& operation) {
    std::ostringstream message;
    message << operation << " failed: " << cudaGetErrorString(error)
            << " (CUDA error " << static_cast<int>(error) << ')';
    throw std::runtime_error(message.str());
}

void checkCuda(cudaError_t error, const std::string& operation) {
    if (error != cudaSuccess) {
        throwCudaError(error, operation);
    }
}

void checkKernelLaunch(const char* kernelName) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throwCudaError(error, std::string("launching ") + kernelName);
    }
}

std::size_t checkedMultiply(std::size_t left, std::size_t right,
                            const char* description) {
    if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left) {
        throw std::invalid_argument(std::string(description) + " size overflows size_t");
    }
    return left * right;
}

std::size_t checkedAdd(std::size_t left, std::size_t right,
                       const char* description) {
    if (right > std::numeric_limits<std::size_t>::max() - left) {
        throw std::invalid_argument(std::string(description) + " size overflows size_t");
    }
    return left + right;
}

unsigned int blocksFor(std::size_t count, int blockSize) {
    if (count == 0) {
        return 0;
    }
    return static_cast<unsigned int>((count + static_cast<std::size_t>(blockSize) - 1) /
                                     static_cast<std::size_t>(blockSize));
}

bool usesWarpPackedSharedKernel(int blockSize) {
    return blockSize > 0 && blockSize % kWarpTaskSize == 0;
}

int sharedTaskTileSize(int blockSize) {
    return usesWarpPackedSharedKernel(blockSize) ? kWarpTaskSize : blockSize;
}

int sharedTasksPerVelocityBlock(int blockSize) {
    return usesWarpPackedSharedKernel(blockSize) ? blockSize / kWarpTaskSize : 1;
}

bool isFiniteVec3(const glm::vec3& value) {
    return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
}

const char* stageName(ProfileStage stage) {
    switch (stage) {
    case ProfileStage::Keys: return "keys";
    case ProfileStage::Sort: return "sort";
    case ProfileStage::Ranges: return "ranges";
    case ProfileStage::Gather: return "gather";
    case ProfileStage::Tasks: return "tasks";
    case ProfileStage::Velocity: return "velocity";
    case ProfileStage::Integrate: return "integrate";
    case ProfileStage::Count: break;
    }
    return "unknown";
}

void destroyEventsNoThrow(cudaError_t& firstError) {
    auto destroyOne = [&firstError](cudaEvent_t& event) {
        if (event != nullptr) {
            const cudaError_t error = cudaEventDestroy(event);
            if (firstError == cudaSuccess && error != cudaSuccess) {
                firstError = error;
            }
            event = nullptr;
        }
    };

    destroyOne(g_events.totalStart);
    destroyOne(g_events.totalEnd);
    for (int i = 0; i < kProfileStageCount; ++i) {
        destroyOne(g_events.stageStart[i]);
        destroyOne(g_events.stageEnd[i]);
    }
    g_events.created = false;
}

void createEvents() {
    if (g_events.created) {
        return;
    }

    try {
        checkCuda(cudaEventCreate(&g_events.totalStart), "creating total-start event");
        checkCuda(cudaEventCreate(&g_events.totalEnd), "creating total-end event");
        for (int i = 0; i < kProfileStageCount; ++i) {
            checkCuda(cudaEventCreate(&g_events.stageStart[i]),
                      std::string("creating ") + stageName(static_cast<ProfileStage>(i)) +
                          "-start event");
            checkCuda(cudaEventCreate(&g_events.stageEnd[i]),
                      std::string("creating ") + stageName(static_cast<ProfileStage>(i)) +
                          "-end event");
        }
        g_events.created = true;
    } catch (...) {
        cudaError_t ignored = cudaSuccess;
        destroyEventsNoThrow(ignored);
        throw;
    }
}

template <typename T>
void freeDeviceNoThrow(T*& pointer, cudaError_t& firstError) {
    if (pointer != nullptr) {
        const cudaError_t error = cudaFree(pointer);
        if (firstError == cudaSuccess && error != cudaSuccess) {
            firstError = error;
        }
        pointer = nullptr;
    }
}

void releaseAllNoThrow(cudaError_t& firstError) {
    freeDeviceNoThrow(g_positions, firstError);
    freeDeviceNoThrow(g_positionScratch, firstError);
    freeDeviceNoThrow(g_velocityCurrent, firstError);
    freeDeviceNoThrow(g_velocityScratch, firstError);
    freeDeviceNoThrow(g_ids, firstError);
    freeDeviceNoThrow(g_idScratch, firstError);
    freeDeviceNoThrow(g_particleArrayIndices, firstError);
    freeDeviceNoThrow(g_particleGridIndices, firstError);
    freeDeviceNoThrow(g_gridCellStarts, firstError);
    freeDeviceNoThrow(g_gridCellEnds, firstError);
    freeDeviceNoThrow(g_taskCounts, firstError);
    freeDeviceNoThrow(g_taskOffsets, firstError);
    freeDeviceNoThrow(g_taskCells, firstError);
    freeDeviceNoThrow(g_taskStarts, firstError);
    destroyEventsNoThrow(firstError);

    g_numObjects = 0;
    g_initialized = false;
    g_taskCapacity = 0;
    g_grid = GridSpec{};
    g_config = Boids::SimulationConfig{};
    g_lastTimings = Boids::StepTimings{};
    g_lastVelocityBlockCount = 0;
    g_profiledStages.fill(false);
}

template <typename T>
void allocateDevice(T*& pointer, std::size_t count, const char* name) {
    pointer = nullptr;
    if (count == 0) {
        return;
    }
    const std::size_t bytes = checkedMultiply(count, sizeof(T), name);
    checkCuda(cudaMalloc(reinterpret_cast<void**>(&pointer), bytes),
              std::string("allocating ") + name);
}

GridSpec validateConfiguration(int objectCount,
                               const Boids::SimulationConfig& config,
                               cudaDeviceProp& properties) {
    if (objectCount < 0) {
        throw std::invalid_argument("initSimulation requires N >= 0");
    }
    if (config.search != Boids::SearchMethod::Fixed &&
        config.search != Boids::SearchMethod::Bounded) {
        throw std::invalid_argument("SimulationConfig.search is not a valid SearchMethod");
    }
    if (!std::isfinite(config.cellWidth) || config.cellWidth <= 0.0f) {
        throw std::invalid_argument("SimulationConfig.cellWidth must be finite and positive");
    }
    if (config.cellWidth < kRule1Distance) {
        throw std::invalid_argument("SimulationConfig.cellWidth must be at least 5");
    }
    if (config.cellWidth > kMaximumPracticalCellWidth) {
        throw std::invalid_argument("SimulationConfig.cellWidth exceeds the practical limit");
    }
    if (config.search == Boids::SearchMethod::Fixed &&
        config.cellWidth != 5.0f && config.cellWidth != 10.0f) {
        throw std::invalid_argument(
            "fixed grid search supports only cell widths 5 and 10; use bounded search otherwise");
    }

    int device = 0;
    checkCuda(cudaGetDevice(&device), "getting the active CUDA device");
    checkCuda(cudaGetDeviceProperties(&properties, device),
              "querying CUDA device properties");

    if (config.blockSize <= 0 || config.blockSize > properties.maxThreadsPerBlock ||
        config.blockSize > properties.maxThreadsDim[0]) {
        std::ostringstream message;
        message << "SimulationConfig.blockSize=" << config.blockSize
                << " is outside the device-supported range 1.."
                << std::min(properties.maxThreadsPerBlock, properties.maxThreadsDim[0]);
        throw std::invalid_argument(message.str());
    }

    const std::size_t requestedShared =
        checkedMultiply(static_cast<std::size_t>(config.blockSize),
                        2 * sizeof(glm::vec3), "shared-memory request");
    if (requestedShared > properties.sharedMemPerBlock) {
        std::ostringstream message;
        message << "blockSize=" << config.blockSize << " requires " << requestedShared
                << " bytes of shared memory, but the device limit is "
                << properties.sharedMemPerBlock;
        throw std::invalid_argument(message.str());
    }

    const double halfSideDouble =
        std::floor(static_cast<double>(kSceneScale) /
                   static_cast<double>(config.cellWidth)) + 1.0;
    if (!std::isfinite(halfSideDouble) || halfSideDouble < 1.0 ||
        halfSideDouble > static_cast<double>(std::numeric_limits<int>::max() / 2)) {
        throw std::invalid_argument("cell width produces an invalid grid side count");
    }

    const std::uint64_t side =
        2ull * static_cast<std::uint64_t>(halfSideDouble);
    if (side != 0 && side > std::numeric_limits<std::uint64_t>::max() / side) {
        throw std::invalid_argument("grid cell count overflows 64-bit arithmetic");
    }
    const std::uint64_t sideSquared = side * side;
    if (side != 0 && sideSquared > std::numeric_limits<std::uint64_t>::max() / side) {
        throw std::invalid_argument("grid cell count overflows 64-bit arithmetic");
    }
    const std::uint64_t cellCount = sideSquared * side;
    if (cellCount > kPracticalGridCellLimit) {
        std::ostringstream message;
        message << "cell width " << config.cellWidth << " creates " << cellCount
                << " cells, exceeding the practical limit of "
                << kPracticalGridCellLimit;
        throw std::invalid_argument(message.str());
    }
    if (side > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
        cellCount > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("grid dimensions exceed 32-bit kernel indexing");
    }

    GridSpec result;
    result.sideCount = static_cast<int>(side);
    result.cellCount = static_cast<int>(cellCount);
    result.cellWidth = config.cellWidth;
    result.inverseCellWidth = 1.0f / config.cellWidth;
    const float halfGridWidth =
        config.cellWidth * static_cast<float>(halfSideDouble);
    if (!std::isfinite(result.inverseCellWidth) || result.inverseCellWidth <= 0.0f ||
        !std::isfinite(halfGridWidth)) {
        throw std::invalid_argument("cell width produces non-finite grid parameters");
    }
    // Assignment, rather than decrement, is important for repeated initialization.
    result.minimum = glm::vec3(-halfGridWidth, -halfGridWidth, -halfGridWidth);

    const unsigned int objectBlocks = blocksFor(static_cast<std::size_t>(objectCount),
                                                config.blockSize);
    const unsigned int cellBlocks = blocksFor(static_cast<std::size_t>(result.cellCount),
                                              config.blockSize);
    if (objectBlocks > static_cast<unsigned int>(properties.maxGridSize[0]) ||
        cellBlocks > static_cast<unsigned int>(properties.maxGridSize[0])) {
        throw std::invalid_argument("problem dimensions exceed the device's x-grid limit");
    }

    return result;
}

std::size_t estimateAllocationBytes(int objectCount, const GridSpec& grid,
                                    int blockSize, int& taskCapacity) {
    const std::size_t n = static_cast<std::size_t>(objectCount);
    const std::size_t cells = static_cast<std::size_t>(grid.cellCount);
    const std::size_t tileSize =
        static_cast<std::size_t>(sharedTaskTileSize(blockSize));
    // Every task owns at least one particle, so tasks <= N. Also, summing
    // ceil(occupancy / tileSize) over nonempty cells is at most
    // nonemptyCells + floor(N / tileSize), hence cells + floor(N / tileSize).
    const std::size_t taskBound = checkedAdd(cells, n / tileSize,
                                             "task capacity");
    const std::size_t capacity = std::min(n, taskBound);
    if (capacity > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("shared task capacity exceeds 32-bit indexing");
    }
    taskCapacity = static_cast<int>(capacity);

    std::size_t total = 0;
    // Two position arrays, two velocity arrays, two ID arrays, and key/value arrays.
    total = checkedAdd(total, checkedMultiply(n, 4 * sizeof(glm::vec3), "particle vectors"),
                       "total allocation");
    total = checkedAdd(total, checkedMultiply(n, 4 * sizeof(int), "particle integers"),
                       "total allocation");
    // Start/end plus task count/offset, the latter with one sentinel.
    total = checkedAdd(total, checkedMultiply(cells, 2 * sizeof(int), "cell ranges"),
                       "total allocation");
    total = checkedAdd(total, checkedMultiply(cells + 1, 2 * sizeof(int),
                                              "task scans"),
                       "total allocation");
    total = checkedAdd(total, checkedMultiply(capacity, 2 * sizeof(int), "task map"),
                       "total allocation");
    // Leave an explicit allowance for Thrust's sort/scan temporary storage.
    total = checkedAdd(total, checkedMultiply(n, 2 * sizeof(int), "Thrust allowance"),
                       "total allocation");
    return total;
}

void verifyAvailableMemory(std::size_t requestedBytes) {
    std::size_t freeBytes = 0;
    std::size_t totalBytes = 0;
    checkCuda(cudaMemGetInfo(&freeBytes, &totalBytes), "querying CUDA device memory");
    (void)totalBytes;
    // Keeping ten percent free also leaves room for runtime and rendering allocations.
    const std::size_t safeBudget = freeBytes - freeBytes / 10;
    if (requestedBytes > safeBudget) {
        std::ostringstream message;
        message << "simulation requires approximately " << requestedBytes
                << " bytes (including a Thrust allowance), but only " << freeBytes
                << " device bytes are currently free";
        throw std::runtime_error(message.str());
    }
}

__host__ __device__ unsigned int mixBits(unsigned int value) {
    value = (value + 0x7ed55d16u) + (value << 12u);
    value = (value ^ 0xc761c23cu) ^ (value >> 19u);
    value = (value + 0x165667b1u) + (value << 5u);
    value = (value + 0xd3a2646cu) ^ (value << 9u);
    value = (value + 0xfd7046c5u) + (value << 3u);
    value = (value ^ 0xb55a4f09u) ^ (value >> 16u);
    return value;
}

__device__ float randomSigned(unsigned int seed, int index, unsigned int component) {
    const unsigned int input = seed ^ (static_cast<unsigned int>(index) * 0x9e3779b9u) ^
                               (component * 0x85ebca6bu);
    const unsigned int mantissa = mixBits(input) & 0x00ffffffu;
    return (static_cast<float>(mantissa) / 16777215.0f) * 2.0f - 1.0f;
}

__global__ void kernInitializeParticles(int count, unsigned int seed,
                                        glm::vec3* positions, int* ids) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= count) {
        return;
    }
    positions[index] = glm::vec3(kSceneScale * randomSigned(seed, index, 0u),
                                 kSceneScale * randomSigned(seed, index, 1u),
                                 kSceneScale * randomSigned(seed, index, 2u));
    ids[index] = index;
}

__global__ void kernInitializeIds(int count, int* ids) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < count) {
        ids[index] = index;
    }
}

__host__ __device__ double cellPlane(float minimum, float cellWidth,
                                     int coordinate) {
    // One plane formula is shared by coordinate correction, fixed half-cell
    // selection, and bounded AABB culling.
    return static_cast<double>(minimum) +
           static_cast<double>(coordinate) * static_cast<double>(cellWidth);
}

__device__ int clampedCellCoordinate(double position, float minimum,
                                     float inverseWidth, float cellWidth,
                                     int sideCount) {
    // The reciprocal multiply is a fast initial estimate. Float subtraction can
    // round across a plane, so compare the original value with explicit planes
    // and repair the estimate before it is used as an array index.
    const float scaled = (static_cast<float>(position) - minimum) * inverseWidth;
    int coordinate = 0;
    if (scaled <= 0.0f) {
        coordinate = 0;
    } else if (scaled >= static_cast<float>(sideCount)) {
        coordinate = sideCount - 1;
    } else {
        coordinate = static_cast<int>(floorf(scaled));
        coordinate = coordinate < sideCount ? coordinate : sideCount - 1;
    }

    while (coordinate > 0 &&
           position < cellPlane(minimum, cellWidth, coordinate)) {
        --coordinate;
    }
    while (coordinate < sideCount - 1 &&
           position >= cellPlane(minimum, cellWidth, coordinate + 1)) {
        ++coordinate;
    }
    return coordinate;
}

__device__ int3 positionToCell(const glm::vec3& position, const glm::vec3& minimum,
                               float inverseWidth, float cellWidth, int sideCount) {
    return make_int3(
        clampedCellCoordinate(static_cast<double>(position.x), minimum.x,
                              inverseWidth, cellWidth, sideCount),
        clampedCellCoordinate(static_cast<double>(position.y), minimum.y,
                              inverseWidth, cellWidth, sideCount),
        clampedCellCoordinate(static_cast<double>(position.z), minimum.z,
                              inverseWidth, cellWidth, sideCount));
}

__host__ __device__ int gridIndex3Dto1D(int x, int y, int z, int sideCount) {
    // x is innermost so adjacent x cells are contiguous.
    return x + y * sideCount + z * sideCount * sideCount;
}

__device__ int clampCell(int coordinate, int sideCount) {
    return coordinate < 0 ? 0 : (coordinate >= sideCount ? sideCount - 1 : coordinate);
}

struct CellBounds {
    int3 minimum;
    int3 maximum;
};

__device__ CellBounds fixedSearchBounds(const glm::vec3& position, int3 cell,
                                        const glm::vec3& gridMinimum,
                                        float cellWidth, int sideCount) {
    CellBounds bounds;
    if (cellWidth == 5.0f) {
        bounds.minimum = make_int3(clampCell(cell.x - 1, sideCount),
                                   clampCell(cell.y - 1, sideCount),
                                   clampCell(cell.z - 1, sideCount));
        bounds.maximum = make_int3(clampCell(cell.x + 1, sideCount),
                                   clampCell(cell.y + 1, sideCount),
                                   clampCell(cell.z + 1, sideCount));
        return bounds;
    }

    const double midpointX = cellPlane(gridMinimum.x, cellWidth, cell.x) +
                             0.5 * static_cast<double>(cellWidth);
    const double midpointY = cellPlane(gridMinimum.y, cellWidth, cell.y) +
                             0.5 * static_cast<double>(cellWidth);
    const double midpointZ = cellPlane(gridMinimum.z, cellWidth, cell.z) +
                             0.5 * static_cast<double>(cellWidth);

    const int minX = static_cast<double>(position.x) < midpointX ? cell.x - 1 : cell.x;
    const int minY = static_cast<double>(position.y) < midpointY ? cell.y - 1 : cell.y;
    const int minZ = static_cast<double>(position.z) < midpointZ ? cell.z - 1 : cell.z;
    bounds.minimum = make_int3(clampCell(minX, sideCount),
                               clampCell(minY, sideCount),
                               clampCell(minZ, sideCount));
    bounds.maximum = make_int3(clampCell(minX + 1, sideCount),
                               clampCell(minY + 1, sideCount),
                               clampCell(minZ + 1, sideCount));
    return bounds;
}

__device__ CellBounds boundedSearchBounds(const glm::vec3& position,
                                          const glm::vec3& gridMinimum,
                                          float inverseCellWidth, float cellWidth,
                                          int sideCount) {
    // If the float neighbor norm is below 25, every rounded component delta is
    // below exactly representable 5. RN monotonicity then makes the exact axis
    // difference below 5 too, so these directed endpoints enclose every neighbor.
    const float lowerX = __fsub_rd(position.x, kRule1Distance);
    const float lowerY = __fsub_rd(position.y, kRule1Distance);
    const float lowerZ = __fsub_rd(position.z, kRule1Distance);
    const float upperX = __fadd_ru(position.x, kRule1Distance);
    const float upperY = __fadd_ru(position.y, kRule1Distance);
    const float upperZ = __fadd_ru(position.z, kRule1Distance);
    CellBounds bounds;
    bounds.minimum = make_int3(
        clampedCellCoordinate(lowerX, gridMinimum.x, inverseCellWidth,
                              cellWidth, sideCount),
        clampedCellCoordinate(lowerY, gridMinimum.y, inverseCellWidth,
                              cellWidth, sideCount),
        clampedCellCoordinate(lowerZ, gridMinimum.z, inverseCellWidth,
                              cellWidth, sideCount));
    bounds.maximum = make_int3(
        clampedCellCoordinate(upperX, gridMinimum.x, inverseCellWidth,
                              cellWidth, sideCount),
        clampedCellCoordinate(upperY, gridMinimum.y, inverseCellWidth,
                              cellWidth, sideCount),
        clampedCellCoordinate(upperZ, gridMinimum.z, inverseCellWidth,
                              cellWidth, sideCount));
    return bounds;
}

__device__ float pointAxisDistanceToCell(float point, float low, float high,
                                         int coordinate, int sideCount) {
    // Clamped edge cells represent everything outside the nominal grid as well.
    if (point < low) {
        return coordinate == 0 ? 0.0f : __fsub_rd(low, point);
    }
    if (point > high) {
        return coordinate == sideCount - 1 ? 0.0f : __fsub_rd(point, high);
    }
    return 0.0f;
}

__device__ bool cellMayIntersectNeighborhood(const glm::vec3& position,
                                             int x, int y, int z,
                                             const glm::vec3& gridMinimum,
                                             float cellWidth, int sideCount) {
    // sideCount is at most 42 for supported widths, so integer coordinates are
    // exactly representable. Directed FMAs enclose the exact double planes used
    // by coordinate correction.
    const float lowX = __fmaf_rd(static_cast<float>(x), cellWidth, gridMinimum.x);
    const float lowY = __fmaf_rd(static_cast<float>(y), cellWidth, gridMinimum.y);
    const float lowZ = __fmaf_rd(static_cast<float>(z), cellWidth, gridMinimum.z);
    const float highX =
        __fmaf_ru(static_cast<float>(x + 1), cellWidth, gridMinimum.x);
    const float highY =
        __fmaf_ru(static_cast<float>(y + 1), cellWidth, gridMinimum.y);
    const float highZ =
        __fmaf_ru(static_cast<float>(z + 1), cellWidth, gridMinimum.z);

    // For every q in the cell, monotonicity and RN sign symmetry make each RD
    // plane-to-point distance no larger than abs(RN(q - position)). RD squares
    // and this left-associated RD sum thus bound the exact sum of those rounded
    // component squares from below. Any three-product/two-add (or contracted)
    // particle norm has relative error at most gamma_5; 8*FLT_EPSILON = 16u
    // safely covers that at radius 5 (and negligible subnormal absolute error).
    // Tangent cells retained by the margin remain subject to the unchanged <25
    // particle predicate.
    const float dx = pointAxisDistanceToCell(position.x, lowX, highX, x, sideCount);
    const float dy = pointAxisDistanceToCell(position.y, lowY, highY, y, sideCount);
    const float dz = pointAxisDistanceToCell(position.z, lowZ, highZ, z, sideCount);
    float distanceSquared = __fmul_rd(dx, dx);
    distanceSquared = __fadd_rd(distanceSquared, __fmul_rd(dy, dy));
    distanceSquared = __fadd_rd(distanceSquared, __fmul_rd(dz, dz));
    return distanceSquared <= kBoundedCullDistanceSquared;
}

struct RuleAccumulator {
    glm::vec3 cohesionSum;
    glm::vec3 separation;
    glm::vec3 alignmentSum;
    int cohesionCount;
    int alignmentCount;
};

__device__ RuleAccumulator makeAccumulator() {
    RuleAccumulator result;
    result.cohesionSum = glm::vec3(0.0f);
    result.separation = glm::vec3(0.0f);
    result.alignmentSum = glm::vec3(0.0f);
    result.cohesionCount = 0;
    result.alignmentCount = 0;
    return result;
}

__device__ void accumulateNeighbor(const glm::vec3& selfPosition,
                                   const glm::vec3& otherPosition,
                                   const glm::vec3& otherVelocity,
                                   RuleAccumulator& accumulator) {
    const glm::vec3 displacement = otherPosition - selfPosition;
    const float distanceSquared = displacement.x * displacement.x +
                                  displacement.y * displacement.y +
                                  displacement.z * displacement.z;
    if (distanceSquared < kRule1DistanceSquared) {
        accumulator.cohesionSum += otherPosition;
        ++accumulator.cohesionCount;
    }
    if (distanceSquared < kRule2DistanceSquared) {
        accumulator.separation -= displacement;
    }
    if (distanceSquared < kRule3DistanceSquared) {
        accumulator.alignmentSum += otherVelocity;
        ++accumulator.alignmentCount;
    }
}

__device__ glm::vec3 finishVelocity(const glm::vec3& selfPosition,
                                    const glm::vec3& oldVelocity,
                                    const RuleAccumulator& accumulator) {
    glm::vec3 result = oldVelocity;
    if (accumulator.cohesionCount > 0) {
        const glm::vec3 center = accumulator.cohesionSum /
                                 static_cast<float>(accumulator.cohesionCount);
        result += (center - selfPosition) * kRule1Scale;
    }
    result += accumulator.separation * kRule2Scale;
    if (accumulator.alignmentCount > 0) {
        // Assignment semantics deliberately do not subtract oldVelocity here.
        result += (accumulator.alignmentSum /
                   static_cast<float>(accumulator.alignmentCount)) * kRule3Scale;
    }

    const float speedSquared = result.x * result.x + result.y * result.y +
                               result.z * result.z;
    if (speedSquared > kMaximumSpeed * kMaximumSpeed) {
        result *= kMaximumSpeed * rsqrtf(speedSquared);
    }
    return result;
}

__global__ void kernUpdateVelocityNaive(int count, const glm::vec3* positions,
                                        const glm::vec3* oldVelocities,
                                        glm::vec3* newVelocities) {
    const int self = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (self >= count) {
        return;
    }

    const glm::vec3 selfPosition = positions[self];
    RuleAccumulator accumulator = makeAccumulator();
    for (int other = 0; other < count; ++other) {
        if (other == self) {
            continue;
        }
        accumulateNeighbor(selfPosition, positions[other], oldVelocities[other], accumulator);
    }
    newVelocities[self] = finishVelocity(selfPosition, oldVelocities[self], accumulator);
}

__global__ void kernUpdatePositions(int count, float dt, glm::vec3* positions,
                                    const glm::vec3* velocities) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= count) {
        return;
    }

    glm::vec3 position = positions[index] + velocities[index] * dt;
    position.x = position.x < -kSceneScale ? kSceneScale : position.x;
    position.y = position.y < -kSceneScale ? kSceneScale : position.y;
    position.z = position.z < -kSceneScale ? kSceneScale : position.z;
    position.x = position.x > kSceneScale ? -kSceneScale : position.x;
    position.y = position.y > kSceneScale ? -kSceneScale : position.y;
    position.z = position.z > kSceneScale ? -kSceneScale : position.z;
    positions[index] = position;
}

__global__ void kernComputeIndices(int count, int sideCount,
                                   glm::vec3 gridMinimum, float inverseCellWidth,
                                   float cellWidth,
                                   const glm::vec3* positions,
                                   int* particleArrayIndices,
                                   int* particleGridIndices) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= count) {
        return;
    }
    const int3 cell = positionToCell(positions[index], gridMinimum,
                                     inverseCellWidth, cellWidth, sideCount);
    particleArrayIndices[index] = index;
    particleGridIndices[index] = gridIndex3Dto1D(cell.x, cell.y, cell.z, sideCount);
}

__global__ void kernIdentifyCellRanges(int count, const int* sortedGridIndices,
                                       int* cellStarts, int* cellEnds) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= count) {
        return;
    }

    const int cell = sortedGridIndices[index];
    if (index == 0 || sortedGridIndices[index - 1] != cell) {
        cellStarts[cell] = index;
    }
    if (index == count - 1 || sortedGridIndices[index + 1] != cell) {
        cellEnds[cell] = index + 1; // exclusive
    }
}

__global__ void kernGatherCoherent(int count, const int* sortedParticleIndices,
                                   const glm::vec3* inputPositions,
                                   const glm::vec3* inputVelocities,
                                   const int* inputIds,
                                   glm::vec3* outputPositions,
                                   glm::vec3* outputVelocities,
                                   int* outputIds) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= count) {
        return;
    }
    const int source = sortedParticleIndices[index];
    outputPositions[index] = inputPositions[source];
    outputVelocities[index] = inputVelocities[source];
    outputIds[index] = inputIds[source];
}

__global__ void kernUpdateVelocityScattered(
    int count, int sideCount, glm::vec3 gridMinimum,
    float inverseCellWidth, float cellWidth, int boundedSearch,
    const int* cellStarts, const int* cellEnds,
    const int* sortedParticleIndices, const glm::vec3* positions,
    const glm::vec3* oldVelocities, glm::vec3* newVelocities) {
    const int self = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (self >= count) {
        return;
    }

    const glm::vec3 selfPosition = positions[self];
    const int3 selfCell = positionToCell(selfPosition, gridMinimum,
                                         inverseCellWidth, cellWidth, sideCount);
    const CellBounds bounds = boundedSearch
        ? boundedSearchBounds(selfPosition, gridMinimum, inverseCellWidth,
                              cellWidth, sideCount)
        : fixedSearchBounds(selfPosition, selfCell, gridMinimum, cellWidth, sideCount);

    RuleAccumulator accumulator = makeAccumulator();
    for (int z = bounds.minimum.z; z <= bounds.maximum.z; ++z) {
        for (int y = bounds.minimum.y; y <= bounds.maximum.y; ++y) {
            for (int x = bounds.minimum.x; x <= bounds.maximum.x; ++x) {
                if (boundedSearch &&
                    !cellMayIntersectNeighborhood(selfPosition, x, y, z, gridMinimum,
                                                  cellWidth, sideCount)) {
                    continue;
                }
                const int cell = gridIndex3Dto1D(x, y, z, sideCount);
                const int start = cellStarts[cell];
                if (start < 0) {
                    continue;
                }
                const int end = cellEnds[cell];
                for (int sorted = start; sorted < end; ++sorted) {
                    const int other = sortedParticleIndices[sorted];
                    if (other == self) {
                        continue;
                    }
                    accumulateNeighbor(selfPosition, positions[other],
                                       oldVelocities[other], accumulator);
                }
            }
        }
    }
    newVelocities[self] = finishVelocity(selfPosition, oldVelocities[self], accumulator);
}

__global__ void kernUpdateVelocityCoherent(
    int count, int sideCount, glm::vec3 gridMinimum,
    float inverseCellWidth, float cellWidth, int boundedSearch,
    const int* cellStarts, const int* cellEnds,
    const glm::vec3* positions, const glm::vec3* oldVelocities,
    glm::vec3* newVelocities) {
    const int self = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (self >= count) {
        return;
    }

    const glm::vec3 selfPosition = positions[self];
    const int3 selfCell = positionToCell(selfPosition, gridMinimum,
                                         inverseCellWidth, cellWidth, sideCount);
    const CellBounds bounds = boundedSearch
        ? boundedSearchBounds(selfPosition, gridMinimum, inverseCellWidth,
                              cellWidth, sideCount)
        : fixedSearchBounds(selfPosition, selfCell, gridMinimum, cellWidth, sideCount);

    RuleAccumulator accumulator = makeAccumulator();
    for (int z = bounds.minimum.z; z <= bounds.maximum.z; ++z) {
        for (int y = bounds.minimum.y; y <= bounds.maximum.y; ++y) {
            for (int x = bounds.minimum.x; x <= bounds.maximum.x; ++x) {
                if (boundedSearch &&
                    !cellMayIntersectNeighborhood(selfPosition, x, y, z, gridMinimum,
                                                  cellWidth, sideCount)) {
                    continue;
                }
                const int cell = gridIndex3Dto1D(x, y, z, sideCount);
                const int start = cellStarts[cell];
                if (start < 0) {
                    continue;
                }
                const int end = cellEnds[cell];
                for (int other = start; other < end; ++other) {
                    // Coherent global index is the particle identity for self exclusion.
                    if (other == self) {
                        continue;
                    }
                    accumulateNeighbor(selfPosition, positions[other],
                                       oldVelocities[other], accumulator);
                }
            }
        }
    }
    newVelocities[self] = finishVelocity(selfPosition, oldVelocities[self], accumulator);
}

__global__ void kernBuildTaskCounts(int cellCount, int tileSize,
                                    const int* cellStarts, const int* cellEnds,
                                    int* taskCounts) {
    const int cell = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (cell > cellCount) {
        return;
    }
    if (cell == cellCount) {
        taskCounts[cell] = 0; // scan sentinel
        return;
    }
    const int start = cellStarts[cell];
    const int occupancy = start < 0 ? 0 : cellEnds[cell] - start;
    taskCounts[cell] = occupancy == 0 ? 0 : 1 + (occupancy - 1) / tileSize;
}

__global__ void kernBuildTaskMap(int cellCount, int tileSize,
                                 const int* cellStarts, const int* taskCounts,
                                 const int* taskOffsets,
                                 int* taskCells, int* taskStarts) {
    const int cell = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (cell >= cellCount) {
        return;
    }
    const int count = taskCounts[cell];
    const int output = taskOffsets[cell];
    const int cellStart = cellStarts[cell];
    for (int task = 0; task < count; ++task) {
        taskCells[output + task] = cell;
        taskStarts[output + task] = cellStart + task * tileSize;
    }
}

// The launch bound keeps register allocation compatible with a 1024-thread
// block; smaller configured blocks use the same kernel without assumptions
// about warp multiples.
__global__ __launch_bounds__(1024, 1) void kernUpdateVelocityShared(
    int count, int sideCount, int cellCount,
    glm::vec3 gridMinimum, float inverseCellWidth, float cellWidth,
    int boundedSearch, const int* cellStarts, const int* cellEnds,
    const int* taskOffsets, const int* taskCells, const int* taskStarts,
    const glm::vec3* positions, const glm::vec3* oldVelocities,
    glm::vec3* newVelocities) {
    const int task = static_cast<int>(blockIdx.x);
    // offsets[cellCount] is written by the GPU scan. This condition is uniform
    // across the block, so returning here cannot strand another lane at a barrier.
    if (task >= taskOffsets[cellCount]) {
        return;
    }

    extern __shared__ unsigned char sharedBytes[];
    glm::vec3* sharedPositions = reinterpret_cast<glm::vec3*>(sharedBytes);
    glm::vec3* sharedVelocities = sharedPositions + blockDim.x;

    const int lane = static_cast<int>(threadIdx.x);
    const int sourceCell = taskCells[task];
    const int sourceStart = taskStarts[task];
    const int sourceEnd = cellEnds[sourceCell];
    const int self = sourceStart + lane;
    const bool active = self < sourceEnd && self < count;

    const int sideSquared = sideCount * sideCount;
    const int sourceZ = sourceCell / sideSquared;
    const int sourceRemainder = sourceCell - sourceZ * sideSquared;
    const int sourceY = sourceRemainder / sideCount;
    const int sourceX = sourceRemainder - sourceY * sideCount;

    glm::vec3 selfPosition(0.0f);
    glm::vec3 selfVelocity(0.0f);
    CellBounds targetBounds{};
    if (active) {
        selfPosition = positions[self];
        selfVelocity = oldVelocities[self];
        const int3 selfCell = make_int3(sourceX, sourceY, sourceZ);
        targetBounds = boundedSearch
            ? boundedSearchBounds(selfPosition, gridMinimum, inverseCellWidth,
                                  cellWidth, sideCount)
            : fixedSearchBounds(selfPosition, selfCell, gridMinimum,
                                cellWidth, sideCount);
    }
    RuleAccumulator accumulator = makeAccumulator();

    // Every target in this block belongs to sourceCell. Expanding that entire
    // source-cell AABB by radius gives a conservative, block-uniform union.
    // Per-target predicates below recover the exact fixed/bounded candidate set.
    const int reach = static_cast<int>(ceilf(kRule1Distance / cellWidth));
    const int minX = clampCell(sourceX - reach, sideCount);
    const int maxX = clampCell(sourceX + reach, sideCount);
    const int minY = clampCell(sourceY - reach, sideCount);
    const int maxY = clampCell(sourceY + reach, sideCount);
    const int minZ = clampCell(sourceZ - reach, sideCount);
    const int maxZ = clampCell(sourceZ + reach, sideCount);

    for (int z = minZ; z <= maxZ; ++z) {
        for (int y = minY; y <= maxY; ++y) {
            for (int x = minX; x <= maxX; ++x) {
                const int neighborCell = gridIndex3Dto1D(x, y, z, sideCount);
                const int neighborStart = cellStarts[neighborCell];
                if (neighborStart < 0) {
                    continue; // uniform: all lanes observe the same range
                }
                const int neighborEnd = cellEnds[neighborCell];

                bool targetUsesCell = active &&
                    x >= targetBounds.minimum.x && x <= targetBounds.maximum.x &&
                    y >= targetBounds.minimum.y && y <= targetBounds.maximum.y &&
                    z >= targetBounds.minimum.z && z <= targetBounds.maximum.z;
                if (targetUsesCell && boundedSearch) {
                    targetUsesCell = cellMayIntersectNeighborhood(
                        selfPosition, x, y, z, gridMinimum, cellWidth, sideCount);
                }

                for (int tile = neighborStart; tile < neighborEnd;
                     tile += static_cast<int>(blockDim.x)) {
                    const int other = tile + lane;
                    if (other < neighborEnd) {
                        sharedPositions[lane] = positions[other];
                        sharedVelocities[lane] = oldVelocities[other];
                    }
                    __syncthreads();

                    if (targetUsesCell) {
                        const int remaining = neighborEnd - tile;
                        const int tileCount = remaining < static_cast<int>(blockDim.x)
                            ? remaining
                            : static_cast<int>(blockDim.x);
                        for (int offset = 0; offset < tileCount; ++offset) {
                            const int otherIndex = tile + offset;
                            if (otherIndex == self) {
                                continue;
                            }
                            accumulateNeighbor(selfPosition, sharedPositions[offset],
                                               sharedVelocities[offset], accumulator);
                        }
                    }
                    // Required before any lane overwrites its shared tile element.
                    __syncthreads();
                }
            }
        }
    }

    if (active) {
        newVelocities[self] = finishVelocity(selfPosition, selfVelocity, accumulator);
    }
}

// Blocks whose size is a multiple of a CUDA warp run independent 32-target
// tasks in each warp. No state or synchronization crosses warp boundaries.
__global__ __launch_bounds__(1024, 1) void kernUpdateVelocitySharedWarpPacked(
    int count, int sideCount, int cellCount,
    glm::vec3 gridMinimum, float inverseCellWidth, float cellWidth,
    int boundedSearch, const int* cellStarts, const int* cellEnds,
    const int* taskOffsets, const int* taskCells, const int* taskStarts,
    const glm::vec3* positions, const glm::vec3* oldVelocities,
    glm::vec3* newVelocities) {
    const int warpInBlock = static_cast<int>(threadIdx.x) / kWarpTaskSize;
    const int lane = static_cast<int>(threadIdx.x) % kWarpTaskSize;
    const unsigned int warpsPerBlock = blockDim.x / kWarpTaskSize;
    const unsigned int taskIndex = blockIdx.x * warpsPerBlock +
                                   static_cast<unsigned int>(warpInBlock);
    const unsigned int actualTaskCount =
        static_cast<unsigned int>(taskOffsets[cellCount]);
    // The predicate is identical for all lanes in a warp. A tail warp may
    // therefore return without participating in any later warp barrier.
    if (taskIndex >= actualTaskCount) {
        return;
    }
    const unsigned int warpMask = kFullWarpMask;
    const int task = static_cast<int>(taskIndex);

    extern __shared__ unsigned char sharedBytes[];
    glm::vec3* sharedPositions = reinterpret_cast<glm::vec3*>(sharedBytes);
    glm::vec3* sharedVelocities = sharedPositions + blockDim.x;
    glm::vec3* warpPositions = sharedPositions + warpInBlock * kWarpTaskSize;
    glm::vec3* warpVelocities = sharedVelocities + warpInBlock * kWarpTaskSize;

    const int sourceCell = taskCells[task];
    const int sourceStart = taskStarts[task];
    const int sourceEnd = cellEnds[sourceCell];
    const int self = sourceStart + lane;
    const bool active = self < sourceEnd && self < count;

    const int sideSquared = sideCount * sideCount;
    const int sourceZ = sourceCell / sideSquared;
    const int sourceRemainder = sourceCell - sourceZ * sideSquared;
    const int sourceY = sourceRemainder / sideCount;
    const int sourceX = sourceRemainder - sourceY * sideCount;

    glm::vec3 selfPosition(0.0f);
    glm::vec3 selfVelocity(0.0f);
    CellBounds targetBounds{};
    if (active) {
        selfPosition = positions[self];
        selfVelocity = oldVelocities[self];
        const int3 selfCell = make_int3(sourceX, sourceY, sourceZ);
        targetBounds = boundedSearch
            ? boundedSearchBounds(selfPosition, gridMinimum, inverseCellWidth,
                                  cellWidth, sideCount)
            : fixedSearchBounds(selfPosition, selfCell, gridMinimum,
                                cellWidth, sideCount);
    }
    RuleAccumulator accumulator = makeAccumulator();

    // The source-cell union is uniform within this warp. Other warps can visit
    // different cells and tile counts because their shared slices are disjoint.
    const int reach = static_cast<int>(ceilf(kRule1Distance / cellWidth));
    const int minX = clampCell(sourceX - reach, sideCount);
    const int maxX = clampCell(sourceX + reach, sideCount);
    const int minY = clampCell(sourceY - reach, sideCount);
    const int maxY = clampCell(sourceY + reach, sideCount);
    const int minZ = clampCell(sourceZ - reach, sideCount);
    const int maxZ = clampCell(sourceZ + reach, sideCount);

    for (int z = minZ; z <= maxZ; ++z) {
        for (int y = minY; y <= maxY; ++y) {
            for (int x = minX; x <= maxX; ++x) {
                const int neighborCell = gridIndex3Dto1D(x, y, z, sideCount);
                const int neighborStart = cellStarts[neighborCell];
                if (neighborStart < 0) {
                    continue; // uniform within this task's warp
                }
                const int neighborEnd = cellEnds[neighborCell];

                bool targetUsesCell = active &&
                    x >= targetBounds.minimum.x && x <= targetBounds.maximum.x &&
                    y >= targetBounds.minimum.y && y <= targetBounds.maximum.y &&
                    z >= targetBounds.minimum.z && z <= targetBounds.maximum.z;
                if (targetUsesCell && boundedSearch) {
                    targetUsesCell = cellMayIntersectNeighborhood(
                        selfPosition, x, y, z, gridMinimum, cellWidth, sideCount);
                }
                if (!__any_sync(warpMask, targetUsesCell)) {
                    continue;
                }

                for (int tile = neighborStart; tile < neighborEnd;
                     tile += kWarpTaskSize) {
                    const int other = tile + lane;
                    if (other < neighborEnd) {
                        warpPositions[lane] = positions[other];
                        warpVelocities[lane] = oldVelocities[other];
                    }
                    // Inactive target lanes still load and participate in both
                    // barriers so every consumer observes a complete warp tile.
                    __syncwarp(warpMask);

                    if (targetUsesCell) {
                        const int remaining = neighborEnd - tile;
                        const int tileCount = remaining < kWarpTaskSize
                            ? remaining
                            : kWarpTaskSize;
                        // Expose a few independent loads while preserving sum order.
                        #pragma unroll 4
                        for (int offset = 0; offset < tileCount; ++offset) {
                            const int otherIndex = tile + offset;
                            if (otherIndex == self) {
                                continue;
                            }
                            accumulateNeighbor(selfPosition, warpPositions[offset],
                                               warpVelocities[offset], accumulator);
                        }
                    }
                    // All lanes finish reading before any lane reuses its slot.
                    __syncwarp(warpMask);
                }
            }
        }
    }

    if (active) {
        newVelocities[self] = finishVelocity(selfPosition, selfVelocity, accumulator);
    }
}

__global__ void kernCopyPositionsToVBO(int count, const glm::vec3* positions,
                                       float* vbo) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= count) {
        return;
    }
    constexpr float scale = -1.0f / kSceneScale;
    vbo[4 * index + 0] = positions[index].x * scale;
    vbo[4 * index + 1] = positions[index].y * scale;
    vbo[4 * index + 2] = positions[index].z * scale;
    vbo[4 * index + 3] = 1.0f;
}

__global__ void kernCopyVelocitiesToVBO(int count, const glm::vec3* velocities,
                                        float* vbo) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= count) {
        return;
    }
    vbo[4 * index + 0] = velocities[index].x + 0.3f;
    vbo[4 * index + 1] = velocities[index].y + 0.3f;
    vbo[4 * index + 2] = velocities[index].z + 0.3f;
    vbo[4 * index + 3] = 1.0f;
}

void requireInitialized(const char* operation) {
    if (!g_initialized) {
        throw std::logic_error(std::string(operation) +
                               " requires an initialized simulation");
    }
}

void startStepProfile() {
    g_lastTimings = Boids::StepTimings{};
    g_lastVelocityBlockCount = 0;
    g_profiledStages.fill(false);
    if (g_config.profile) {
        checkCuda(cudaEventRecord(g_events.totalStart), "recording total-start event");
    }
}

void beginStage(ProfileStage stage) {
    if (!g_config.profile) {
        return;
    }
    const int index = static_cast<int>(stage);
    checkCuda(cudaEventRecord(g_events.stageStart[index]),
              std::string("recording ") + stageName(stage) + "-start event");
    g_profiledStages[index] = true;
}

void endStage(ProfileStage stage) {
    if (!g_config.profile) {
        return;
    }
    checkCuda(cudaEventRecord(g_events.stageEnd[static_cast<int>(stage)]),
              std::string("recording ") + stageName(stage) + "-end event");
}

void finishStepProfile() {
    if (!g_config.profile) {
        return;
    }
    checkCuda(cudaEventRecord(g_events.totalEnd), "recording total-end event");
    // This is the single explicit step synchronization in profiling mode.
    checkCuda(cudaEventSynchronize(g_events.totalEnd), "waiting for profiled step");
    checkCuda(cudaEventElapsedTime(&g_lastTimings.totalMs,
                                   g_events.totalStart, g_events.totalEnd),
              "reading total step timing");

    auto read = [](ProfileStage stage, float& destination) {
        const int index = static_cast<int>(stage);
        if (!g_profiledStages[index]) {
            destination = 0.0f;
            return;
        }
        checkCuda(cudaEventElapsedTime(&destination,
                                       g_events.stageStart[index],
                                       g_events.stageEnd[index]),
                  std::string("reading ") + stageName(stage) + " timing");
    };
    read(ProfileStage::Keys, g_lastTimings.keysMs);
    read(ProfileStage::Sort, g_lastTimings.sortMs);
    read(ProfileStage::Ranges, g_lastTimings.rangesMs);
    read(ProfileStage::Gather, g_lastTimings.gatherMs);
    read(ProfileStage::Tasks, g_lastTimings.tasksMs);
    read(ProfileStage::Velocity, g_lastTimings.velocityMs);
    read(ProfileStage::Integrate, g_lastTimings.integrateMs);
}

void sortParticlesByCell() {
    try {
        thrust::device_ptr<int> keys(g_particleGridIndices);
        thrust::device_ptr<int> values(g_particleArrayIndices);
        thrust::sort_by_key(thrust::device, keys, keys + g_numObjects, values);
    } catch (const std::exception& error) {
        throw std::runtime_error(std::string("sorting grid keys failed: ") + error.what());
    }
}

void scanTaskCounts() {
    try {
        thrust::device_ptr<int> counts(g_taskCounts);
        thrust::device_ptr<int> offsets(g_taskOffsets);
        thrust::exclusive_scan(thrust::device, counts,
                               counts + static_cast<std::ptrdiff_t>(g_grid.cellCount + 1),
                               offsets);
    } catch (const std::exception& error) {
        throw std::runtime_error(std::string("scanning shared task counts failed: ") +
                                 error.what());
    }
}

void buildGrid() {
    const unsigned int particleBlocks =
        blocksFor(static_cast<std::size_t>(g_numObjects), g_config.blockSize);

    beginStage(ProfileStage::Keys);
    kernComputeIndices<<<particleBlocks, g_config.blockSize>>>(
        g_numObjects, g_grid.sideCount, g_grid.minimum, g_grid.inverseCellWidth,
        g_grid.cellWidth,
        g_positions, g_particleArrayIndices, g_particleGridIndices);
    checkKernelLaunch("kernComputeIndices");
    endStage(ProfileStage::Keys);

    beginStage(ProfileStage::Sort);
    sortParticlesByCell();
    endStage(ProfileStage::Sort);

    beginStage(ProfileStage::Ranges);
    checkCuda(cudaMemset(g_gridCellStarts, 0xff,
                         static_cast<std::size_t>(g_grid.cellCount) * sizeof(int)),
              "resetting grid cell starts");
    checkCuda(cudaMemset(g_gridCellEnds, 0xff,
                         static_cast<std::size_t>(g_grid.cellCount) * sizeof(int)),
              "resetting grid cell ends");
    kernIdentifyCellRanges<<<particleBlocks, g_config.blockSize>>>(
        g_numObjects, g_particleGridIndices, g_gridCellStarts, g_gridCellEnds);
    checkKernelLaunch("kernIdentifyCellRanges");
    endStage(ProfileStage::Ranges);
}

void gatherCoherentState() {
    const unsigned int blocks =
        blocksFor(static_cast<std::size_t>(g_numObjects), g_config.blockSize);
    kernGatherCoherent<<<blocks, g_config.blockSize>>>(
        g_numObjects, g_particleArrayIndices,
        g_positions, g_velocityCurrent, g_ids,
        g_positionScratch, g_velocityScratch, g_idScratch);
    checkKernelLaunch("kernGatherCoherent");
}

void buildSharedTasks() {
    const int tileSize = sharedTaskTileSize(g_config.blockSize);
    const unsigned int blocks =
        blocksFor(static_cast<std::size_t>(g_grid.cellCount + 1), g_config.blockSize);
    kernBuildTaskCounts<<<blocks, g_config.blockSize>>>(
        g_grid.cellCount, tileSize, g_gridCellStarts, g_gridCellEnds,
        g_taskCounts);
    checkKernelLaunch("kernBuildTaskCounts");

    scanTaskCounts();

    const unsigned int cellBlocks =
        blocksFor(static_cast<std::size_t>(g_grid.cellCount), g_config.blockSize);
    kernBuildTaskMap<<<cellBlocks, g_config.blockSize>>>(
        g_grid.cellCount, tileSize, g_gridCellStarts,
        g_taskCounts, g_taskOffsets, g_taskCells, g_taskStarts);
    checkKernelLaunch("kernBuildTaskMap");
}

template <typename T>
class LocalDeviceBuffer {
public:
    explicit LocalDeviceBuffer(std::size_t count, const char* name) : count_(count) {
        allocateDevice(pointer_, count, name);
    }

    ~LocalDeviceBuffer() {
        if (pointer_ != nullptr) {
            cudaFree(pointer_);
        }
    }

    LocalDeviceBuffer(const LocalDeviceBuffer&) = delete;
    LocalDeviceBuffer& operator=(const LocalDeviceBuffer&) = delete;

    T* get() { return pointer_; }
    const T* get() const { return pointer_; }
    std::size_t size() const { return count_; }

private:
    T* pointer_ = nullptr;
    std::size_t count_ = 0;
};

void requireUnit(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(std::string("Boids::unitTest: ") + message);
    }
}

} // namespace

void Boids::initSimulation(int objectCount, const SimulationConfig& config) {
    // Validate before releasing a working simulation whenever possible.
    cudaDeviceProp properties{};
    const GridSpec grid = validateConfiguration(objectCount, config, properties);
    int taskCapacity = 0;
    const std::size_t requestedBytes =
        estimateAllocationBytes(objectCount, grid, config.blockSize, taskCapacity);
    const unsigned int sharedVelocityBlocks = blocksFor(
        static_cast<std::size_t>(taskCapacity),
        sharedTasksPerVelocityBlock(config.blockSize));
    if (sharedVelocityBlocks > static_cast<unsigned int>(properties.maxGridSize[0])) {
        throw std::invalid_argument(
            "shared task capacity exceeds the device's x-grid limit");
    }

    if (g_initialized || g_positions != nullptr || g_events.created) {
        endSimulation();
    }
    verifyAvailableMemory(requestedBytes);

    g_numObjects = objectCount;
    g_config = config;
    g_grid = grid;
    g_taskCapacity = taskCapacity;
    g_lastTimings = StepTimings{};
    g_lastVelocityBlockCount = 0;

    try {
        if (config.profile) {
            createEvents();
        }

        if (objectCount > 0) {
            const std::size_t n = static_cast<std::size_t>(objectCount);
            const std::size_t cells = static_cast<std::size_t>(grid.cellCount);
            allocateDevice(g_positions, n, "positions");
            allocateDevice(g_positionScratch, n, "position scratch");
            allocateDevice(g_velocityCurrent, n, "current velocities");
            allocateDevice(g_velocityScratch, n, "velocity scratch");
            allocateDevice(g_ids, n, "particle IDs");
            allocateDevice(g_idScratch, n, "particle ID scratch");
            allocateDevice(g_particleArrayIndices, n, "particle array indices");
            allocateDevice(g_particleGridIndices, n, "particle grid indices");
            allocateDevice(g_gridCellStarts, cells, "grid cell starts");
            allocateDevice(g_gridCellEnds, cells, "grid cell ends");
            allocateDevice(g_taskCounts, cells + 1, "task counts");
            allocateDevice(g_taskOffsets, cells + 1, "task offsets");
            allocateDevice(g_taskCells, static_cast<std::size_t>(taskCapacity),
                           "task cells");
            allocateDevice(g_taskStarts, static_cast<std::size_t>(taskCapacity),
                           "task starts");

            const unsigned int blocks = blocksFor(n, config.blockSize);
            kernInitializeParticles<<<blocks, config.blockSize>>>(
                objectCount, config.seed, g_positions, g_ids);
            checkKernelLaunch("kernInitializeParticles");

            checkCuda(cudaMemcpy(g_positionScratch, g_positions,
                                 n * sizeof(glm::vec3), cudaMemcpyDeviceToDevice),
                      "initializing position scratch");
            checkCuda(cudaMemset(g_velocityCurrent, 0, n * sizeof(glm::vec3)),
                      "zeroing current velocities");
            checkCuda(cudaMemset(g_velocityScratch, 0, n * sizeof(glm::vec3)),
                      "zeroing velocity scratch");
            checkCuda(cudaMemcpy(g_idScratch, g_ids, n * sizeof(int),
                                 cudaMemcpyDeviceToDevice),
                      "initializing particle ID scratch");
            checkCuda(cudaMemset(g_particleArrayIndices, 0, n * sizeof(int)),
                      "initializing particle array indices");
            checkCuda(cudaMemset(g_particleGridIndices, 0, n * sizeof(int)),
                      "initializing particle grid indices");
            checkCuda(cudaMemset(g_gridCellStarts, 0xff, cells * sizeof(int)),
                      "initializing grid cell starts");
            checkCuda(cudaMemset(g_gridCellEnds, 0xff, cells * sizeof(int)),
                      "initializing grid cell ends");
            checkCuda(cudaMemset(g_taskCounts, 0, (cells + 1) * sizeof(int)),
                      "initializing task counts");
            checkCuda(cudaMemset(g_taskOffsets, 0, (cells + 1) * sizeof(int)),
                      "initializing task offsets");
            if (taskCapacity > 0) {
                checkCuda(cudaMemset(g_taskCells, 0,
                                     static_cast<std::size_t>(taskCapacity) * sizeof(int)),
                          "initializing task cells");
                checkCuda(cudaMemset(g_taskStarts, 0,
                                     static_cast<std::size_t>(taskCapacity) * sizeof(int)),
                          "initializing task starts");
            }

            checkCuda(cudaDeviceSynchronize(), "initializing simulation state");
        }
        g_initialized = true;
    } catch (...) {
        cudaError_t ignored = cudaSuccess;
        releaseAllNoThrow(ignored);
        throw;
    }
}

void Boids::stepSimulation(Implementation implementation, float dt) {
    requireInitialized("stepSimulation");
    if (!std::isfinite(dt)) {
        throw std::invalid_argument("stepSimulation requires a finite dt");
    }
    if (implementation != Implementation::Naive &&
        implementation != Implementation::Scattered &&
        implementation != Implementation::Coherent &&
        implementation != Implementation::Shared) {
        throw std::invalid_argument("stepSimulation received an invalid Implementation");
    }

    startStepProfile();
    if (g_numObjects == 0) {
        finishStepProfile();
        return;
    }

    const unsigned int blocks =
        blocksFor(static_cast<std::size_t>(g_numObjects), g_config.blockSize);
    const int bounded = g_config.search == SearchMethod::Bounded ? 1 : 0;

    if (implementation == Implementation::Naive) {
        beginStage(ProfileStage::Velocity);
        kernUpdateVelocityNaive<<<blocks, g_config.blockSize>>>(
            g_numObjects, g_positions, g_velocityCurrent, g_velocityScratch);
        checkKernelLaunch("kernUpdateVelocityNaive");
        g_lastVelocityBlockCount = static_cast<int>(blocks);
        endStage(ProfileStage::Velocity);

        beginStage(ProfileStage::Integrate);
        kernUpdatePositions<<<blocks, g_config.blockSize>>>(
            g_numObjects, dt, g_positions, g_velocityScratch);
        checkKernelLaunch("kernUpdatePositions");
        endStage(ProfileStage::Integrate);

        std::swap(g_velocityCurrent, g_velocityScratch);
        finishStepProfile();
        return;
    }

    buildGrid();

    if (implementation == Implementation::Scattered) {
        beginStage(ProfileStage::Velocity);
        kernUpdateVelocityScattered<<<blocks, g_config.blockSize>>>(
            g_numObjects, g_grid.sideCount, g_grid.minimum,
            g_grid.inverseCellWidth, g_grid.cellWidth, bounded,
            g_gridCellStarts, g_gridCellEnds, g_particleArrayIndices,
            g_positions, g_velocityCurrent, g_velocityScratch);
        checkKernelLaunch("kernUpdateVelocityScattered");
        g_lastVelocityBlockCount = static_cast<int>(blocks);
        endStage(ProfileStage::Velocity);

        beginStage(ProfileStage::Integrate);
        kernUpdatePositions<<<blocks, g_config.blockSize>>>(
            g_numObjects, dt, g_positions, g_velocityScratch);
        checkKernelLaunch("kernUpdatePositions");
        endStage(ProfileStage::Integrate);

        std::swap(g_velocityCurrent, g_velocityScratch);
        finishStepProfile();
        return;
    }

    beginStage(ProfileStage::Gather);
    gatherCoherentState();
    endStage(ProfileStage::Gather);

    if (implementation == Implementation::Shared) {
        beginStage(ProfileStage::Tasks);
        buildSharedTasks();
        endStage(ProfileStage::Tasks);
    }

    beginStage(ProfileStage::Velocity);
    if (implementation == Implementation::Coherent) {
        kernUpdateVelocityCoherent<<<blocks, g_config.blockSize>>>(
            g_numObjects, g_grid.sideCount, g_grid.minimum,
            g_grid.inverseCellWidth, g_grid.cellWidth, bounded,
            g_gridCellStarts, g_gridCellEnds,
            g_positionScratch, g_velocityScratch, g_velocityCurrent);
        checkKernelLaunch("kernUpdateVelocityCoherent");
        g_lastVelocityBlockCount = static_cast<int>(blocks);
    } else {
        const std::size_t sharedBytes =
            static_cast<std::size_t>(g_config.blockSize) * 2 * sizeof(glm::vec3);
        const unsigned int velocityBlocks = blocksFor(
            static_cast<std::size_t>(g_taskCapacity),
            sharedTasksPerVelocityBlock(g_config.blockSize));
        if (usesWarpPackedSharedKernel(g_config.blockSize)) {
            kernUpdateVelocitySharedWarpPacked
                <<<velocityBlocks, g_config.blockSize, sharedBytes>>>(
                    g_numObjects, g_grid.sideCount, g_grid.cellCount,
                    g_grid.minimum, g_grid.inverseCellWidth, g_grid.cellWidth, bounded,
                    g_gridCellStarts, g_gridCellEnds, g_taskOffsets,
                    g_taskCells, g_taskStarts, g_positionScratch,
                    g_velocityScratch, g_velocityCurrent);
            checkKernelLaunch("kernUpdateVelocitySharedWarpPacked");
        } else {
            kernUpdateVelocityShared<<<velocityBlocks, g_config.blockSize, sharedBytes>>>(
                g_numObjects, g_grid.sideCount, g_grid.cellCount,
                g_grid.minimum, g_grid.inverseCellWidth, g_grid.cellWidth, bounded,
                g_gridCellStarts, g_gridCellEnds, g_taskOffsets,
                g_taskCells, g_taskStarts, g_positionScratch,
                g_velocityScratch, g_velocityCurrent);
            checkKernelLaunch("kernUpdateVelocityShared");
        }
        g_lastVelocityBlockCount = static_cast<int>(velocityBlocks);
    }
    endStage(ProfileStage::Velocity);

    beginStage(ProfileStage::Integrate);
    kernUpdatePositions<<<blocks, g_config.blockSize>>>(
        g_numObjects, dt, g_positionScratch, g_velocityCurrent);
    checkKernelLaunch("kernUpdatePositions");
    endStage(ProfileStage::Integrate);

    // The gathered/integrated positions and gathered IDs are now current.
    // velocityCurrent was written directly in the same coherent order.
    std::swap(g_positions, g_positionScratch);
    std::swap(g_ids, g_idScratch);
    finishStepProfile();
}

Boids::StepTimings Boids::lastStepTimings() {
    return g_lastTimings;
}

int Boids::lastVelocityBlockCount() {
    return g_lastVelocityBlockCount;
}

void Boids::setSimulationState(const std::vector<glm::vec3>& positions,
                               const std::vector<glm::vec3>& velocities) {
    requireInitialized("setSimulationState");
    if (positions.size() != velocities.size() ||
        positions.size() != static_cast<std::size_t>(g_numObjects)) {
        std::ostringstream message;
        message << "setSimulationState requires exactly " << g_numObjects
                << " positions and velocities of equal length";
        throw std::invalid_argument(message.str());
    }
    for (std::size_t i = 0; i < positions.size(); ++i) {
        if (!isFiniteVec3(positions[i]) || !isFiniteVec3(velocities[i])) {
            std::ostringstream message;
            message << "setSimulationState received a non-finite value at index " << i;
            throw std::invalid_argument(message.str());
        }
    }

    g_lastTimings = StepTimings{};
    if (g_numObjects == 0) {
        return;
    }

    const std::size_t count = static_cast<std::size_t>(g_numObjects);
    checkCuda(cudaMemcpy(g_positions, positions.data(), count * sizeof(glm::vec3),
                         cudaMemcpyHostToDevice),
              "copying positions into the simulation");
    checkCuda(cudaMemcpy(g_positionScratch, positions.data(), count * sizeof(glm::vec3),
                         cudaMemcpyHostToDevice),
              "initializing position scratch from supplied state");
    checkCuda(cudaMemcpy(g_velocityCurrent, velocities.data(), count * sizeof(glm::vec3),
                         cudaMemcpyHostToDevice),
              "copying velocities into the simulation");
    checkCuda(cudaMemcpy(g_velocityScratch, velocities.data(), count * sizeof(glm::vec3),
                         cudaMemcpyHostToDevice),
              "initializing velocity scratch from supplied state");

    const unsigned int blocks = blocksFor(count, g_config.blockSize);
    kernInitializeIds<<<blocks, g_config.blockSize>>>(g_numObjects, g_ids);
    checkKernelLaunch("kernInitializeIds");
    checkCuda(cudaMemcpy(g_idScratch, g_ids, count * sizeof(int),
                         cudaMemcpyDeviceToDevice),
              "initializing particle ID scratch from supplied state");
    checkCuda(cudaDeviceSynchronize(), "setting simulation state");
}

void Boids::getSimulationState(std::vector<glm::vec3>& positions,
                               std::vector<glm::vec3>& velocities,
                               std::vector<int>& ids) {
    requireInitialized("getSimulationState");
    positions.resize(static_cast<std::size_t>(g_numObjects));
    velocities.resize(static_cast<std::size_t>(g_numObjects));
    ids.resize(static_cast<std::size_t>(g_numObjects));
    if (g_numObjects == 0) {
        return;
    }

    const std::size_t count = static_cast<std::size_t>(g_numObjects);
    checkCuda(cudaMemcpy(positions.data(), g_positions, count * sizeof(glm::vec3),
                         cudaMemcpyDeviceToHost),
              "copying positions from the simulation");
    checkCuda(cudaMemcpy(velocities.data(), g_velocityCurrent,
                         count * sizeof(glm::vec3), cudaMemcpyDeviceToHost),
              "copying velocities from the simulation");
    checkCuda(cudaMemcpy(ids.data(), g_ids, count * sizeof(int),
                         cudaMemcpyDeviceToHost),
              "copying particle IDs from the simulation");
}

void Boids::endSimulation() {
    cudaError_t firstError = cudaSuccess;
    releaseAllNoThrow(firstError);
    if (firstError != cudaSuccess) {
        throwCudaError(firstError, "releasing simulation resources");
    }
}

void Boids::stepSimulationNaive(float dt) {
    stepSimulation(Implementation::Naive, dt);
}

void Boids::stepSimulationScatteredGrid(float dt) {
    stepSimulation(Implementation::Scattered, dt);
}

void Boids::stepSimulationCoherentGrid(float dt) {
    stepSimulation(Implementation::Coherent, dt);
}

void Boids::stepSimulationSharedGrid(float dt) {
    stepSimulation(Implementation::Shared, dt);
}

void Boids::copyBoidsToVBO(float* vbodptrPositions, float* vbodptrVelocities) {
    requireInitialized("copyBoidsToVBO");
    if (g_numObjects == 0) {
        return;
    }
    if (vbodptrPositions == nullptr || vbodptrVelocities == nullptr) {
        throw std::invalid_argument("copyBoidsToVBO requires non-null device pointers");
    }

    const unsigned int blocks =
        blocksFor(static_cast<std::size_t>(g_numObjects), g_config.blockSize);
    kernCopyPositionsToVBO<<<blocks, g_config.blockSize>>>(
        g_numObjects, g_positions, vbodptrPositions);
    checkKernelLaunch("kernCopyPositionsToVBO");
    kernCopyVelocitiesToVBO<<<blocks, g_config.blockSize>>>(
        g_numObjects, g_velocityCurrent, vbodptrVelocities);
    checkKernelLaunch("kernCopyVelocitiesToVBO");
    // Rendering already establishes the CUDA/GL ordering. Do not force a
    // full-device synchronization here.
}

void Boids::unitTest() {
    // These buffers are intentionally local: the viewer calls unitTest while a
    // simulation is active, and the active state/timing data must be preserved.
    constexpr int count = 4;
    constexpr int sideCount = 4;
    constexpr int cellCount = sideCount * sideCount * sideCount;
    constexpr int testBlockSize = 4;
    const glm::vec3 minimum(-10.0f);
    constexpr float width = 5.0f;
    constexpr float inverseWidth = 0.2f;

    const std::vector<glm::vec3> hostPositions{
        glm::vec3(9.0f, 9.0f, 9.0f),   // key 63
        glm::vec3(-9.0f, -9.0f, -9.0f), // key 0
        glm::vec3(-9.0f, -4.0f, -9.0f), // key 4
        glm::vec3(-4.0f, -9.0f, -9.0f)  // key 1
    };
    const std::vector<glm::vec3> hostVelocities{
        glm::vec3(10.0f, 0.0f, 0.0f),
        glm::vec3(11.0f, 0.0f, 0.0f),
        glm::vec3(12.0f, 0.0f, 0.0f),
        glm::vec3(13.0f, 0.0f, 0.0f)
    };
    const std::vector<int> hostIds{100, 101, 102, 103};

    LocalDeviceBuffer<glm::vec3> positions(count, "unit-test positions");
    LocalDeviceBuffer<glm::vec3> velocities(count, "unit-test velocities");
    LocalDeviceBuffer<int> ids(count, "unit-test IDs");
    LocalDeviceBuffer<int> arrayIndices(count, "unit-test array indices");
    LocalDeviceBuffer<int> gridIndices(count, "unit-test grid indices");
    LocalDeviceBuffer<int> starts(cellCount, "unit-test cell starts");
    LocalDeviceBuffer<int> ends(cellCount, "unit-test cell ends");
    LocalDeviceBuffer<glm::vec3> gatheredPositions(count,
                                                   "unit-test gathered positions");
    LocalDeviceBuffer<glm::vec3> gatheredVelocities(count,
                                                    "unit-test gathered velocities");
    LocalDeviceBuffer<int> gatheredIds(count, "unit-test gathered IDs");

    checkCuda(cudaMemcpy(positions.get(), hostPositions.data(),
                         count * sizeof(glm::vec3), cudaMemcpyHostToDevice),
              "copying unit-test positions");
    checkCuda(cudaMemcpy(velocities.get(), hostVelocities.data(),
                         count * sizeof(glm::vec3), cudaMemcpyHostToDevice),
              "copying unit-test velocities");
    checkCuda(cudaMemcpy(ids.get(), hostIds.data(), count * sizeof(int),
                         cudaMemcpyHostToDevice),
              "copying unit-test IDs");

    kernComputeIndices<<<1, testBlockSize>>>(
        count, sideCount, minimum, inverseWidth, width, positions.get(),
        arrayIndices.get(), gridIndices.get());
    checkKernelLaunch("unit-test kernComputeIndices");

    std::vector<int> actualKeys(count);
    std::vector<int> actualIndices(count);
    checkCuda(cudaMemcpy(actualKeys.data(), gridIndices.get(), count * sizeof(int),
                         cudaMemcpyDeviceToHost),
              "reading unit-test keys");
    checkCuda(cudaMemcpy(actualIndices.data(), arrayIndices.get(), count * sizeof(int),
                         cudaMemcpyDeviceToHost),
              "reading unit-test array indices");
    requireUnit(actualKeys == std::vector<int>({63, 0, 4, 1}),
                "grid keys or x-innermost mapping are incorrect");
    requireUnit(actualIndices == std::vector<int>({0, 1, 2, 3}),
                "particle array indices were not initialized");

    thrust::device_ptr<int> keyPointer(gridIndices.get());
    thrust::device_ptr<int> valuePointer(arrayIndices.get());
    thrust::sort_by_key(thrust::device, keyPointer, keyPointer + count, valuePointer);
    checkCuda(cudaMemset(starts.get(), 0xff, cellCount * sizeof(int)),
              "resetting unit-test starts");
    checkCuda(cudaMemset(ends.get(), 0xff, cellCount * sizeof(int)),
              "resetting unit-test ends");
    kernIdentifyCellRanges<<<1, testBlockSize>>>(
        count, gridIndices.get(), starts.get(), ends.get());
    checkKernelLaunch("unit-test kernIdentifyCellRanges");

    std::vector<int> hostStarts(cellCount);
    std::vector<int> hostEnds(cellCount);
    checkCuda(cudaMemcpy(hostStarts.data(), starts.get(), cellCount * sizeof(int),
                         cudaMemcpyDeviceToHost),
              "reading unit-test starts");
    checkCuda(cudaMemcpy(hostEnds.data(), ends.get(), cellCount * sizeof(int),
                         cudaMemcpyDeviceToHost),
              "reading unit-test ends");
    requireUnit(hostStarts[0] == 0 && hostEnds[0] == 1 &&
                    hostStarts[1] == 1 && hostEnds[1] == 2 &&
                    hostStarts[4] == 2 && hostEnds[4] == 3 &&
                    hostStarts[63] == 3 && hostEnds[63] == 4,
                "cell ranges are not exclusive or do not match sorted keys");
    requireUnit(hostStarts[2] == -1 && hostEnds[2] == -1,
                "empty grid cell was not left at -1");

    kernGatherCoherent<<<1, testBlockSize>>>(
        count, arrayIndices.get(), positions.get(), velocities.get(), ids.get(),
        gatheredPositions.get(), gatheredVelocities.get(), gatheredIds.get());
    checkKernelLaunch("unit-test kernGatherCoherent");
    std::vector<int> actualGatheredIds(count);
    std::vector<glm::vec3> actualGatheredVelocities(count);
    checkCuda(cudaMemcpy(actualGatheredIds.data(), gatheredIds.get(), count * sizeof(int),
                         cudaMemcpyDeviceToHost),
              "reading unit-test gathered IDs");
    checkCuda(cudaMemcpy(actualGatheredVelocities.data(), gatheredVelocities.get(),
                         count * sizeof(glm::vec3), cudaMemcpyDeviceToHost),
              "reading unit-test gathered velocities");
    requireUnit(actualGatheredIds == std::vector<int>({101, 103, 102, 100}),
                "coherent gather did not preserve sorted IDs");
    requireUnit(actualGatheredVelocities[0].x == 11.0f &&
                    actualGatheredVelocities[1].x == 13.0f &&
                    actualGatheredVelocities[2].x == 12.0f &&
                    actualGatheredVelocities[3].x == 10.0f,
                "coherent gather did not reorder velocities consistently");

    // A separate synthetic four-cell schedule checks empty cells, an occupancy
    // greater than a block, the scan sentinel, and a partial final target tile.
    constexpr int taskCellCount = 4;
    const std::vector<int> taskStartsInput{0, -1, 3, -1};
    const std::vector<int> taskEndsInput{3, -1, 8, -1};
    LocalDeviceBuffer<int> scheduleStarts(taskCellCount, "unit-test schedule starts");
    LocalDeviceBuffer<int> scheduleEnds(taskCellCount, "unit-test schedule ends");
    LocalDeviceBuffer<int> taskCounts(taskCellCount + 1, "unit-test task counts");
    LocalDeviceBuffer<int> taskOffsets(taskCellCount + 1, "unit-test task offsets");
    LocalDeviceBuffer<int> taskCells(3, "unit-test task cells");
    LocalDeviceBuffer<int> taskStarts(3, "unit-test task starts");
    checkCuda(cudaMemcpy(scheduleStarts.get(), taskStartsInput.data(),
                         taskCellCount * sizeof(int), cudaMemcpyHostToDevice),
              "copying unit-test schedule starts");
    checkCuda(cudaMemcpy(scheduleEnds.get(), taskEndsInput.data(),
                         taskCellCount * sizeof(int), cudaMemcpyHostToDevice),
              "copying unit-test schedule ends");
    kernBuildTaskCounts<<<1, 8>>>(taskCellCount, testBlockSize,
                                  scheduleStarts.get(), scheduleEnds.get(),
                                  taskCounts.get());
    checkKernelLaunch("unit-test kernBuildTaskCounts");
    thrust::device_ptr<int> countsPointer(taskCounts.get());
    thrust::device_ptr<int> offsetsPointer(taskOffsets.get());
    thrust::exclusive_scan(thrust::device, countsPointer,
                           countsPointer + taskCellCount + 1, offsetsPointer);
    kernBuildTaskMap<<<1, 8>>>(taskCellCount, testBlockSize,
                               scheduleStarts.get(), taskCounts.get(),
                               taskOffsets.get(), taskCells.get(), taskStarts.get());
    checkKernelLaunch("unit-test kernBuildTaskMap");

    std::vector<int> actualOffsets(taskCellCount + 1);
    std::vector<int> actualTaskCells(3);
    std::vector<int> actualTaskStarts(3);
    checkCuda(cudaMemcpy(actualOffsets.data(), taskOffsets.get(),
                         (taskCellCount + 1) * sizeof(int), cudaMemcpyDeviceToHost),
              "reading unit-test task offsets");
    checkCuda(cudaMemcpy(actualTaskCells.data(), taskCells.get(), 3 * sizeof(int),
                         cudaMemcpyDeviceToHost),
              "reading unit-test task cells");
    checkCuda(cudaMemcpy(actualTaskStarts.data(), taskStarts.get(), 3 * sizeof(int),
                         cudaMemcpyDeviceToHost),
              "reading unit-test task starts");
    requireUnit(actualOffsets == std::vector<int>({0, 1, 1, 3, 3}),
                "task exclusive scan or sentinel is incorrect");
    requireUnit(actualTaskCells == std::vector<int>({0, 2, 2}),
                "task-to-cell mapping is incorrect");
    requireUnit(actualTaskStarts == std::vector<int>({0, 3, 7}),
                "task target-tile starts are incorrect");

    std::cout << "Boids GPU grid-stage unit tests passed" << std::endl;
}
