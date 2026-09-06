#define GLM_FORCE_CUDA
#include <cuda.h>
#include <cuda_runtime.h>
#include "kernel.h"
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/random.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

// Device-debug instrumentation needs an explicit register budget for 1024-thread
// launches. Keep the Release allocator unconstrained for measured performance.
#ifdef __CUDACC_DEBUG__
#define BOIDS_LAUNCH_BOUNDS __launch_bounds__(1024)
#else
#define BOIDS_LAUNCH_BOUNDS
#endif

namespace {
#define radius 5.f
#define separationRadius 3.f
#define sceneScale 100.f
int count = 0, blockSize = 128, side, cells;
float width, inverseWidth, widthMultiplier = 2.f, initialExtent = 100.f;
int sharedBlocks = 1;
glm::vec3 minimum;
glm::vec3 *positions = nullptr, *velocities = nullptr, *nextVelocities = nullptr;
glm::vec3 *sortedPositions = nullptr, *sortedVelocities = nullptr;
int *indices = nullptr, *keys = nullptr, *starts = nullptr, *ends = nullptr;
int *ids = nullptr, *sortedIds = nullptr;
int *taskStarts = nullptr, *taskEnds = nullptr, *taskCounters = nullptr;
void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}
int blocks(int n) { return (n + blockSize - 1) / blockSize; }
template<class T> void allocate(T*& pointer, int n) { check(cudaMalloc(reinterpret_cast<void**>(&pointer), sizeof(T) * n)); }
__host__ __device__ unsigned hashValue(unsigned a) {
    a = (a + 0x7ed55d16) + (a << 12); a = (a ^ 0xc761c23c) ^ (a >> 19);
    a = (a + 0x165667b1) + (a << 5); a = (a + 0xd3a2646c) ^ (a << 9);
    a = (a + 0xfd7046c5) + (a << 3); return (a ^ 0xb55a4f09) ^ (a >> 16);
}
__global__ void initialize(int n, float extent, glm::vec3* p, glm::vec3* v, int* identity) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    thrust::default_random_engine rng(hashValue(i));
    thrust::uniform_real_distribution<float> random(-1.f, 1.f);
    float x = random(rng), y = random(rng), z = random(rng);
    p[i] = extent * glm::vec3(x, y, z);
    v[i] = glm::vec3(0.f);
    identity[i] = i;
}
struct Neighbors {
    glm::vec3 center, separation, velocity;
    int cohesionCount, alignmentCount;
    __device__ Neighbors() : center(0.f), separation(0.f), velocity(0.f), cohesionCount(0), alignmentCount(0) {}
    __device__ void add(glm::vec3 self, glm::vec3 other, glm::vec3 otherVelocity) {
        glm::vec3 delta = other - self;
        float d2 = glm::dot(delta, delta);
        if (d2 < radius * radius) { center += other; ++cohesionCount; velocity += otherVelocity; ++alignmentCount; }
        if (d2 < separationRadius * separationRadius) separation -= delta;
    }
    __device__ glm::vec3 result(glm::vec3 p, glm::vec3 v) {
        if (cohesionCount) v += (center / float(cohesionCount) - p) * 0.01f;
        v += separation * 0.1f;
        // Match the assignment's alignment rule: no subtraction of own velocity.
        if (alignmentCount) v += velocity / float(alignmentCount) * 0.1f;
        float speed2 = glm::dot(v, v);
        return speed2 > 1.f ? v / sqrtf(speed2) : v;
    }
};
__global__ void naive(int n, const glm::vec3* p, const glm::vec3* v, glm::vec3* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Neighbors neighbors;
    for (int j = 0; j < n; ++j) if (i != j) neighbors.add(p[i], p[j], v[j]);
    out[i] = neighbors.result(p[i], v[i]);
}
__global__ void updatePositions(int n, float dt, glm::vec3* p, const glm::vec3* v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    glm::vec3 q = p[i] + dt * v[i];
    // Preserve the starter's wrapping semantics; neighbor distance is Euclidean.
    for (int axis = 0; axis < 3; ++axis) {
        if (q[axis] < -sceneScale) q[axis] = sceneScale;
        if (q[axis] > sceneScale) q[axis] = -sceneScale;
    }
    p[i] = q;
}
__device__ int cellIndex(int x, int y, int z, int s) { return x + s * (y + s * z); }
__global__ void computeIndices(int n, int s, glm::vec3 low, float inv, const glm::vec3* p, int* index, int* key) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    glm::vec3 q = (p[i] - low) * inv;
    index[i] = i;
    key[i] = cellIndex(int(floorf(q.x)), int(floorf(q.y)), int(floorf(q.z)), s);
}
__global__ void identifyCells(int n, const int* key, int* begin, int* end) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int cell = key[i];
    if (i == 0 || key[i - 1] != cell) begin[cell] = i;
    // Exclusive end handles singleton cells and the final occupied cell.
    if (i == n - 1 || key[i + 1] != cell) end[cell] = i + 1;
}
__global__ void reorder(int n, const int* index, const glm::vec3* p, const glm::vec3* v,
                        const int* identity, glm::vec3* outP, glm::vec3* outV, int* outId) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j = index[i]; outP[i] = p[j]; outV[i] = v[j]; outId[i] = identity[j];
}
__device__ void searchBounds(glm::vec3 self, glm::vec3 low, float inv, int s,
                             int* lo, int* hi) {
    for (int axis = 0; axis < 3; ++axis) {
        lo[axis] = max(0, int(floorf((self[axis] - low[axis] - radius) * inv)));
        hi[axis] = min(s - 1, int(floorf((self[axis] - low[axis] + radius) * inv)));
    }
}
// Minimum squared distance from a point to a cell AABB. Cells outside the
// radius cannot contribute, including corner cells in the search-bounds box.
__device__ bool intersectsSphere(glm::vec3 self, glm::vec3 low, float cellWidth,
                                int x, int y, int z) {
    glm::vec3 cellLow = low + glm::vec3(x, y, z) * cellWidth;
    float distance2 = 0.f;
    for (int axis = 0; axis < 3; ++axis) {
        float d = fmaxf(fmaxf(cellLow[axis] - self[axis],
                            self[axis] - (cellLow[axis] + cellWidth)), 0.f);
        distance2 += d * d;
    }
    // Include tangencies conservatively; the boid-distance test is strict.
    return distance2 <= radius * radius;
}
template<bool coherent, bool dynamicBounds = false, bool sparseOnly = false>
__global__ BOIDS_LAUNCH_BOUNDS void gridVelocity(int n, int s, glm::vec3 low, float inv,
    const int* begin, const int* end, const int* index,
    const glm::vec3* p, const glm::vec3* v, glm::vec3* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    glm::vec3 self = p[i], q = (self - low) * inv;
    if (sparseOnly) {
        int cell = cellIndex(int(floorf(q.x)), int(floorf(q.y)), int(floorf(q.z)), s);
        if (end[cell] - begin[cell] >= 64) return;
    }
    int lo[3], hi[3];
    if (dynamicBounds) searchBounds(self, low, inv, s, lo, hi);
    else for (int axis = 0; axis < 3; ++axis) {
        if (inv <= 0.1f) {
            // Width 2R: own cell and the adjacent cell on the nearer side.
            int base = int(floorf(q[axis]));
            int adjacent = base + ((q[axis] - base < 0.5f) ? -1 : 1);
            lo[axis] = max(0, min(base, adjacent)); hi[axis] = min(s - 1, max(base, adjacent));
        } else {
            // Width R: full 3x3x3 neighborhood.
            int base = int(floorf(q[axis]));
            lo[axis] = max(0, base - 1); hi[axis] = min(s - 1, base + 1);
        }
    }
    Neighbors neighbors;
    // X is the fastest-changing coordinate in the linear grid index.
    for (int z = lo[2]; z <= hi[2]; ++z)
        for (int y = lo[1]; y <= hi[1]; ++y)
            for (int x = lo[0]; x <= hi[0]; ++x) {
                if (dynamicBounds && !intersectsSphere(self, low, 1.f / inv, x, y, z)) continue;
                int cell = cellIndex(x, y, z, s), first = begin[cell];
                if (first == -1) continue;
                for (int k = first; k < end[cell]; ++k) {
                    int j = coherent ? k : index[k];
                    if (j != i) neighbors.add(self, p[j], v[j]);
                }
            }
    out[i] = neighbors.result(self, v[i]);
}
// Build one output task per block-sized slice of each occupied cell. Splitting
// dense cells avoids assigning an entire flock to a single CUDA block.
__global__ void buildTasks(int n, const int* key, const int* begin, const int* end,
                          int chunkSize, int* first, int* last, int* counters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int cell = key[i];
    if (end[cell] - begin[cell] < 64) return;
    if ((i - begin[cell]) % chunkSize == 0) {
        int task = atomicAdd(counters, 1);
        first[task] = i;
        last[task] = min(i + chunkSize, end[cell]);
    }
}
// Persistent blocks consume cell-local tasks. Every lane participates in every
// barrier, even in a partially filled output task or neighbor tile.
__global__ BOIDS_LAUNCH_BOUNDS void sharedVelocity(int s, glm::vec3 low, float inv,
    const int* begin, const int* end, const int* key,
    const int* taskFirst, const int* taskLast, int* counters,
    const glm::vec3* p, const glm::vec3* v, glm::vec3* out) {
    extern __shared__ float tile[];
    __shared__ int first, last;
    int lane = threadIdx.x, tileSize = blockDim.x;
    float cellWidth = 1.f / inv;
    int reach = int(ceilf(radius * inv));
    for (;;) {
        if (lane == 0) {
            int task = atomicAdd(counters + 1, 1);
            first = task < counters[0] ? taskFirst[task] : -1;
            last = task < counters[0] ? taskLast[task] : -1;
        }
        __syncthreads();
        if (first < 0) return; // Uniform branch across this entire block.
        int i = first + lane;
        bool active = i < last;
        glm::vec3 self = active ? p[i] : glm::vec3(0.f);
        glm::vec3 oldVelocity = active ? v[i] : glm::vec3(0.f);
        int lo[3], hi[3];
        searchBounds(self, low, inv, s, lo, hi);
        int cell = key[first];
        int cx = cell % s, cy = (cell / s) % s, cz = cell / (s * s);
        Neighbors neighbors;
        // All outputs in a task belong to one cell, so this superset of their
        // candidate cells is shared. Each lane then applies its own exact bounds.
        for (int z = max(0, cz - reach); z <= min(s - 1, cz + reach); ++z)
            for (int y = max(0, cy - reach); y <= min(s - 1, cy + reach); ++y)
                for (int x = max(0, cx - reach); x <= min(s - 1, cx + reach); ++x) {
                    int neighborCell = cellIndex(x, y, z, s), start = begin[neighborCell];
                    if (start < 0) continue;
                    bool visit = active && x >= lo[0] && x <= hi[0] &&
                        y >= lo[1] && y <= hi[1] && z >= lo[2] && z <= hi[2] &&
                        intersectsSphere(self, low, cellWidth, x, y, z);
                    if (!__syncthreads_or(visit)) continue;
                    for (int base = start; base < end[neighborCell]; base += tileSize) {
                        int valid = min(tileSize, end[neighborCell] - base);
                        if (lane < valid) {
                            glm::vec3 other = p[base + lane], velocity = v[base + lane];
                            tile[lane] = other.x; tile[tileSize + lane] = other.y;
                            tile[2 * tileSize + lane] = other.z;
                            tile[3 * tileSize + lane] = velocity.x;
                            tile[4 * tileSize + lane] = velocity.y;
                            tile[5 * tileSize + lane] = velocity.z;
                        }
                        __syncthreads();
                        if (visit) for (int j = 0; j < valid; ++j) {
                            if (base + j != i) neighbors.add(self,
                                glm::vec3(tile[j], tile[tileSize+j], tile[2*tileSize+j]),
                                glm::vec3(tile[3*tileSize+j], tile[4*tileSize+j], tile[5*tileSize+j]));
                        }
                        __syncthreads(); // Finish all reads before the next tile overwrites them.
                    }
                }
        if (active) out[i] = neighbors.result(self, oldVelocity);
        __syncthreads(); // Finish this task before publishing the next task's bounds.
    }
}
void buildGrid() {
    computeIndices<<<blocks(count), blockSize>>>(count, side, minimum, inverseWidth, positions, indices, keys);
    check(cudaGetLastError());
    thrust::sort_by_key(thrust::device_pointer_cast(keys), thrust::device_pointer_cast(keys) + count, thrust::device_pointer_cast(indices));
    check(cudaMemset(starts, 0xff, cells * sizeof(int)));
    check(cudaMemset(ends, 0xff, cells * sizeof(int)));
    identifyCells<<<blocks(count), blockSize>>>(count, keys, starts, ends);
    check(cudaGetLastError());
}
void buildCoherentGrid() {
    buildGrid();
    reorder<<<blocks(count),blockSize>>>(count, indices, positions, velocities, ids, sortedPositions, sortedVelocities, sortedIds);
    check(cudaGetLastError());
    std::swap(positions, sortedPositions); std::swap(velocities, sortedVelocities); std::swap(ids, sortedIds);
}
void finishStep(float dt) {
    updatePositions<<<blocks(count), blockSize>>>(count, dt, positions, nextVelocities);
    check(cudaGetLastError());
    std::swap(velocities, nextVelocities);
}
__global__ void copyVBO(int n, const glm::vec3* p, const glm::vec3* v, float* outP, float* outV) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int axis = 0; axis < 3; ++axis) { outP[4*i+axis] = -p[i][axis] / sceneScale; outV[4*i+axis] = v[i][axis] + 0.3f; }
    outP[4*i+3] = outV[4*i+3] = 1.f;
}
}
void Boids::configure(int block, float multiplier, float extent) {
    if (count) throw std::runtime_error("Configure before initializing the simulation");
    if (block < 32 || block > 1024 || block % 32 || !std::isfinite(multiplier) ||
        multiplier < 0.5f || multiplier > 4.f || !std::isfinite(extent) || extent <= 0.f || extent > sceneScale)
        throw std::runtime_error("Block: multiples of 32 in [32,1024]; cell: [0.5,4]; extent: (0,100]");
    blockSize = block; widthMultiplier = multiplier; initialExtent = extent;
}
void Boids::initSimulation(int n) {
    if (n < 1 || count) throw std::runtime_error("Simulation requires positive N and no active simulation");
    count = n; width = radius * widthMultiplier; inverseWidth = 1.f / width;
    int half = int(sceneScale / width) + 1; side = 2 * half; cells = side * side * side;
    minimum = glm::vec3(-width * half);
    allocate(positions,n); allocate(velocities,n); allocate(nextVelocities,n);
    // Fall 2026 initializes both velocity buffers before the first step.
    check(cudaMemset(nextVelocities, 0, n * sizeof(glm::vec3)));
    allocate(sortedPositions,n); allocate(sortedVelocities,n);
    allocate(indices,n); allocate(keys,n); allocate(ids,n); allocate(sortedIds,n);
    allocate(starts,cells); allocate(ends,cells);
    allocate(taskStarts,n); allocate(taskEnds,n); allocate(taskCounters,2);
    int device; cudaDeviceProp properties;
    check(cudaGetDevice(&device)); check(cudaGetDeviceProperties(&properties, device));
    sharedBlocks = std::min(blocks(n), properties.multiProcessorCount * 8);
    initialize<<<blocks(n),blockSize>>>(n, initialExtent, positions, velocities, ids);
    check(cudaGetLastError()); check(cudaDeviceSynchronize());
}
void Boids::stepSimulationNaive(float dt) {
    naive<<<blocks(count),blockSize>>>(count, positions, velocities, nextVelocities);
    check(cudaGetLastError()); finishStep(dt);
}
void Boids::stepSimulationScatteredGrid(float dt) {
    if (widthMultiplier != 1.f && widthMultiplier != 2.f) throw std::runtime_error("Scattered baseline requires --cell 1 or 2");
    buildGrid();
    gridVelocity<false><<<blocks(count),blockSize>>>(count, side, minimum, inverseWidth, starts, ends, indices, positions, velocities, nextVelocities);
    check(cudaGetLastError()); finishStep(dt);
}
void Boids::stepSimulationCoherentGrid(float dt) {
    if (widthMultiplier != 1.f && widthMultiplier != 2.f) throw std::runtime_error("Coherent baseline requires --cell 1 or 2");
    buildCoherentGrid();
    gridVelocity<true><<<blocks(count),blockSize>>>(count, side, minimum, inverseWidth, starts, ends, indices, positions, velocities, nextVelocities);
    check(cudaGetLastError()); finishStep(dt);
}
void Boids::stepSimulationLoopGrid(float dt) {
    buildCoherentGrid();
    gridVelocity<true,true><<<blocks(count),blockSize>>>(count, side, minimum, inverseWidth, starts, ends, indices, positions, velocities, nextVelocities);
    check(cudaGetLastError()); finishStep(dt);
}
void Boids::stepSimulationSharedGrid(float dt) {
    buildCoherentGrid();
    // Sparse output cells do not have enough work to amortize shared barriers.
    gridVelocity<true,true,true><<<blocks(count),blockSize>>>(count, side, minimum, inverseWidth,
        starts, ends, indices, positions, velocities, nextVelocities);
    check(cudaGetLastError());
    check(cudaMemset(taskCounters, 0, 2 * sizeof(int)));
    buildTasks<<<blocks(count),blockSize>>>(count, keys, starts, ends, blockSize, taskStarts, taskEnds, taskCounters);
    check(cudaGetLastError());
    sharedVelocity<<<sharedBlocks,blockSize,6*blockSize*sizeof(float)>>>(side, minimum, inverseWidth,
        starts, ends, keys, taskStarts, taskEnds, taskCounters, positions, velocities, nextVelocities);
    check(cudaGetLastError()); finishStep(dt);
}
void Boids::copyBoidsToVBO(float* p, float* v) {
    copyVBO<<<blocks(count),blockSize>>>(count, positions, velocities, p, v);
    check(cudaGetLastError());
}
void Boids::getState(std::vector<glm::vec3>& p, std::vector<glm::vec3>& v) {
    std::vector<glm::vec3> rawP(count), rawV(count); std::vector<int> identity(count);
    check(cudaMemcpy(rawP.data(), positions, count*sizeof(glm::vec3), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(rawV.data(), velocities, count*sizeof(glm::vec3), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(identity.data(), ids, count*sizeof(int), cudaMemcpyDeviceToHost));
    p.resize(count); v.resize(count);
    for (int i=0;i<count;++i) { p[identity[i]]=rawP[i]; v[identity[i]]=rawV[i]; }
}
void Boids::endSimulation() {
    check(cudaDeviceSynchronize());
    for (auto p : {positions, velocities, nextVelocities, sortedPositions, sortedVelocities}) check(cudaFree(p));
    for (auto p : {indices, keys, starts, ends, ids, sortedIds, taskStarts, taskEnds, taskCounters}) check(cudaFree(p));
    positions=velocities=nextVelocities=sortedPositions=sortedVelocities=nullptr;
    indices=keys=starts=ends=ids=sortedIds=nullptr; count=0;
    taskStarts=taskEnds=taskCounters=nullptr;
}
// Independent CPU oracle uses actual distances and separately evaluates all three rules.
void Boids::unitTest() {
    int cases = 0;
    for (float multiplier : {0.5f,1.f,1.5f,2.f,3.f}) for (int block : {32,128,256,1024})
    for (int n : {1,2,31,129,257}) for (int mode=0;mode<5;++mode) {
        if (mode < 3 && multiplier != 1.f && multiplier != 2.f) continue;
        configure(block,multiplier); initSimulation(n);
        std::vector<glm::vec3> p(n),v(n);
        for (int i=0;i<n;++i) {
            // Dense cloud crosses cell faces and contains duplicate positions.
            p[i]=glm::vec3((i%7-3)*1.01f, ((i/7)%7-3)*1.1f, (i%3-1)*1.3f);
            if (n == 257) p[i] = glm::vec3(11.f + (i%7)*0.1f,
                11.f + ((i/7)%7)*0.1f, 11.f + (i%3)*0.1f);
            v[i]=glm::vec3((i%3-1)*0.4f,0.1f,-0.2f);
        }
        if(n>1) {p[0]=glm::vec3(99.99f);v[0]=glm::vec3(0.5f);p[1]=glm::vec3(-99.99f);v[1]=glm::vec3(-0.5f);}
        if(n>31) {p[2]=glm::vec3(0.f);p[3]=glm::vec3(5.f,0.f,0.f);p[4]=glm::vec3(3.f,0.f,0.f);p[5]=p[2];p[6]=glm::vec3(4.999f,0.f,0.f);}
        check(cudaMemcpy(positions,p.data(),n*sizeof(glm::vec3),cudaMemcpyHostToDevice));
        check(cudaMemcpy(velocities,v.data(),n*sizeof(glm::vec3),cudaMemcpyHostToDevice));
        for(int step=0;step<5;++step) {
            std::vector<glm::vec3> next(n);
            for(int i=0;i<n;++i) {
                glm::vec3 c(0.f),s(0.f),a(0.f);int nc=0,na=0;
                for(int j=0;j<n;++j) if(i!=j) {
                    float distance=glm::length(p[j]-p[i]);
                    if(distance<5.f) {c+=p[j];++nc;}
                    if(distance<3.f) s-=p[j]-p[i];
                    if(distance<5.f) {a+=v[j];++na;}
                }
                next[i]=v[i];if(nc) next[i]+=(c/float(nc)-p[i])*0.01f;
                next[i]+=s*0.1f;if(na)next[i]+=a/float(na)*0.1f;
                float speed=glm::length(next[i]);if(speed>1.f)next[i]/=speed;
            }
            v=next;
            for(int i=0;i<n;++i) for(int axis=0;axis<3;++axis) {
                p[i][axis]+=0.2f*v[i][axis];
                if(p[i][axis]<-100.f)p[i][axis]=100.f;
                if(p[i][axis]>100.f)p[i][axis]=-100.f;
            }
            if(mode==0)stepSimulationNaive(0.2f);
            else if(mode==1)stepSimulationScatteredGrid(0.2f);
            else if(mode==2)stepSimulationCoherentGrid(0.2f);
            else if(mode==3)stepSimulationLoopGrid(0.2f);
            else stepSimulationSharedGrid(0.2f);
            std::vector<glm::vec3> actualP,actualV;getState(actualP,actualV);
            for(int i=0;i<n;++i) for(int axis=0;axis<3;++axis)
                if(!std::isfinite(actualP[i][axis]) || !std::isfinite(actualV[i][axis]) ||
                   std::abs(actualP[i][axis]-p[i][axis])>0.0002f || std::abs(actualV[i][axis]-v[i][axis])>0.0002f)
                    throw std::runtime_error("CPU/GPU mismatch: N="+std::to_string(n)+" mode="+std::to_string(mode)+" step="+std::to_string(step));
        }
        // Check sorted grid intervals, including empty cells and the final cell.
        if(mode) {
            std::vector<int> k(n),b(cells),e(cells);
            check(cudaMemcpy(k.data(),keys,n*sizeof(int),cudaMemcpyDeviceToHost));
            check(cudaMemcpy(b.data(),starts,cells*sizeof(int),cudaMemcpyDeviceToHost));
            check(cudaMemcpy(e.data(),ends,cells*sizeof(int),cudaMemcpyDeviceToHost));
            int total=0;
            for(int cell=0;cell<cells;++cell) if(b[cell]!=-1) {
                if(b[cell]<0 || e[cell]>n || b[cell]>=e[cell])throw std::runtime_error("Invalid cell range");
                for(int j=b[cell];j<e[cell];++j)if(k[j]!=cell)throw std::runtime_error("Invalid cell key");
                total+=e[cell]-b[cell];
            } else if(e[cell]!=-1)throw std::runtime_error("Invalid empty cell");
            if(total!=n)throw std::runtime_error("Missing particles in grid");
        }
        endSimulation();++cases;
    }
    std::printf("PASS: %d CPU/GPU cases, five steps each; grid ranges, boundaries, duplicate positions, strict radii, speed clamp and reinitialization.\n",cases);
}
