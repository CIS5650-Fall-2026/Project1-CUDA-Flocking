// Compile the production implementation directly: there is no copied candidate
// implementation and the public stepping functions below are the actual ones.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include "../src/kernel.cu"

namespace {
struct State { std::vector<glm::vec3> p, v; };
struct Fixture { std::string name; State state; };
constexpr double tolerance = 2e-5;
constexpr float timeStep = 0.2f;
std::uint64_t failures = 0, comparisons = 0, gridChecks = 0;
std::uint64_t maskChecks = 0, gatherChecks = 0, numericSteps = 0;
std::uint64_t continuationSteps = 0, emptyTransitions = 0;
std::uint64_t taskStates = 0, taskChecks = 0, taskQueryChecks = 0;
double maxPosError = 0, maxVelError = 0, maxObservedSpeed = 0;
std::vector<std::string> failureMessages;
std::vector<int> previousOccupied;
std::set<int> observedSearchCellCounts;
std::set<int> observedTaskQueryCounts;

void insist(bool ok, const std::string& what) {
  if (ok) return;
  if (failureMessages.size() < 30) {
    failureMessages.push_back(what);
    std::cerr << "FAIL " << what << '\n';
  }
  ++failures;
}

void cu(cudaError_t error, const char* what) {
  if (error == cudaSuccess) return;
  std::cerr << "CUDA_FAILURE " << what << ": "
            << cudaGetErrorString(error) << '\n';
  std::exit(3);
}

void sync() {
  cu(cudaGetLastError(), "kernel launch");
  cu(cudaDeviceSynchronize(), "device synchronize");
}

template<class T> std::vector<T> download(const T* source, std::size_t count) {
  std::vector<T> result(count);
  if (count) cu(cudaMemcpy(result.data(), source, count * sizeof(T),
                          cudaMemcpyDeviceToHost), "download");
  return result;
}

void upload(const State& state) {
  const auto bytes = state.p.size() * sizeof(glm::vec3);
  cu(cudaMemcpy(dev_pos, state.p.data(), bytes, cudaMemcpyHostToDevice), "upload positions");
  cu(cudaMemcpy(dev_vel1, state.v.data(), bytes, cudaMemcpyHostToDevice), "upload velocities");
  // Any unwritten output component becomes NaN and must fail the finite check.
  cu(cudaMemset(dev_vel2, 0xFF, bytes), "poison velocity output");
}

State readState(int n) { return {download(dev_pos, n), download(dev_vel1, n)}; }

glm::ivec3 hostCell(const glm::vec3& position) {
  glm::ivec3 cell;
  for (int axis = 0; axis < 3; ++axis) {
    const double coordinate = (double(position[axis]) - double(gridMinimum[axis]))
                            / double(gridCellWidth);
    cell[axis] = std::max(0, std::min(gridSideCount - 1, int(std::floor(coordinate))));
  }
  return cell;
}

int hostKey(const glm::ivec3& cell) {
  return cell.x + cell.y * gridSideCount + cell.z * gridSideCount * gridSideCount;
}

// Independent all-pairs GPU predicate reference. GPU arithmetic avoids treating
// CPU/GPU floating-point differences at a strict radius threshold as a grid bug.
__global__ void allPairsMasks(int n, const glm::vec3* positions, unsigned char* masks) {
  const int pair = blockIdx.x * blockDim.x + threadIdx.x;
  if (pair >= n * n) return;
  const int i = pair / n, j = pair % n;
  unsigned char mask = 0;
  if (i != j) {
    const glm::vec3 offset = positions[j] - positions[i];
    const float distanceSquared = glm::dot(offset, offset);
    if (distanceSquared < rule1Distance * rule1Distance) mask |= 1;
    if (distanceSquared < rule2Distance * rule2Distance) mask |= 2;
    if (distanceSquared < rule3Distance * rule3Distance) mask |= 4;
  }
  masks[pair] = mask;
}

// Audit the production range helper and the cell ranges/permutation created by
// an actual public grid step. Each thread owns one original-identity mask row.
// Coherent audit input is gathered from the untouched pre-step state, since the
// public step has already advanced the production sorted-position buffer.
__global__ void gridMasks(int n, bool coherent, const glm::vec3* input,
    const int* permutation, const int* starts, const int* ends,
    glm::vec3 gridMin, float width, int resolution,
    unsigned char* masks, unsigned short* visits, int* searchCellCounts) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= n) return;
  const int originalSelf = coherent ? permutation[index] : index;
  const glm::vec3 self = input[index];
  const GridSearchRange range = computeGridSearchRange(self, gridMin, width, resolution);
  searchCellCounts[originalSelf] = range.countX * range.countY * range.countZ;
  for (int oz = 0; oz < range.countZ; ++oz) {
    const int z = range.first.z + oz * range.step.z;
    if (z < 0 || z >= resolution) continue;
    for (int oy = 0; oy < range.countY; ++oy) {
      const int y = range.first.y + oy * range.step.y;
      if (y < 0 || y >= resolution) continue;
      for (int ox = 0; ox < range.countX; ++ox) {
        const int x = range.first.x + ox * range.step.x;
        if (x < 0 || x >= resolution) continue;
        const int key = gridIndex3Dto1D(x, y, z, resolution);
        if (starts[key] < 0) continue;
        for (int slot = starts[key]; slot < ends[key]; ++slot) {
          const int originalNeighbor = permutation[slot];
          if (originalNeighbor == originalSelf) continue;
          const std::size_t pair = std::size_t(originalSelf) * n + originalNeighbor;
          ++visits[pair];
          const glm::vec3 neighbor = input[coherent ? slot : originalNeighbor];
          const glm::vec3 offset = neighbor - self;
          const float distanceSquared = glm::dot(offset, offset);
          unsigned char mask = 0;
          if (distanceSquared < rule1Distance * rule1Distance) mask |= 1;
          if (distanceSquared < rule2Distance * rule2Distance) mask |= 2;
          if (distanceSquared < rule3Distance * rule3Distance) mask |= 4;
          masks[pair] = mask;
        }
      }
    }
  }
}

void validateMasks(const State& input, bool coherent,
                   const std::vector<int>& permutation, const std::string& name) {
  const int n = int(input.p.size());
  if (n > 257) return; // Larger fixtures still check every numerical output.
  const auto pairs = std::size_t(n) * n;
  glm::vec3 *original = nullptr, *gridInput = nullptr;
  unsigned char *reference = nullptr, *actual = nullptr;
  unsigned short* visits = nullptr;
  int* cellCounts = nullptr;
  cu(cudaMalloc(&original, n * sizeof(glm::vec3)), "audit original positions");
  cu(cudaMalloc(&gridInput, n * sizeof(glm::vec3)), "audit grid positions");
  cu(cudaMalloc(&reference, pairs), "audit all-pairs masks");
  cu(cudaMalloc(&actual, pairs), "audit grid masks");
  cu(cudaMalloc(&visits, pairs * sizeof(unsigned short)), "audit candidate visits");
  cu(cudaMalloc(&cellCounts, n * sizeof(int)), "audit cell counts");
  cu(cudaMemcpy(original, input.p.data(), n * sizeof(glm::vec3), cudaMemcpyHostToDevice), "audit input");
  std::vector<glm::vec3> ordered = input.p;
  if (coherent) for (int slot = 0; slot < n; ++slot) ordered[slot] = input.p[permutation[slot]];
  cu(cudaMemcpy(gridInput, ordered.data(), n * sizeof(glm::vec3), cudaMemcpyHostToDevice), "audit ordered input");
  cu(cudaMemset(actual, 0, pairs), "zero grid masks");
  cu(cudaMemset(visits, 0, pairs * sizeof(unsigned short)), "zero visits");
  allPairsMasks<<<(n * n + 127) / 128, 128>>>(n, original, reference);
  gridMasks<<<(n + 127) / 128, 128>>>(n, coherent, gridInput,
      dev_particleArrayIndices, dev_gridCellStartIndices, dev_gridCellEndIndices,
      gridMinimum, gridCellWidth, gridSideCount, actual, visits, cellCounts);
  sync();
  const auto expected = download(reference, pairs);
  const auto got = download(actual, pairs);
  const auto candidateVisits = download(visits, pairs);
  for (std::size_t pair = 0; pair < pairs; ++pair) {
    if (candidateVisits[pair] > 1) insist(false, name + " candidate visited once");
    if (got[pair] != expected[pair]) insist(false, name + " exact GPU predicate neighbor set");
    ++maskChecks;
  }
  for (int count : download(cellCounts, n)) observedSearchCellCounts.insert(count);
  cu(cudaFree(original), "free audit original");
  cu(cudaFree(gridInput), "free audit grid input");
  cu(cudaFree(reference), "free audit reference");
  cu(cudaFree(actual), "free audit actual");
  cu(cudaFree(visits), "free audit visits");
  cu(cudaFree(cellCounts), "free audit cell counts");
}

// Audit tasks emitted by the actual coherent step, without assuming an atomic
// emission order. Every sorted query must belong to exactly one same-cell warp.
void validateTasks(int n, const std::vector<int>& starts,
                   const std::vector<int>& ends, const std::string& name) {
#if BOIDS_COHERENT_KERNEL > 0
  const int count = download(dev_coherentTaskCount, 1)[0];
  insist(count > 0 && count <= n, name + " task count range");
  if (count <= 0 || count > n) return;
  int expectedCount = 0;
  for (int cell = 0; cell < gridCellCount; ++cell) if (starts[cell] >= 0)
    expectedCount += (ends[cell] - starts[cell] + 31) / 32;
  insist(count == expectedCount, name + " exact task count");
  const auto tasks = download(dev_coherentTasks, count);
  std::vector<int> visits(n, 0);
  for (const glm::ivec2& task : tasks) {
    const int cell = task.x, first = task.y;
    const bool validCell = cell >= 0 && cell < gridCellCount;
    insist(validCell, name + " task cell range");
    if (!validCell) continue;
    const bool validStart = starts[cell] >= 0 && first >= starts[cell]
        && first < ends[cell] && (first - starts[cell]) % 32 == 0;
    insist(validStart, name + " task starts at a same-cell query chunk");
    if (!validStart) continue;
    const int length = std::min(32, ends[cell] - first);
    observedTaskQueryCounts.insert(length);
    for (int slot = first; slot < first + length; ++slot) ++visits[slot];
    ++taskChecks;
  }
  for (int visited : visits) {
    insist(visited == 1, name + " every query covered by exactly one task");
    ++taskQueryChecks;
  }
  ++taskStates;
#else
  (void)n; (void)starts; (void)ends; (void)name;
#endif
}

std::vector<int> validateGrid(const State& input, bool coherent, const std::string& name) {
  const int n = int(input.p.size());
  const auto permutation = download(dev_particleArrayIndices, n);
  const auto keys = download(dev_particleGridIndices, n);
  const auto starts = download(dev_gridCellStartIndices, gridCellCount);
  const auto ends = download(dev_gridCellEndIndices, gridCellCount);
  std::vector<int> seen(n), expectedStarts(gridCellCount, -1), expectedEnds(gridCellCount, -1);
  std::vector<int> occupied(gridCellCount);
  bool valid = true;
  for (int slot = 0; slot < n; ++slot) {
    const int id = permutation[slot], key = keys[slot];
    const bool inRange = id >= 0 && id < n && key >= 0 && key < gridCellCount;
    if (!inRange) insist(false, name + " permutation/key range");
    if (!inRange) { valid = false; continue; }
    ++seen[id];
    if (key != hostKey(hostCell(input.p[id]))) insist(false, name + " cell key");
    if (slot && keys[slot - 1] > key) insist(false, name + " sorted keys");
    if (expectedStarts[key] < 0) expectedStarts[key] = slot;
    expectedEnds[key] = slot + 1;
    occupied[key] = 1;
  }
  for (int count : seen) {
    if (count != 1) insist(false, name + " permutation bijective");
    valid = valid && count == 1;
  }
  for (int cell = 0; cell < gridCellCount; ++cell) {
    const bool correct = starts[cell] == expectedStarts[cell] && ends[cell] == expectedEnds[cell];
    if (!correct) insist(false, name + " half-open cell range");
    valid = valid && correct;
    if (previousOccupied.size() == occupied.size() && previousOccupied[cell] && !occupied[cell]) ++emptyTransitions;
  }
  previousOccupied = occupied;
  ++gridChecks;
  if (!valid) return {}; // Report corrupt metadata without indexing through it.
  if (coherent) {
    validateTasks(n, starts, ends, name);
    const auto gatheredVelocity = download(dev_velCoherent, n);
    const auto preservedPositions = download(dev_posCoherent, n);
    for (int slot = 0; slot < n; ++slot) for (int axis = 0; axis < 3; ++axis) {
      insist(gatheredVelocity[slot][axis] == input.v[permutation[slot]][axis], name + " gathered old velocity");
      insist(preservedPositions[slot][axis] == input.p[slot][axis], name + " original position source preserved");
      ++gatherChecks;
    }
  }
  validateMasks(input, coherent, permutation, name);
  return permutation;
}

State canonical(const State& state, const std::vector<int>& permutation) {
  if (permutation.empty()) return state;
  State result; result.p.resize(state.p.size()); result.v.resize(state.v.size());
  for (std::size_t slot = 0; slot < permutation.size(); ++slot) {
    result.p[permutation[slot]] = state.p[slot];
    result.v[permutation[slot]] = state.v[slot];
  }
  return result;
}

void compare(const State& actual, const State& expected, const std::string& name) {
  for (std::size_t i = 0; i < actual.p.size(); ++i) {
    double speedSquared = 0;
    for (int axis = 0; axis < 3; ++axis) {
      const double p = actual.p[i][axis], v = actual.v[i][axis];
      const double positionError = std::abs(p - double(expected.p[i][axis]));
      const double velocityError = std::abs(v - double(expected.v[i][axis]));
      maxPosError = std::max(maxPosError, positionError);
      maxVelError = std::max(maxVelError, velocityError);
      insist(std::isfinite(p) && std::isfinite(v), name + " finite output");
      insist(positionError <= tolerance, name + " position tolerance");
      insist(velocityError <= tolerance, name + " velocity tolerance");
      insist(std::abs(p) <= scene_scale, name + " position bounds");
      speedSquared += v * v;
      comparisons += 2;
    }
    maxObservedSpeed = std::max(maxObservedSpeed, std::sqrt(speedSquared));
    insist(speedSquared <= 1.000002, name + " speed bound");
  }
}

void init(int n) {
  Boids::initSimulation(n);
  sync(); previousOccupied.clear();
  const auto config = Boids::getBenchmarkConfig();
  const int halfSide = int(std::floor(double(scene_scale) / double(gridCellWidth))) + 1;
  insist(config.gridLooping == bool(BOIDS_GRID_LOOPING), "configured search mode");
  insist(config.coherentKernel == BOIDS_COHERENT_KERNEL, "configured coherent kernel");
  insist(config.sharedTileSize == BOIDS_SHARED_TILE_SIZE, "configured shared tile size");
  insist(config.neighborCells == (BOIDS_GRID_LOOPING ? 0 : BOIDS_GRID_NEIGHBOR_COUNT), "configured fixed neighbor count");
  insist(gridSideCount == 2 * halfSide, "configured grid side");
  insist(std::int64_t(gridCellCount) == std::int64_t(gridSideCount) * gridSideCount * gridSideCount, "configured grid volume");
  for (int axis = 0; axis < 3; ++axis) insist(gridMinimum[axis] == -gridCellWidth * halfSide, "configured grid minimum");
}

void step(int mode) {
  const auto oldPos = dev_pos, oldPosScratch = dev_posCoherent;
  const auto oldVel = dev_vel1, oldVelOutput = dev_vel2, oldVelScratch = dev_velCoherent;
  if (mode == 0) Boids::stepSimulationNaive(timeStep);
  else if (mode == 1) Boids::stepSimulationScatteredGrid(timeStep);
  else Boids::stepSimulationCoherentGrid(timeStep);
  sync(); ++numericSteps;
  insist(dev_vel1 == oldVelOutput && dev_vel2 == oldVel, "velocity ping-pong pointers");
  insist(dev_velCoherent == oldVelScratch, "gather velocity scratch stable");
  insist(mode == 2 ? (dev_pos == oldPosScratch && dev_posCoherent == oldPos)
                   : (dev_pos == oldPos && dev_posCoherent == oldPosScratch), "position ping-pong pointers");
}

void runFixture(const Fixture& fixture) {
  const auto before = failures;
  const int n = int(fixture.state.p.size());
  init(n);
  State reference;
  for (int mode = 0; mode < 3; ++mode) {
    upload(fixture.state);
    step(mode);
    std::vector<int> permutation;
    if (mode) permutation = validateGrid(fixture.state, mode == 2, fixture.name);
    const State actual = canonical(readState(n), mode == 2 ? permutation : std::vector<int>{});
    if (mode == 0) reference = actual;
    compare(actual, reference, fixture.name);
  }
  Boids::endSimulation(); sync();
  if (failures != before) std::cout << "CASE " << fixture.name << " failures=" << failures - before << '\n';
}

std::uint32_t randomStateSeed = 0x5a173c41;
float randomUnit() {
  randomStateSeed = randomStateSeed * 1664525u + 1013904223u;
  return float(randomStateSeed >> 8) * (1.f / 16777216.f);
}

State randomState(int n, float extent) {
  State result; result.p.resize(n); result.v.resize(n);
  for (int i = 0; i < n; ++i) for (int axis = 0; axis < 3; ++axis) {
    result.p[i][axis] = (randomUnit() * 2 - 1) * extent;
    result.v[i][axis] = (randomUnit() * 2 - 1) * .35f;
  }
  return result;
}

State points(const std::vector<glm::vec3>& positions) {
  State result; result.p = positions;
  for (std::size_t i = 0; i < positions.size(); ++i) {
    result.v.emplace_back(.011f * float(int(i % 13) - 6),
                          .013f * float(int(i % 7) - 3),
                          .017f * float(int(i % 11) - 5));
  }
  return result;
}

State naiveOracle(const State& input) {
  const int n = int(input.p.size());
  const auto bytes = n * sizeof(glm::vec3);
  glm::vec3 *positions = nullptr, *velocities = nullptr, *output = nullptr;
  cu(cudaMalloc(&positions, bytes), "oracle positions");
  cu(cudaMalloc(&velocities, bytes), "oracle velocities");
  cu(cudaMalloc(&output, bytes), "oracle output");
  cu(cudaMemcpy(positions, input.p.data(), bytes, cudaMemcpyHostToDevice), "oracle input positions");
  cu(cudaMemcpy(velocities, input.v.data(), bytes, cudaMemcpyHostToDevice), "oracle input velocities");
  kernUpdateVelocityBruteForce<<<(n + 127) / 128, 128>>>(n, positions, velocities, output);
  kernUpdatePos<<<(n + 127) / 128, 128>>>(n, timeStep, positions, output);
  sync();
  State expected = {download(positions, n), download(output, n)};
  cu(cudaFree(positions), "free oracle positions");
  cu(cudaFree(velocities), "free oracle velocities");
  cu(cudaFree(output), "free oracle output");
  return expected;
}

void continuation(bool quick) {
  // Each oracle receives that step's actual input, so a long chaotic trajectory
  // cannot hide a missed neighbor behind an ever-increasing error allowance.
  for (int scenario = 0; scenario < 3; ++scenario) {
    State initial = randomState(257, scenario == 0 ? 98.f : 9.f);
    if (scenario == 2) for (int i = 0; i < 257; ++i) {
      initial.p[i] = glm::vec3((i & 1) ? gridCellWidth - .001f : -.001f,
                              float(i % 17) * .03f, float(i % 11) * .02f);
    }
    init(257); upload(initial);
    std::vector<int> ids(257);
    for (int i = 0; i < 257; ++i) ids[i] = i;
    for (int frame = 0; frame < (quick ? 4 : 40); ++frame) {
      const int mode = scenario == 0 ? 1 : scenario == 1 ? 2 : frame % 3;
      const State input = readState(257);
      const State expected = naiveOracle(input);
      step(mode);
      std::vector<int> permutation;
      if (mode) permutation = validateGrid(input, mode == 2, "continuation");
      compare(canonical(readState(257), mode == 2 ? permutation : std::vector<int>{}), expected, "continuation");
      if (mode == 2 && !permutation.empty()) {
        const auto oldIds = ids;
        for (int slot = 0; slot < 257; ++slot) ids[slot] = oldIds[permutation[slot]];
      }
      auto sorted = ids; std::sort(sorted.begin(), sorted.end());
      for (int i = 0; i < 257; ++i) insist(sorted[i] == i, "persistent identity composition");
      ++continuationSteps;
    }
    Boids::endSimulation(); sync();
  }
  insist(emptyTransitions > 0, "at least one occupied cell becomes empty");
}

// Centering these points inside a cell (rather than around the grid plane at
// zero) deliberately produces full warps and tails within a single task range.
std::vector<Fixture> sharedFixtures(float width) {
  std::vector<Fixture> fixtures;
  const std::set<int> counts{1, 31, 32, 33, 63, 64, 65, 127, 128, 129,
                             2 * blockSize + 3};
  for (int n : counts) {
    State dense = randomState(n, .1f);
    for (auto& position : dense.p) position += glm::vec3(width * .5f);
    fixtures.push_back({"single_cell_queries_" + std::to_string(n), dense});
    // Query and neighbor-cell lengths straddle 32/64/128 independently. The
    // asymmetric second cell also catches use of queryCount as tile length.
    State adjacent = randomState(2 * n + 1, .05f);
    for (int i = 0; i < 2 * n + 1; ++i) {
      adjacent.p[i] += glm::vec3(i < n ? width - .125f : width + .125f,
                                width * .5f, width * .5f);
    }
    fixtures.push_back({"neighbor_tile_tail_" + std::to_string(n), adjacent});
  }
  std::vector<glm::vec3> positions;
  const int populations[] = {1, 9, 31, 32, 33, 65, 129};
  const glm::ivec3 cells[] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0},
                            {0, 0, 1}, {1, 1, 0}, {1, 0, 1}, {1, 1, 1}};
  for (int cell = 0; cell < 7; ++cell) for (int i = 0; i < populations[cell]; ++i) {
    glm::vec3 position;
    for (int axis = 0; axis < 3; ++axis)
      position[axis] = width + (cells[cell][axis] ? .1f : -.1f)
                         + float(i % (7 + axis)) * .0003f;
    positions.push_back(position);
  }
  fixtures.push_back({"mixed_populated_cells", points(positions)});
  return fixtures;
}

std::vector<Fixture> makeFixtures(float width, float minimum, int resolution) {
  std::vector<Fixture> fixtures = sharedFixtures(width);
  for (int n : {1, 2, 127, 128, 129, 257, 5000}) fixtures.push_back({"random_" + std::to_string(n), randomState(n, 98.f)});
  fixtures.push_back({"dense_129", randomState(129, .2f)});
  fixtures.push_back({"dense_5000", randomState(5000, .2f)});
  fixtures.push_back({"coincident_129", points(std::vector<glm::vec3>(129, glm::vec3(1.25f)))});
  for (int z = -1; z <= 1; ++z) for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) {
    if (!x && !y && !z) continue;
    glm::vec3 self(width * .5f), neighbor(width * .5f);
    const int direction[] = {x, y, z};
    for (int axis = 0; axis < 3; ++axis) if (direction[axis]) {
      self[axis] = direction[axis] < 0 ? .001f : width - .001f;
      neighbor[axis] = direction[axis] < 0 ? -.001f : width + .001f;
    }
    fixtures.push_back({"cell_direction_" + std::to_string(x) + "_" + std::to_string(y) + "_" + std::to_string(z), points({self, neighbor})});
  }
  // These axis neighbors are almost R away and span more than adjacent cells
  // when width=2.5. A dynamic implementation accidentally fixed at 27 misses them.
  std::vector<glm::vec3> farCells{glm::vec3(.01f)};
  for (int axis = 0; axis < 3; ++axis) for (int sign : {-1, 1}) {
    glm::vec3 neighbor(.01f); neighbor[axis] += sign * 4.99f; farCells.push_back(neighbor);
  }
  fixtures.push_back({"radius_spans_multiple_cells", points(farCells)});
  for (float radius : {3.f, 5.f}) for (int axis = 0; axis < 3; ++axis)
    for (int sign : {-1, 1}) for (int edge = -1; edge <= 1; ++edge) {
      const float distance = edge < 0 ? std::nextafter(radius, 0.f)
                           : edge > 0 ? std::nextafter(radius, std::numeric_limits<float>::infinity()) : radius;
      glm::vec3 neighbor(0); neighbor[axis] = sign * distance;
      fixtures.push_back({"radius_" + std::to_string(int(radius)) + "_axis" + std::to_string(axis)
          + "_sign" + std::to_string(sign) + "_edge" + std::to_string(edge), points({glm::vec3(0), neighbor})});
    }
  // Actual grid boundaries, including non-default widths; nextafter probes both
  // sides without substituting a hand-picked epsilon for float precision.
  std::set<float> boundaries{-100.f, 0.f, 100.f};
  for (int cell : {1, resolution / 4, resolution / 2 - 1,
                  resolution / 2, resolution / 2 + 1, 3 * resolution / 4, resolution - 1}) {
    const float boundary = minimum + cell * width;
    if (std::abs(boundary) <= scene_scale) boundaries.insert(boundary);
  }
  for (float boundary : boundaries) for (int axis = 0; axis < 3; ++axis) for (int edge = -1; edge <= 1; ++edge) {
    const float p = edge < 0 ? std::nextafter(boundary, -std::numeric_limits<float>::infinity())
                  : edge > 0 ? std::nextafter(boundary, std::numeric_limits<float>::infinity()) : boundary;
    if (std::abs(p) > scene_scale) continue;
    glm::vec3 self(0), nearby(0), further(0);
    self[axis] = p;
    nearby[axis] = std::max(-100.f, std::min(100.f, boundary + 2.99f));
    further[axis] = std::max(-100.f, std::min(100.f, boundary - 4.99f));
    fixtures.push_back({"boundary_" + std::to_string(boundary) + "_axis" + std::to_string(axis)
        + "_edge" + std::to_string(edge), points({self, nearby, further})});
  }
  fixtures.push_back({"opposite_scene_edges", points({glm::vec3(-99.99f, 0, 0), glm::vec3(99.99f, 0, 0), glm::vec3(-98, 0, 0), glm::vec3(98, 0, 0)})});
  State wrap = points({glm::vec3(-99.999f), glm::vec3(99.999f), glm::vec3(-100, 10, 20), glm::vec3(100, -10, -20)});
  wrap.v[0] = glm::vec3(-.5f); wrap.v[1] = glm::vec3(.5f);
  wrap.v[2] = glm::vec3(-.5f, 0, 0); wrap.v[3] = glm::vec3(.5f, 0, 0);
  fixtures.push_back({"wrap_update", wrap});
  return fixtures;
}

std::vector<Fixture> quickFixtures(const std::vector<Fixture>& all) {
  std::vector<Fixture> selected;
  for (const auto& fixture : all) {
    const auto& name = fixture.name;
    if (name.find("single_cell_queries_") == 0
        || name.find("neighbor_tile_tail_") == 0
        || name == "mixed_populated_cells" || name == "coincident_129"
        || name == "random_1" || name == "opposite_scene_edges"
        || name == "wrap_update" || name == "radius_spans_multiple_cells"
        || name.find("radius_3_axis0_sign1_") == 0
        || name.find("radius_5_axis0_sign1_") == 0
        || name.find("boundary_0.000000_axis0_") == 0
        || name == "cell_direction_-1_-1_-1" || name == "cell_direction_1_1_1")
      selected.push_back(fixture);
  }
  return selected;
}

std::string quoted(const std::string& value) {
  std::ostringstream out; out << '"';
  for (const unsigned char c : value) {
    if (c == '"' || c == '\\') out << '\\' << char(c);
    else if (c < 32) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c) << std::dec;
    else out << char(c);
  }
  out << '"'; return out.str();
}
} // namespace

int main(int argc, char** argv) {
  bool quick = false;
  std::string output;
  for (int i = 1; i < argc; ++i) {
    const std::string argument(argv[i]);
    if (argument == "--help") {
      std::cout << "Usage: cis5650_boids_validation [--quick] OUTPUT.json\n";
      return 0;
    }
    if (argument == "--quick" && !quick) { quick = true; continue; }
    if (!argument.empty() && argument[0] != '-' && output.empty()) { output = argument; continue; }
    std::cerr << "Invalid or repeated argument: " << argument << '\n';
    return 2;
  }
  if (output.empty()) {
    std::cerr << "Usage: cis5650_boids_validation [--quick] OUTPUT.json\n";
    return 2;
  }
  std::ofstream json(output);
  if (!json) { std::cerr << "Cannot open JSON output; create its parent directory first.\n"; return 2; }
  int device = 0; cudaDeviceProp properties{};
  cu(cudaGetDevice(&device), "current device");
  cu(cudaGetDeviceProperties(&properties, device), "device properties");
  init(1);
  const auto config = Boids::getBenchmarkConfig();
  const float width = gridCellWidth, minimum = gridMinimum.x;
  const int resolution = gridSideCount;
  Boids::endSimulation(); sync();
  const auto allFixtures = makeFixtures(width, minimum, resolution);
  const auto fixtures = quick ? quickFixtures(allFixtures) : allFixtures;
  for (const auto& fixture : fixtures) runFixture(fixture);
  continuation(quick);
  numObjects = 0;
  Boids::stepSimulationNaive(timeStep);
  Boids::stepSimulationScatteredGrid(timeStep);
  Boids::stepSimulationCoherentGrid(timeStep);
  sync();
  if (BOIDS_GRID_LOOPING && width < rule1Distance) {
    insist(!observedSearchCellCounts.empty() && *observedSearchCellCounts.rbegin() > 27,
           "small cells exercise a search larger than 27 cells");
  }
#if BOIDS_COHERENT_KERNEL > 0
  insist(taskStates > 0 && observedTaskQueryCounts.count(1)
      && observedTaskQueryCounts.count(31) && observedTaskQueryCounts.count(32),
      "task fixtures exercise one-lane, 31-lane, and full-warp query groups");
#endif
  json << std::setprecision(15)
       << "{\n  \"passed\": " << (failures ? "false" : "true")
       << ",\n  \"production_source\": \"src/kernel.cu\""
       << ",\n  \"device\": " << quoted(properties.name)
       << ",\n  \"grid_search_mode\": " << quoted(config.gridLooping ? "dynamic" : "fixed")
       << ",\n  \"fixed_neighbor_cells\": " << config.neighborCells
       << ",\n  \"cell_width\": " << width
       << ",\n  \"grid_side\": " << resolution
       << ",\n  \"block_size\": " << blockSize
       << ",\n  \"coherent_kernel\": " << config.coherentKernel
       << ",\n  \"shared_tile_size\": " << config.sharedTileSize
       << ",\n  \"quick\": " << (quick ? "true" : "false")
       << ",\n  \"fixtures\": " << fixtures.size()
       << ",\n  \"numeric_steps\": " << numericSteps
       << ",\n  \"continuation_steps\": " << continuationSteps
       << ",\n  \"scalar_comparisons\": " << comparisons
       << ",\n  \"grid_states\": " << gridChecks
       << ",\n  \"gpu_neighbor_pair_checks\": " << maskChecks
       << ",\n  \"gathered_velocity_scalar_checks\": " << gatherChecks
       << ",\n  \"empty_cell_transitions\": " << emptyTransitions
       << ",\n  \"coherent_task_states\": " << taskStates
       << ",\n  \"coherent_task_checks\": " << taskChecks
       << ",\n  \"coherent_task_query_checks\": " << taskQueryChecks
       << ",\n  \"max_position_error\": " << maxPosError
       << ",\n  \"max_velocity_error\": " << maxVelError
       << ",\n  \"max_speed\": " << maxObservedSpeed
       << ",\n  \"absolute_tolerance\": " << tolerance
       << ",\n  \"observed_search_cell_counts\": [";
  bool first = true;
  for (int count : observedSearchCellCounts) { if (!first) json << ", "; json << count; first = false; }
  json << "],\n  \"observed_task_query_counts\": [";
  first = true;
  for (int count : observedTaskQueryCounts) { if (!first) json << ", "; json << count; first = false; }
  json << "],\n  \"failures\": " << failures << ",\n  \"first_failure_messages\": [";
  for (std::size_t i = 0; i < failureMessages.size(); ++i) {
    if (i) json << ", "; json << quoted(failureMessages[i]);
  }
  json << "]\n}\n";
  json.close();
  if (!json) { std::cerr << "Could not finish JSON output.\n"; return 2; }
  std::cout << std::setprecision(9) << "SUMMARY mode=" << (config.gridLooping ? "dynamic" : "fixed")
            << " width=" << width << " coherent_kernel=" << config.coherentKernel
            << " shared_tile_size=" << config.sharedTileSize << " quick=" << quick
            << " fixtures=" << fixtures.size()
            << " continuation_steps=" << continuationSteps
            << " gpu_neighbor_pair_checks=" << maskChecks
            << " max_position_error=" << maxPosError
            << " max_velocity_error=" << maxVelError
            << " failures=" << failures << '\n';
  return failures ? 1 : 0;
}
