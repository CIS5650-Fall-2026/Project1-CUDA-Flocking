#include "kernel.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr float kRule1DistanceSquared = 25.0f;
constexpr float kRule2DistanceSquared = 9.0f;
constexpr float kRule3DistanceSquared = 25.0f;
constexpr float kRule1Scale = 0.01f;
constexpr float kRule2Scale = 0.1f;
constexpr float kRule3Scale = 0.1f;
constexpr float kMaxSpeed = 1.0f;
constexpr float kSceneScale = 100.0f;

class TestFailure : public std::runtime_error {
public:
    explicit TestFailure(const std::string& message) : std::runtime_error(message) {}
};

[[noreturn]] void fail(const std::string& message) {
    throw TestFailure(message);
}

void require(bool condition, const std::string& message) {
    if (!condition) {
        fail(message);
    }
}

std::string implementationName(Boids::Implementation implementation) {
    switch (implementation) {
    case Boids::Implementation::Naive:
        return "naive";
    case Boids::Implementation::Scattered:
        return "scattered";
    case Boids::Implementation::Coherent:
        return "coherent";
    case Boids::Implementation::Shared:
        return "shared";
    }
    return "invalid-implementation";
}

std::string searchName(Boids::SearchMethod search) {
    switch (search) {
    case Boids::SearchMethod::Fixed:
        return "fixed";
    case Boids::SearchMethod::Bounded:
        return "bounded";
    }
    return "invalid-search";
}

Boids::SimulationConfig makeConfig(Boids::SearchMethod search,
                                   float cellWidth,
                                   int blockSize = 32,
                                   unsigned seed = 17,
                                   bool profile = false) {
    Boids::SimulationConfig config;
    config.blockSize = blockSize;
    config.cellWidth = cellWidth;
    config.seed = seed;
    config.search = search;
    config.profile = profile;
    return config;
}

std::string configName(const Boids::SimulationConfig& config) {
    std::ostringstream stream;
    stream << searchName(config.search) << "-width" << config.cellWidth
           << "-block" << config.blockSize;
    return stream.str();
}

std::string vecString(const glm::vec3& value) {
    std::ostringstream stream;
    stream << std::setprecision(9) << '(' << value.x << ", " << value.y << ", "
           << value.z << ')';
    return stream.str();
}

float component(const glm::vec3& value, int axis) {
    switch (axis) {
    case 0:
        return value.x;
    case 1:
        return value.y;
    default:
        return value.z;
    }
}

const char* componentName(int axis) {
    static const char* names[] = {"x", "y", "z"};
    return names[axis];
}

bool almostEqual(float actual, float expected, float absoluteTolerance,
                 float relativeTolerance) {
    if (!std::isfinite(actual) || !std::isfinite(expected)) {
        return false;
    }
    const float scale = std::max(std::fabs(actual), std::fabs(expected));
    return std::fabs(actual - expected) <= absoluteTolerance + relativeTolerance * scale;
}

void expectVecNear(const std::string& label,
                   const glm::vec3& actual,
                   const glm::vec3& expected,
                   float absoluteTolerance,
                   float relativeTolerance) {
    for (int axis = 0; axis < 3; ++axis) {
        const float actualComponent = component(actual, axis);
        const float expectedComponent = component(expected, axis);
        if (!almostEqual(actualComponent, expectedComponent, absoluteTolerance,
                         relativeTolerance)) {
            std::ostringstream stream;
            stream << label << " component " << componentName(axis) << " expected "
                   << expectedComponent << " but got " << actualComponent << " (expected vec "
                   << vecString(expected) << ", actual vec " << vecString(actual) << ')';
            fail(stream.str());
        }
    }
}

struct HostState {
    std::vector<glm::vec3> positions;
    std::vector<glm::vec3> velocities;
};

struct RawSimulationState {
    std::vector<glm::vec3> positions;
    std::vector<glm::vec3> velocities;
    std::vector<int> ids;
};

struct MeasuredErrors {
    float maximumPosition = 0.0f;
    float maximumVelocity = 0.0f;
    std::string positionContext;
    std::string velocityContext;
};

MeasuredErrors g_measuredErrors;

void recordError(float error, float& maximum, std::string& context,
                 const std::string& candidateContext) {
    if (std::isfinite(error) && error > maximum) {
        maximum = error;
        context = candidateContext;
    }
}

void wrapCoordinate(float& coordinate) {
    if (coordinate < -kSceneScale) {
        coordinate = kSceneScale;
    }
    if (coordinate > kSceneScale) {
        coordinate = -kSceneScale;
    }
}

// This is intentionally independent of the uniform-grid implementation. It visits every
// pair in stable-ID order and reads only the immutable state from the start of the step.
void stepCpuOracle(HostState& state, float dt) {
    require(state.positions.size() == state.velocities.size(),
            "CPU oracle received mismatched position and velocity counts");

    const std::size_t count = state.positions.size();
    const std::vector<glm::vec3> oldPositions = state.positions;
    const std::vector<glm::vec3> oldVelocities = state.velocities;
    std::vector<glm::vec3> newVelocities(count, glm::vec3(0.0f));

    for (std::size_t self = 0; self < count; ++self) {
        glm::vec3 cohesionSum(0.0f);
        glm::vec3 separationSum(0.0f);
        glm::vec3 alignmentSum(0.0f);
        int cohesionCount = 0;
        int alignmentCount = 0;

        for (std::size_t neighbor = 0; neighbor < count; ++neighbor) {
            if (neighbor == self) {
                continue;
            }

            const glm::vec3 offset = oldPositions[neighbor] - oldPositions[self];
            const float distanceSquared = glm::dot(offset, offset);
            if (distanceSquared < kRule1DistanceSquared) {
                cohesionSum += oldPositions[neighbor];
                ++cohesionCount;
            }
            if (distanceSquared < kRule2DistanceSquared) {
                separationSum -= offset;
            }
            if (distanceSquared < kRule3DistanceSquared) {
                alignmentSum += oldVelocities[neighbor];
                ++alignmentCount;
            }
        }

        glm::vec3 velocity = oldVelocities[self];
        if (cohesionCount != 0) {
            const glm::vec3 perceivedCenter = cohesionSum / static_cast<float>(cohesionCount);
            velocity += (perceivedCenter - oldPositions[self]) * kRule1Scale;
        }
        velocity += separationSum * kRule2Scale;
        if (alignmentCount != 0) {
            // Assignment semantics deliberately add the neighbors' mean velocity. The
            // boid's own velocity is not subtracted from this alignment contribution.
            velocity += (alignmentSum / static_cast<float>(alignmentCount)) * kRule3Scale;
        }

        const float speedSquared = glm::dot(velocity, velocity);
        if (speedSquared > kMaxSpeed * kMaxSpeed) {
            velocity *= kMaxSpeed / std::sqrt(speedSquared);
        }
        newVelocities[self] = velocity;
    }

    for (std::size_t index = 0; index < count; ++index) {
        glm::vec3 position = oldPositions[index] + newVelocities[index] * dt;
        wrapCoordinate(position.x);
        wrapCoordinate(position.y);
        wrapCoordinate(position.z);
        state.positions[index] = position;
        state.velocities[index] = newVelocities[index];
    }
}

RawSimulationState readRawState() {
    RawSimulationState state;
    Boids::getSimulationState(state.positions, state.velocities, state.ids);
    require(state.positions.size() == state.velocities.size(),
            "getSimulationState returned mismatched position and velocity counts");
    require(state.positions.size() == state.ids.size(),
            "getSimulationState returned mismatched state and ID counts");
    return state;
}

void expectSimulationMatches(const std::string& label,
                             const HostState& expected,
                             float absoluteTolerance,
                             float relativeTolerance) {
    const RawSimulationState actual = readRawState();
    const std::size_t count = expected.positions.size();
    require(expected.velocities.size() == count,
            label + ": expected-state arrays have different lengths");
    require(actual.positions.size() == count,
            label + ": GPU state count differs from CPU oracle count");

    std::vector<bool> sawId(count, false);
    for (std::size_t physicalIndex = 0; physicalIndex < count; ++physicalIndex) {
        const int id = actual.ids[physicalIndex];
        if (id < 0 || static_cast<std::size_t>(id) >= count) {
            std::ostringstream stream;
            stream << label << ": physical index " << physicalIndex
                   << " has out-of-range persistent ID " << id;
            fail(stream.str());
        }
        if (sawId[static_cast<std::size_t>(id)]) {
            std::ostringstream stream;
            stream << label << ": persistent ID " << id << " appeared more than once";
            fail(stream.str());
        }
        sawId[static_cast<std::size_t>(id)] = true;

        const std::string idLabel = label + ", ID " + std::to_string(id);
        for (int axis = 0; axis < 3; ++axis) {
            recordError(std::fabs(component(actual.positions[physicalIndex], axis) -
                                  component(expected.positions[static_cast<std::size_t>(id)],
                                            axis)),
                        g_measuredErrors.maximumPosition,
                        g_measuredErrors.positionContext,
                        idLabel + " position " + componentName(axis));
            recordError(std::fabs(component(actual.velocities[physicalIndex], axis) -
                                  component(expected.velocities[static_cast<std::size_t>(id)],
                                            axis)),
                        g_measuredErrors.maximumVelocity,
                        g_measuredErrors.velocityContext,
                        idLabel + " velocity " + componentName(axis));
        }
        expectVecNear(idLabel + " position", actual.positions[physicalIndex],
                      expected.positions[static_cast<std::size_t>(id)], absoluteTolerance,
                      relativeTolerance);
        expectVecNear(idLabel + " velocity", actual.velocities[physicalIndex],
                      expected.velocities[static_cast<std::size_t>(id)], absoluteTolerance,
                      relativeTolerance);
    }
}

void expectRawStateUnchanged(const std::string& label,
                             const RawSimulationState& before,
                             const RawSimulationState& after) {
    require(before.ids == after.ids, label + ": persistent-ID order changed");
    require(before.positions.size() == after.positions.size(), label + ": state size changed");
    require(before.velocities.size() == after.velocities.size(), label + ": state size changed");
    for (std::size_t index = 0; index < before.positions.size(); ++index) {
        expectVecNear(label + " position at physical index " + std::to_string(index),
                      after.positions[index], before.positions[index], 0.0f, 0.0f);
        expectVecNear(label + " velocity at physical index " + std::to_string(index),
                      after.velocities[index], before.velocities[index], 0.0f, 0.0f);
    }
}

class EndSimulationOnExit {
public:
    EndSimulationOnExit() = default;
    EndSimulationOnExit(const EndSimulationOnExit&) = delete;
    EndSimulationOnExit& operator=(const EndSimulationOnExit&) = delete;

    ~EndSimulationOnExit() {
        try {
            Boids::endSimulation();
        } catch (...) {
            // Never mask the test's original exception during stack unwinding.
        }
    }
};

void cleanupNoThrow() {
    try {
        Boids::endSimulation();
    } catch (...) {
    }
}

template <typename Callable>
void expectThrows(const std::string& label, Callable&& callable) {
    try {
        callable();
    } catch (const std::exception& error) {
        require(error.what() != nullptr && std::string(error.what()).size() != 0,
                label + ": exception did not contain an explanatory message");
        return;
    } catch (...) {
        fail(label + ": threw a non-std::exception value");
    }
    fail(label + ": expected an exception, but the call succeeded");
}

const std::array<Boids::Implementation, 4> kImplementations = {
    Boids::Implementation::Naive,
    Boids::Implementation::Scattered,
    Boids::Implementation::Coherent,
    Boids::Implementation::Shared,
};

std::vector<Boids::SimulationConfig> searchMatrixConfigs() {
    return {
        makeConfig(Boids::SearchMethod::Fixed, 5.0f),
        makeConfig(Boids::SearchMethod::Fixed, 10.0f),
        makeConfig(Boids::SearchMethod::Bounded, 5.0f),
        makeConfig(Boids::SearchMethod::Bounded, 10.0f),
        makeConfig(Boids::SearchMethod::Bounded, 7.5f),
    };
}

void stepUsingWrapper(Boids::Implementation implementation, float dt) {
    switch (implementation) {
    case Boids::Implementation::Naive:
        Boids::stepSimulationNaive(dt);
        return;
    case Boids::Implementation::Scattered:
        Boids::stepSimulationScatteredGrid(dt);
        return;
    case Boids::Implementation::Coherent:
        Boids::stepSimulationCoherentGrid(dt);
        return;
    case Boids::Implementation::Shared:
        Boids::stepSimulationSharedGrid(dt);
        return;
    }
    fail("stepUsingWrapper received an invalid implementation");
}

void runOneStepCase(const std::string& caseName,
                    const HostState& initial,
                    Boids::Implementation implementation,
                    const Boids::SimulationConfig& config,
                    float dt,
                    float absoluteTolerance,
                    bool useWrapper = false) {
    EndSimulationOnExit cleanup;
    Boids::initSimulation(static_cast<int>(initial.positions.size()), config);
    Boids::setSimulationState(initial.positions, initial.velocities);

    HostState expected = initial;
    stepCpuOracle(expected, dt);
    if (useWrapper) {
        stepUsingWrapper(implementation, dt);
    } else {
        Boids::stepSimulation(implementation, dt);
    }

    const std::string label = caseName + ", " + implementationName(implementation) + ", "
                              + configName(config);
    expectSimulationMatches(label, expected, absoluteTolerance, 1.0e-6f);
}

HostState makeGridBoundaryFixture() {
    HostState state;
    state.positions = {
        glm::vec3(1.0f, -80.0f, -80.0f),
        glm::vec3(-3.5f, -80.0f, -80.0f),       // lower-half face neighbor
        glm::vec3(9.0f, -62.0f, -62.0f),
        glm::vec3(13.5f, -62.0f, -62.0f),       // upper-half face neighbor
        glm::vec3(1.0f, 1.0f, -40.0f),
        glm::vec3(-2.0f, -2.0f, -40.0f),        // edge neighbor
        glm::vec3(1.0f, 1.0f, 1.0f),
        glm::vec3(-1.0f, -1.0f, -1.0f),         // corner neighbor
        glm::vec3(4.8f, 4.8f, 30.0f),
        glm::vec3(5.2f, 5.2f, 30.0f),           // crosses width-5 x/y boundaries
        glm::vec3(-30.0f, 55.0f, 20.0f),
        glm::vec3(-25.0f, 55.0f, 20.0f),        // exactly rule radius 5
        glm::vec3(25.0f, 55.0f, 20.0f),
        glm::vec3(28.0f, 55.0f, 20.0f),         // exactly separation radius 3
        glm::vec3(-70.0f, 20.0f, 60.0f),
        glm::vec3(-70.0f, 20.0f, 60.0f),        // distinct coincident boids
        glm::vec3(95.0f, -95.0f, 95.0f),        // sparse cells and clamped edge cells
        glm::vec3(-100.0f, 100.0f, -100.0f),
        glm::vec3(100.0f, -100.0f, 100.0f),
    };

    state.velocities.reserve(state.positions.size());
    for (std::size_t index = 0; index < state.positions.size(); ++index) {
        const int signedIndex = static_cast<int>(index);
        state.velocities.emplace_back(
            0.035f * static_cast<float>((signedIndex % 5) - 2),
            0.025f * static_cast<float>(((signedIndex * 3) % 7) - 3),
            0.030f * static_cast<float>(((signedIndex * 5) % 9) - 4));
    }
    return state;
}

HostState makeFloatGridPlaneRegressionFixture() {
    const float negativeInfinity = -std::numeric_limits<float>::infinity();
    HostState state;
    state.positions = {
        // Width 5: the second value is the representable float immediately below -40.
        glm::vec3(-45.0f, 72.0f, 61.0f),
        glm::vec3(std::nextafter(-40.0f, negativeInfinity), 72.0f, 61.0f),
        // Width 10: both values previously straddled an incorrectly rounded grid plane.
        glm::vec3(-25.000001907348633f, 41.0f, -73.0f),
        glm::vec3(-20.000003814697266f, 41.0f, -73.0f),
        // Width 7.5 bounded search had the analogous translated-plane failure.
        glm::vec3(-27.500001907348633f, -67.0f, 38.0f),
        glm::vec3(-22.500003814697266f, -67.0f, 38.0f),
    };
    state.velocities = {
        glm::vec3(0.0f), glm::vec3(0.40f, 0.0f, 0.0f),
        glm::vec3(0.0f), glm::vec3(0.30f, 0.0f, 0.0f),
        glm::vec3(0.0f), glm::vec3(-0.20f, 0.0f, 0.0f),
    };
    return state;
}

struct PlaneBracket {
    float below;
    float above;
};

double exactGridPlaneForTest(float cellWidth, int coordinate) {
    const double halfSide =
        std::floor(static_cast<double>(kSceneScale) /
                   static_cast<double>(cellWidth)) + 1.0;
    const float minimum =
        -(cellWidth * static_cast<float>(halfSide));
    return static_cast<double>(minimum) +
           static_cast<double>(coordinate) * static_cast<double>(cellWidth);
}

PlaneBracket floatsAroundExactPlane(double plane) {
    const float negativeInfinity = -std::numeric_limits<float>::infinity();
    const float positiveInfinity = std::numeric_limits<float>::infinity();
    const float rounded = static_cast<float>(plane);
    float below = rounded;
    float above = rounded;
    if (static_cast<double>(below) >= plane) {
        below = std::nextafter(below, negativeInfinity);
    }
    if (static_cast<double>(above) <= plane) {
        above = std::nextafter(above, positiveInfinity);
    }
    require(static_cast<double>(below) < plane &&
                static_cast<double>(above) > plane,
            "failed to bracket an exact grid plane with adjacent floats");
    return {below, above};
}

glm::vec3 acceptedPointNearTangent(const glm::vec3& cellPoint,
                                   const glm::vec3& nominalDelta) {
    glm::vec3 point = cellPoint - nominalDelta;
    const auto moveOneUlpTowardCell = [&] {
        if (nominalDelta.x != 0.0f) {
            point.x = std::nextafter(point.x, cellPoint.x);
        }
        if (nominalDelta.y != 0.0f) {
            point.y = std::nextafter(point.y, cellPoint.y);
        }
        if (nominalDelta.z != 0.0f) {
            point.z = std::nextafter(point.z, cellPoint.z);
        }
    };

    // Four ULPs keep the pair close to its face/edge/corner tangency while
    // leaving enough room that host/device norm association cannot change it
    // back into a strict-radius exclusion.
    for (int step = 0; step < 4; ++step) {
        moveOneUlpTowardCell();
    }
    int extraSteps = 0;
    while (glm::dot(cellPoint - point, cellPoint - point) >=
               kRule1DistanceSquared &&
           extraSteps < 16) {
        moveOneUlpTowardCell();
        ++extraSteps;
    }
    const float distanceSquared = glm::dot(cellPoint - point, cellPoint - point);
    require(distanceSquared < kRule1DistanceSquared && distanceSquared > 24.9f,
            "failed to construct an accepted point near radius 5");
    return point;
}

HostState makeDirectedBoundedPlaneFixture(float cellWidth) {
    HostState state;
    int pair = 0;
    const auto appendPair = [&](const glm::vec3& first, const glm::vec3& second) {
        state.positions.push_back(first);
        state.positions.push_back(second);
        const float phase = 0.01f * static_cast<float>(pair + 1);
        state.velocities.emplace_back(phase, -0.5f * phase, 0.25f * phase);
        state.velocities.emplace_back(0.20f + phase, 0.03f * phase, -0.02f * phase);
        ++pair;
    };

    // Adjacent floats on opposite sides of a double-exact, non-binary plane.
    const PlaneBracket bracket =
        floatsAroundExactPlane(exactGridPlaneForTest(cellWidth, 4));
    appendPair(glm::vec3(bracket.below, -92.0f, -92.0f),
               glm::vec3(bracket.above, -92.0f, -92.0f));

    // Accepted pairs just inside face tangencies, in both plane directions.
    const PlaneBracket lowerFace =
        floatsAroundExactPlane(exactGridPlaneForTest(cellWidth, 8));
    const glm::vec3 lowerFaceCellPoint(lowerFace.above, -65.0f, -65.0f);
    appendPair(acceptedPointNearTangent(lowerFaceCellPoint,
                                        glm::vec3(5.0f, 0.0f, 0.0f)),
               lowerFaceCellPoint);

    const PlaneBracket upperFace =
        floatsAroundExactPlane(exactGridPlaneForTest(cellWidth, 20));
    const glm::vec3 upperFaceCellPoint(upperFace.below, -65.0f, -30.0f);
    appendPair(acceptedPointNearTangent(upperFaceCellPoint,
                                        glm::vec3(-5.0f, 0.0f, 0.0f)),
               upperFaceCellPoint);

    // The target lies just inside two lower planes; (3,4,0) approaches an edge
    // tangency from within the strict radius.
    const PlaneBracket edgeX =
        floatsAroundExactPlane(exactGridPlaneForTest(cellWidth, 13));
    const PlaneBracket edgeY =
        floatsAroundExactPlane(exactGridPlaneForTest(cellWidth, 14));
    const glm::vec3 edgeCellPoint(edgeX.above, edgeY.above, 15.0f);
    appendPair(acceptedPointNearTangent(edgeCellPoint,
                                        glm::vec3(3.0f, 4.0f, 0.0f)),
               edgeCellPoint);

    // Three upper planes meet at the target cell corner. 3^2 + 3^2 + 7 = 25;
    // moving the source a few ULPs inward makes this a detectable near-tangent
    // neighbor while exercising all three conservative upper planes.
    const PlaneBracket cornerX =
        floatsAroundExactPlane(exactGridPlaneForTest(cellWidth, 22));
    const PlaneBracket cornerY =
        floatsAroundExactPlane(exactGridPlaneForTest(cellWidth, 21));
    const PlaneBracket cornerZ =
        floatsAroundExactPlane(exactGridPlaneForTest(cellWidth, 20));
    const glm::vec3 cornerCellPoint(cornerX.below, cornerY.below, cornerZ.below);
    appendPair(acceptedPointNearTangent(
                   cornerCellPoint,
                   glm::vec3(-3.0f, -3.0f, -std::sqrt(7.0f))),
               cornerCellPoint);

    return state;
}

HostState makeDenseBoundaryFixture(float boundary) {
    HostState state;

    const auto appendCluster = [&state](int count, const glm::vec3& center, int phase) {
        for (int index = 0; index < count; ++index) {
            const float dx = 0.008f * static_cast<float>((index % 7) - 3);
            const float dy = 0.009f * static_cast<float>(((index * 3) % 11) - 5);
            const float dz = 0.007f * static_cast<float>(((index * 5) % 13) - 6);
            state.positions.push_back(center + glm::vec3(dx, dy, dz));
            state.velocities.emplace_back(
                0.018f * static_cast<float>(((index + phase) % 9) - 4),
                0.015f * static_cast<float>(((index * 2 + phase) % 11) - 5),
                0.012f * static_cast<float>(((index * 4 + phase) % 13) - 6));
        }
    };

    // With a 32-target task tile these produce 3 and 2 source tasks. Each also serves as a
    // neighbor cell with more than one shared-memory tile, and both final tiles are partial.
    appendCluster(65, glm::vec3(boundary - 0.30f, 10.4f, 20.4f), 1);
    appendCluster(47, glm::vec3(boundary + 0.30f, 10.4f, 20.4f), 4);
    appendCluster(17, glm::vec3(-42.0f, -42.0f, -42.0f), 7);

    // A run of well-separated singleton cells ensures empty ranges and sparse occupancy are
    // present in the same schedule as the dense cells.
    for (int index = 0; index < 9; ++index) {
        state.positions.emplace_back(-90.0f + 15.0f * static_cast<float>(index), 82.0f,
                                     -82.0f);
        state.velocities.emplace_back(0.01f * static_cast<float>(index - 4), -0.02f,
                                      0.015f);
    }
    return state;
}

HostState makePackedCapacityFixture() {
    constexpr int denseCount = 513;
    constexpr int count = denseCount + 1;
    HostState state;
    state.positions.assign(denseCount, glm::vec3(25.0f, 25.0f, 25.0f));
    // This populated adjacent cell is outside every dense target's radius, so
    // the warp-wide cell predicate can skip it without loading its source tile.
    state.positions.emplace_back(-25.0f, 25.0f, 25.0f);
    state.velocities.reserve(count);
    for (int index = 0; index < count; ++index) {
        // Power-of-two fractions keep the dense alignment sums insensitive to
        // coherent reordering while giving every boid a distinct small velocity.
        state.velocities.emplace_back(
            static_cast<float>((index % 17) - 8) / 1024.0f,
            static_cast<float>((index % 19) - 9) / 1024.0f,
            static_cast<float>((index % 23) - 11) / 1024.0f);
    }
    return state;
}

HostState makeTrajectoryFixture() {
    HostState state;
    for (int index = 0; index < 48; ++index) {
        const int cluster = index % 4;
        const glm::vec3 center(
            cluster == 0 ? -55.0f : (cluster == 1 ? -12.0f : (cluster == 2 ? 27.0f : 68.0f)),
            cluster == 0 ? 45.0f : (cluster == 1 ? -35.0f : (cluster == 2 ? 8.0f : -62.0f)),
            cluster == 0 ? -22.0f : (cluster == 1 ? 50.0f : (cluster == 2 ? -68.0f : 25.0f)));
        const float dx = 0.42f * static_cast<float>(((index * 7) % 9) - 4);
        const float dy = 0.37f * static_cast<float>(((index * 5) % 11) - 5);
        const float dz = 0.31f * static_cast<float>(((index * 3) % 13) - 6);
        state.positions.push_back(center + glm::vec3(dx, dy, dz));
        state.velocities.emplace_back(
            0.025f * static_cast<float>(((index * 2) % 9) - 4),
            0.020f * static_cast<float>(((index * 5) % 11) - 5),
            0.018f * static_cast<float>(((index * 7) % 13) - 6));
    }
    return state;
}

void testKnownRuleValues() {
    HostState twoBoids;
    twoBoids.positions = {glm::vec3(-1.0f, 0.0f, 0.0f), glm::vec3(1.0f, 0.0f, 0.0f)};
    twoBoids.velocities = {glm::vec3(0.0f), glm::vec3(0.5f, 0.0f, 0.0f)};

    HostState expected = twoBoids;
    expected.velocities = {glm::vec3(-0.13f, 0.0f, 0.0f),
                           glm::vec3(0.68f, 0.0f, 0.0f)};

    HostState oracle = twoBoids;
    stepCpuOracle(oracle, 0.0f);
    expectVecNear("known rule value, boid 0", oracle.velocities[0], expected.velocities[0],
                  1.0e-6f, 1.0e-6f);
    expectVecNear("known rule value, boid 1", oracle.velocities[1], expected.velocities[1],
                  1.0e-6f, 1.0e-6f);

    const Boids::SimulationConfig config =
        makeConfig(Boids::SearchMethod::Bounded, 7.5f, 32);
    for (const Boids::Implementation implementation : kImplementations) {
        EndSimulationOnExit cleanup;
        Boids::initSimulation(2, config);
        Boids::setSimulationState(twoBoids.positions, twoBoids.velocities);
        Boids::stepSimulation(implementation, 0.0f);
        expectSimulationMatches("known explicit rules, " + implementationName(implementation),
                                expected, 1.0e-5f, 1.0e-6f);
        Boids::endSimulation();
    }

    // Two symmetric neighbors isolate the alignment average: (0.4 + 0.2) / 2 * 0.1.
    // Using the sum would produce 0.06, while subtracting the self velocity would produce
    // 0.02. The assignment's result is old velocity 0.1 plus 0.03, or 0.13.
    HostState alignmentMean;
    alignmentMean.positions = {glm::vec3(0.0f, 0.0f, 0.0f),
                               glm::vec3(4.0f, 0.0f, 0.0f),
                               glm::vec3(-4.0f, 0.0f, 0.0f)};
    alignmentMean.velocities = {glm::vec3(0.1f, 0.0f, 0.0f),
                                glm::vec3(0.4f, 0.0f, 0.0f),
                                glm::vec3(0.2f, 0.0f, 0.0f)};
    HostState alignmentExpected = alignmentMean;
    alignmentExpected.velocities = {glm::vec3(0.13f, 0.0f, 0.0f),
                                    glm::vec3(0.37f, 0.0f, 0.0f),
                                    glm::vec3(0.25f, 0.0f, 0.0f)};
    HostState alignmentOracle = alignmentMean;
    stepCpuOracle(alignmentOracle, 0.0f);
    for (std::size_t index = 0; index < alignmentExpected.velocities.size(); ++index) {
        expectVecNear("known alignment mean, ID " + std::to_string(index),
                      alignmentOracle.velocities[index], alignmentExpected.velocities[index],
                      1.0e-6f, 1.0e-6f);
    }
    for (const Boids::Implementation implementation : kImplementations) {
        EndSimulationOnExit cleanup;
        Boids::initSimulation(3, config);
        Boids::setSimulationState(alignmentMean.positions, alignmentMean.velocities);
        Boids::stepSimulation(implementation, 0.0f);
        expectSimulationMatches("explicit alignment mean, "
                                    + implementationName(implementation),
                                alignmentExpected, 1.0e-5f, 1.0e-6f);
        Boids::endSimulation();
    }

    // At distance exactly 5 neither cohesion nor alignment applies. At distance exactly 3,
    // separation is excluded but cohesion still contributes 0.03 along the pair axis.
    HostState strictRadii;
    strictRadii.positions = {
        glm::vec3(0.0f, 0.0f, 0.0f), glm::vec3(5.0f, 0.0f, 0.0f),
        glm::vec3(30.0f, 0.0f, 0.0f), glm::vec3(33.0f, 0.0f, 0.0f),
    };
    strictRadii.velocities.assign(4, glm::vec3(0.0f));
    HostState strictExpected = strictRadii;
    strictExpected.velocities[2].x = 0.03f;
    strictExpected.velocities[3].x = -0.03f;
    for (const Boids::Implementation implementation : kImplementations) {
        runOneStepCase("strict squared-distance thresholds", strictRadii, implementation,
                       makeConfig(Boids::SearchMethod::Fixed, 5.0f), 0.0f, 1.0e-5f);
        EndSimulationOnExit cleanup;
        Boids::initSimulation(4, makeConfig(Boids::SearchMethod::Fixed, 5.0f));
        Boids::setSimulationState(strictRadii.positions, strictRadii.velocities);
        Boids::stepSimulation(implementation, 0.0f);
        expectSimulationMatches("explicit strict-radius result, "
                                    + implementationName(implementation),
                                strictExpected, 1.0e-5f, 1.0e-6f);
        Boids::endSimulation();
    }

    // Coincident boids are distinct neighbors: identity, rather than zero distance, excludes
    // self. The first boid must receive 0.1 times the second boid's velocity.
    HostState coincident;
    coincident.positions.assign(2, glm::vec3(-35.0f, 12.0f, 4.0f));
    coincident.velocities = {glm::vec3(0.0f), glm::vec3(0.4f, 0.0f, 0.0f)};
    HostState coincidentExpected = coincident;
    coincidentExpected.velocities[0].x = 0.04f;
    for (const Boids::Implementation implementation : kImplementations) {
        EndSimulationOnExit cleanup;
        Boids::initSimulation(2, config);
        Boids::setSimulationState(coincident.positions, coincident.velocities);
        Boids::stepSimulation(implementation, 0.0f);
        expectSimulationMatches("distinct coincident boids, "
                                    + implementationName(implementation),
                                coincidentExpected, 1.0e-5f, 1.0e-6f);
        Boids::endSimulation();
    }
}

void testAllModesAndSearchConfigurations() {
    const HostState initial = makeGridBoundaryFixture();
    for (const Boids::SimulationConfig& config : searchMatrixConfigs()) {
        for (const Boids::Implementation implementation : kImplementations) {
            runOneStepCase("all-mode search matrix", initial, implementation, config, 0.2f,
                           1.0e-5f);
        }
    }
}

void testFloatGridPlaneRegressions() {
    const HostState initial = makeFloatGridPlaneRegressionFixture();
    for (const Boids::SimulationConfig& config : searchMatrixConfigs()) {
        for (const Boids::Implementation implementation : kImplementations) {
            runOneStepCase("nextafter grid-plane regression", initial, implementation,
                           config, 0.0f, 1.0e-5f);
        }
    }
}

void testDirectedBoundedNonBinaryPlaneTangencies() {
    for (const float cellWidth : {7.7f, 6.3f}) {
        const HostState initial = makeDirectedBoundedPlaneFixture(cellWidth);
        const Boids::SimulationConfig config =
            makeConfig(Boids::SearchMethod::Bounded, cellWidth, 32);
        for (const Boids::Implementation implementation : kImplementations) {
            runOneStepCase("directed bounded non-binary plane/tangency regression",
                           initial, implementation, config, 0.0f, 1.0e-5f);
        }
    }
}

void testSharedFaceEdgeCornerSearch() {
    const HostState initial = makeGridBoundaryFixture();
    for (const Boids::SimulationConfig& config : searchMatrixConfigs()) {
        runOneStepCase("shared face-edge-corner search", initial,
                       Boids::Implementation::Shared, config, 0.17f, 1.0e-5f);
    }
}

void testSharedDenseFixedWidth5() {
    const HostState initial = makeDenseBoundaryFixture(5.0f);
    runOneStepCase("shared dense/unequal/partial tiles", initial,
                   Boids::Implementation::Shared,
                   makeConfig(Boids::SearchMethod::Fixed, 5.0f, 32), 0.125f, 2.0e-5f);
}

void testSharedDenseBoundedWidth7Point5() {
    const HostState initial = makeDenseBoundaryFixture(7.5f);
    runOneStepCase("shared warp-packed bounded dense/unequal/partial tiles", initial,
                   Boids::Implementation::Shared,
                   makeConfig(Boids::SearchMethod::Bounded, 7.5f, 128), 0.125f, 2.0e-5f);
}

void testSharedPackedTaskCapacityBound() {
    // Width 250 creates 2^3=8 grid cells. The 513-boid dense cell produces 17
    // tasks with a one-boid final task; the distant singleton adds one task.
    // For N=514, packed capacity is 8+floor(514/32)=24, while the old B128
    // capacity would be only 8+floor(514/128)=12 for 18 actual tasks.
    constexpr int expectedTaskCapacity = 8 + 514 / 32;
    constexpr int expectedVelocityBlocks =
        (expectedTaskCapacity + (128 / 32) - 1) / (128 / 32);
    static_assert(expectedTaskCapacity == 24 && expectedVelocityBlocks == 6,
                  "packed task-capacity fixture arithmetic changed");

    const HostState initial = makePackedCapacityFixture();
    HostState expected = initial;
    stepCpuOracle(expected, 0.0f);

    EndSimulationOnExit cleanup;
    Boids::initSimulation(
        static_cast<int>(initial.positions.size()),
        makeConfig(Boids::SearchMethod::Bounded, 250.0f, 128));
    Boids::setSimulationState(initial.positions, initial.velocities);
    Boids::stepSimulation(Boids::Implementation::Shared, 0.0f);
    expectSimulationMatches("shared packed nontrivial task capacity", expected,
                            1.0e-6f, 1.0e-6f);
    require(Boids::lastVelocityBlockCount() == expectedVelocityBlocks,
            "shared packed nontrivial capacity launched the wrong block count");
}

void testSharedBlockSizes() {
    const HostState boundaryFixture = makeGridBoundaryFixture();
    for (const int blockSize : {32, 64, 96, 128, 256, 512, 1024}) {
        runOneStepCase("shared block-size coverage", boundaryFixture,
                       Boids::Implementation::Shared,
                       makeConfig(Boids::SearchMethod::Bounded, 7.5f, blockSize), 0.09f,
                       1.0e-5f);
    }

    // Sub-warp and non-warp-multiple blocks retain the block-cooperative fallback.
    // Dense neighboring cells exercise repeated and partial shared-memory tiles there.
    const HostState denseFixture = makeDenseBoundaryFixture(5.0f);
    for (const int blockSize : {16, 48}) {
        runOneStepCase("shared fallback block dense tiles", denseFixture,
                       Boids::Implementation::Shared,
                       makeConfig(Boids::SearchMethod::Fixed, 5.0f, blockSize), 0.09f,
                       2.0e-5f);
    }
}

void testZeroAndSingleton() {
    {
        EndSimulationOnExit cleanup;
        Boids::initSimulation(0, makeConfig(Boids::SearchMethod::Bounded, 7.5f));
        Boids::setSimulationState({}, {});
        for (const Boids::Implementation implementation : kImplementations) {
            Boids::stepSimulation(implementation, 0.25f);
            const RawSimulationState state = readRawState();
            require(state.positions.empty() && state.velocities.empty() && state.ids.empty(),
                    "N=0 did not remain an empty simulation for "
                        + implementationName(implementation));
        }
    }

    HostState singleton;
    singleton.positions = {glm::vec3(8.0f, -9.0f, 10.0f)};
    singleton.velocities = {glm::vec3(0.2f, -0.1f, 0.3f)};
    for (const Boids::Implementation implementation : kImplementations) {
        runOneStepCase("singleton has no neighbors", singleton, implementation,
                       makeConfig(Boids::SearchMethod::Fixed, 10.0f), 0.5f, 1.0e-6f);
    }
}

void testVelocityBlockCountMetadata() {
    cleanupNoThrow();
    require(Boids::lastVelocityBlockCount() == 0,
            "velocity block count was not zero after endSimulation");

    const HostState initial = makeGridBoundaryFixture();
    const int count = static_cast<int>(initial.positions.size());
    const Boids::SimulationConfig config =
        makeConfig(Boids::SearchMethod::Bounded, 7.5f, 32);
    Boids::initSimulation(count, config);
    require(Boids::lastVelocityBlockCount() == 0,
            "velocity block count was not zero after initSimulation");

    for (const Boids::Implementation implementation : kImplementations) {
        Boids::setSimulationState(initial.positions, initial.velocities);
        Boids::stepSimulation(implementation, 0.0f);
        const int expectedBlocks = implementation == Boids::Implementation::Shared
            ? count // B32 has one task-capacity slot per launched block
            : (count + config.blockSize - 1) / config.blockSize;
        require(Boids::lastVelocityBlockCount() == expectedBlocks,
                "velocity block count mismatch for " + implementationName(implementation));
    }

    Boids::endSimulation();
    require(Boids::lastVelocityBlockCount() == 0,
            "velocity block count was not reset by endSimulation");

    // This fixture is smaller than its grid cell count, so taskCapacity=N for every
    // listed size. Packed multiples of 32 launch ceil(taskCapacity / (B / 32)) blocks;
    // fallback sizes launch one capacity slot per block.
    const std::array<std::pair<int, int>, 9> sharedLaunchCases = {{
        {16, 19}, {32, 19}, {48, 19}, {64, 10}, {96, 7},
        {128, 5}, {256, 3}, {512, 2}, {1024, 1},
    }};
    for (const auto& launchCase : sharedLaunchCases) {
        const int blockSize = launchCase.first;
        Boids::initSimulation(
            count, makeConfig(Boids::SearchMethod::Bounded, 7.5f, blockSize));
        Boids::setSimulationState(initial.positions, initial.velocities);
        Boids::stepSimulation(Boids::Implementation::Shared, 0.0f);
        require(Boids::lastVelocityBlockCount() == launchCase.second,
                "shared velocity block count mismatch for block size "
                    + std::to_string(blockSize));
        Boids::endSimulation();
    }

    Boids::initSimulation(0, config);
    Boids::stepSimulation(Boids::Implementation::Shared, 0.1f);
    require(Boids::lastVelocityBlockCount() == 0,
            "N=0 reported a launched velocity block");
    Boids::endSimulation();
}

void testSpeedClampAndStarterWrap() {
    HostState state;
    state.positions = {glm::vec3(99.75f, -40.0f, 30.0f),
                       glm::vec3(-99.75f, 40.0f, -30.0f),
                       glm::vec3(100.0f, 0.0f, 70.0f),
                       glm::vec3(-100.0f, 0.0f, -70.0f)};
    state.velocities = {glm::vec3(3.0f, 0.0f, 0.0f),
                        glm::vec3(-3.0f, 0.0f, 0.0f),
                        glm::vec3(0.0f), glm::vec3(0.0f)};

    HostState explicitExpected = state;
    explicitExpected.positions[0].x = -100.0f;
    explicitExpected.positions[1].x = 100.0f;
    explicitExpected.velocities[0].x = 1.0f;
    explicitExpected.velocities[1].x = -1.0f;

    HostState oracle = state;
    stepCpuOracle(oracle, 0.5f);
    for (std::size_t index = 0; index < state.positions.size(); ++index) {
        expectVecNear("explicit clamp/wrap oracle position", oracle.positions[index],
                      explicitExpected.positions[index], 1.0e-6f, 1.0e-6f);
        expectVecNear("explicit clamp/wrap oracle velocity", oracle.velocities[index],
                      explicitExpected.velocities[index], 1.0e-6f, 1.0e-6f);
    }

    for (const Boids::Implementation implementation : kImplementations) {
        runOneStepCase("max-speed clamp and starter wrap", state, implementation,
                       makeConfig(Boids::SearchMethod::Bounded, 7.5f), 0.5f, 1.0e-5f);
    }
}

void testOrdinaryEuclideanDistanceIsNotToroidal() {
    HostState state;
    state.positions = {glm::vec3(-99.0f, 12.0f, -8.0f),
                       glm::vec3(99.0f, 12.0f, -8.0f)};
    state.velocities = {glm::vec3(0.0f), glm::vec3(0.4f, 0.0f, 0.0f)};

    // They are two units apart only under a toroidal metric. Ordinary Euclidean distance is
    // 198, so dt=0 must leave both velocities unchanged.
    for (const Boids::Implementation implementation : kImplementations) {
        EndSimulationOnExit cleanup;
        const Boids::SimulationConfig config =
            makeConfig(Boids::SearchMethod::Bounded, 7.5f);
        Boids::initSimulation(2, config);
        Boids::setSimulationState(state.positions, state.velocities);
        Boids::stepSimulation(implementation, 0.0f);
        expectSimulationMatches("ordinary non-toroidal distance, "
                                    + implementationName(implementation),
                                state, 1.0e-6f, 1.0e-6f);
        Boids::endSimulation();
    }
}

void testOutOfDomainGridCoordinateClamping() {
    // setSimulationState accepts every finite position. Grid implementations therefore must
    // clamp floor-derived coordinates before indexing, even for state supplied beyond the
    // starter bounds. Neighbor distance remains ordinary Euclidean distance, not toroidal.
    HostState state;
    // These are deliberately separated by more than radius 5. Each same-sign pair lands in
    // the same fully clamped edge cell without becoming neighbors merely because of the clamp.
    state.positions = {glm::vec3(-130.0f, -20.0f, 10.0f),
                       glm::vec3(-120.0f, -20.0f, 10.0f),
                       glm::vec3(130.0f, 45.0f, -10.0f),
                       glm::vec3(140.0f, 45.0f, -10.0f)};
    state.velocities = {glm::vec3(0.10f, 0.00f, 0.00f),
                        glm::vec3(-0.05f, 0.02f, 0.00f),
                        glm::vec3(0.00f, 0.03f, 0.00f),
                        glm::vec3(0.00f, -0.04f, 0.01f)};

    const std::array<Boids::Implementation, 3> gridImplementations = {
        Boids::Implementation::Scattered,
        Boids::Implementation::Coherent,
        Boids::Implementation::Shared,
    };
    const std::array<Boids::SimulationConfig, 3> configs = {
        makeConfig(Boids::SearchMethod::Fixed, 5.0f),
        makeConfig(Boids::SearchMethod::Fixed, 10.0f),
        makeConfig(Boids::SearchMethod::Bounded, 7.5f),
    };
    for (const Boids::SimulationConfig& config : configs) {
        for (const Boids::Implementation implementation : gridImplementations) {
            runOneStepCase("out-of-domain grid-coordinate clamping", state, implementation,
                           config, 0.0f, 1.0e-5f);
        }
    }
}

void testDeterministicInitialization() {
    const Boids::SimulationConfig firstConfig =
        makeConfig(Boids::SearchMethod::Fixed, 10.0f, 64, 12345);
    const Boids::SimulationConfig otherSeedConfig =
        makeConfig(Boids::SearchMethod::Fixed, 10.0f, 64, 54321);

    RawSimulationState first;
    {
        EndSimulationOnExit cleanup;
        Boids::initSimulation(37, firstConfig);
        first = readRawState();
    }
    RawSimulationState repeated;
    {
        EndSimulationOnExit cleanup;
        Boids::initSimulation(37, firstConfig);
        repeated = readRawState();
    }

    expectRawStateUnchanged("same seed must reproduce initialization", first, repeated);
    for (std::size_t index = 0; index < first.velocities.size(); ++index) {
        expectVecNear("initial velocity is zero", first.velocities[index], glm::vec3(0.0f),
                      0.0f, 0.0f);
        require(first.ids[index] == static_cast<int>(index),
                "initial persistent IDs are not the identity mapping");
    }

    RawSimulationState otherSeed;
    {
        EndSimulationOnExit cleanup;
        Boids::initSimulation(37, otherSeedConfig);
        otherSeed = readRawState();
    }
    bool anyPositionDiffers = false;
    for (std::size_t index = 0; index < first.positions.size(); ++index) {
        if (first.positions[index].x != otherSeed.positions[index].x
            || first.positions[index].y != otherSeed.positions[index].y
            || first.positions[index].z != otherSeed.positions[index].z) {
            anyPositionDiffers = true;
            break;
        }
    }
    require(anyPositionDiffers, "changing the initialization seed changed no positions");
}

void testRepeatedInitAndEnd() {
    Boids::endSimulation();
    Boids::endSimulation();

    Boids::initSimulation(3, makeConfig(Boids::SearchMethod::Fixed, 10.0f, 32, 1));
    require(readRawState().positions.size() == 3,
            "first initialization did not create three boids");

    // Reinitialization without an intervening end must safely replace all buffers and state.
    Boids::initSimulation(5, makeConfig(Boids::SearchMethod::Bounded, 7.5f, 64, 2));
    const RawSimulationState replacement = readRawState();
    require(replacement.positions.size() == 5,
            "repeat initialization did not replace the simulation size");
    for (std::size_t index = 0; index < replacement.ids.size(); ++index) {
        require(replacement.ids[index] == static_cast<int>(index),
                "repeat initialization did not reset the identity mapping");
    }

    Boids::endSimulation();
    Boids::endSimulation();
}

void testInvalidInputs() {
    expectThrows("negative boid count", [] {
        Boids::initSimulation(-1, makeConfig(Boids::SearchMethod::Fixed, 10.0f));
    });
    cleanupNoThrow();

    expectThrows("zero block size", [] {
        Boids::initSimulation(4, makeConfig(Boids::SearchMethod::Fixed, 10.0f, 0));
    });
    cleanupNoThrow();

    expectThrows("negative block size", [] {
        Boids::initSimulation(4, makeConfig(Boids::SearchMethod::Fixed, 10.0f, -7));
    });
    cleanupNoThrow();

    expectThrows("block size beyond CUDA's architectural maximum", [] {
        Boids::initSimulation(4, makeConfig(Boids::SearchMethod::Fixed, 10.0f, 1025));
    });
    cleanupNoThrow();

    expectThrows("zero cell width", [] {
        Boids::initSimulation(4, makeConfig(Boids::SearchMethod::Bounded, 0.0f));
    });
    cleanupNoThrow();

    expectThrows("negative cell width", [] {
        Boids::initSimulation(4, makeConfig(Boids::SearchMethod::Bounded, -5.0f));
    });
    cleanupNoThrow();

    expectThrows("bounded cell width below rule radius", [] {
        Boids::initSimulation(4, makeConfig(Boids::SearchMethod::Bounded, 4.999f));
    });
    cleanupNoThrow();

    expectThrows("non-finite cell width", [] {
        Boids::initSimulation(
            4, makeConfig(Boids::SearchMethod::Bounded,
                          std::numeric_limits<float>::quiet_NaN()));
    });
    cleanupNoThrow();

    expectThrows("infinite cell width", [] {
        Boids::initSimulation(
            4, makeConfig(Boids::SearchMethod::Bounded,
                          std::numeric_limits<float>::infinity()));
    });
    cleanupNoThrow();

    expectThrows("fixed search unsupported width", [] {
        Boids::initSimulation(4, makeConfig(Boids::SearchMethod::Fixed, 7.5f));
    });
    cleanupNoThrow();

    expectThrows("invalid search enum", [] {
        Boids::SimulationConfig config =
            makeConfig(Boids::SearchMethod::Bounded, 7.5f);
        config.search = static_cast<Boids::SearchMethod>(999);
        Boids::initSimulation(4, config);
    });
    cleanupNoThrow();

    expectThrows("impractically tiny cubic grid", [] {
        Boids::initSimulation(4, makeConfig(Boids::SearchMethod::Bounded, 0.1f));
    });
    cleanupNoThrow();

    EndSimulationOnExit cleanup;
    Boids::initSimulation(3, makeConfig(Boids::SearchMethod::Bounded, 7.5f));
    const HostState valid = {
        {glm::vec3(0.0f), glm::vec3(1.0f), glm::vec3(2.0f)},
        {glm::vec3(0.0f), glm::vec3(0.0f), glm::vec3(0.0f)},
    };
    Boids::setSimulationState(valid.positions, valid.velocities);
    const RawSimulationState beforeInvalidCalls = readRawState();

    expectThrows("mismatched state arrays", [&valid] {
        std::vector<glm::vec3> twoVelocities(2, glm::vec3(0.0f));
        Boids::setSimulationState(valid.positions, twoVelocities);
    });
    expectThrows("state count differs from initialized N", [] {
        Boids::setSimulationState(std::vector<glm::vec3>(2, glm::vec3(0.0f)),
                                  std::vector<glm::vec3>(2, glm::vec3(0.0f)));
    });
    expectThrows("non-finite position", [&valid] {
        std::vector<glm::vec3> positions = valid.positions;
        positions[1].x = std::numeric_limits<float>::infinity();
        Boids::setSimulationState(positions, valid.velocities);
    });
    expectThrows("non-finite velocity", [&valid] {
        std::vector<glm::vec3> velocities = valid.velocities;
        velocities[2].z = std::numeric_limits<float>::quiet_NaN();
        Boids::setSimulationState(valid.positions, velocities);
    });
    expectThrows("non-finite dt", [] {
        Boids::stepSimulation(Boids::Implementation::Naive,
                              std::numeric_limits<float>::quiet_NaN());
    });
    expectThrows("infinite dt", [] {
        Boids::stepSimulation(Boids::Implementation::Shared,
                              std::numeric_limits<float>::infinity());
    });
    expectThrows("invalid implementation enum", [] {
        Boids::stepSimulation(static_cast<Boids::Implementation>(999), 0.1f);
    });

    expectRawStateUnchanged("rejected inputs must not mutate active state", beforeInvalidCalls,
                            readRawState());
}

void testPersistentIdsAndBackendSwitching() {
    HostState expected = makeTrajectoryFixture();
    const Boids::SimulationConfig config =
        makeConfig(Boids::SearchMethod::Bounded, 7.5f, 32, 9);
    EndSimulationOnExit cleanup;
    Boids::initSimulation(static_cast<int>(expected.positions.size()), config);
    Boids::setSimulationState(expected.positions, expected.velocities);

    const std::array<Boids::Implementation, 8> sequence = {
        Boids::Implementation::Coherent,
        Boids::Implementation::Naive,
        Boids::Implementation::Shared,
        Boids::Implementation::Scattered,
        Boids::Implementation::Shared,
        Boids::Implementation::Naive,
        Boids::Implementation::Coherent,
        Boids::Implementation::Scattered,
    };
    const std::array<float, 8> timeSteps = {0.07f, 0.11f, 0.09f, 0.13f,
                                            0.05f, 0.16f, 0.08f, 0.12f};

    bool coherentActuallyReordered = false;
    for (std::size_t step = 0; step < sequence.size(); ++step) {
        stepCpuOracle(expected, timeSteps[step]);
        Boids::stepSimulation(sequence[step], timeSteps[step]);
        expectSimulationMatches("backend switching step " + std::to_string(step) + " ("
                                    + implementationName(sequence[step]) + ')',
                                expected, 2.0e-5f, 1.0e-6f);

        if (step == 0) {
            const RawSimulationState state = readRawState();
            for (std::size_t index = 0; index < state.ids.size(); ++index) {
                if (state.ids[index] != static_cast<int>(index)) {
                    coherentActuallyReordered = true;
                    break;
                }
            }
        }
    }
    require(coherentActuallyReordered,
            "coherent step did not expose the expected persistent-ID reordering fixture");
}

void testShortTrajectories() {
    const HostState initial = makeTrajectoryFixture();
    const std::array<float, 6> timeSteps = {0.05f, 0.08f, 0.11f, 0.07f, 0.13f, 0.09f};
    for (const Boids::Implementation implementation : kImplementations) {
        EndSimulationOnExit cleanup;
        const Boids::SimulationConfig config =
            makeConfig(Boids::SearchMethod::Bounded, 7.5f, 32, 77);
        Boids::initSimulation(static_cast<int>(initial.positions.size()), config);
        Boids::setSimulationState(initial.positions, initial.velocities);
        HostState expected = initial;
        for (std::size_t step = 0; step < timeSteps.size(); ++step) {
            stepCpuOracle(expected, timeSteps[step]);
            Boids::stepSimulation(implementation, timeSteps[step]);
            expectSimulationMatches("short trajectory " + implementationName(implementation)
                                        + " step " + std::to_string(step),
                                    expected, 2.0e-5f, 1.0e-6f);
        }
    }
}

void testLegacyWrappers() {
    const HostState initial = makeGridBoundaryFixture();
    for (const Boids::Implementation implementation : kImplementations) {
        runOneStepCase("legacy step wrapper", initial, implementation,
                       makeConfig(Boids::SearchMethod::Fixed, 10.0f), 0.14f, 1.0e-5f,
                       true);
    }
}

bool finiteNonnegative(float value) {
    return std::isfinite(value) && value >= 0.0f;
}

void expectFiniteTimings(const std::string& label, const Boids::StepTimings& timings) {
    const std::array<std::pair<const char*, float>, 8> fields = {{
        {"keysMs", timings.keysMs},
        {"sortMs", timings.sortMs},
        {"rangesMs", timings.rangesMs},
        {"gatherMs", timings.gatherMs},
        {"tasksMs", timings.tasksMs},
        {"velocityMs", timings.velocityMs},
        {"integrateMs", timings.integrateMs},
        {"totalMs", timings.totalMs},
    }};
    for (const auto& field : fields) {
        require(finiteNonnegative(field.second),
                label + ": timing " + field.first + " is negative or non-finite");
    }
}

void expectTimingsUnchanged(const std::string& label,
                            const Boids::StepTimings& before,
                            const Boids::StepTimings& after) {
    const std::array<std::pair<float, float>, 8> fields = {{
        {before.keysMs, after.keysMs},
        {before.sortMs, after.sortMs},
        {before.rangesMs, after.rangesMs},
        {before.gatherMs, after.gatherMs},
        {before.tasksMs, after.tasksMs},
        {before.velocityMs, after.velocityMs},
        {before.integrateMs, after.integrateMs},
        {before.totalMs, after.totalMs},
    }};
    for (std::size_t index = 0; index < fields.size(); ++index) {
        require(fields[index].first == fields[index].second,
                label + ": last-step timing field " + std::to_string(index) + " changed");
    }
}

void testProfilingStageBookkeeping() {
    const HostState initial = makeTrajectoryFixture();

    {
        EndSimulationOnExit cleanup;
        Boids::SimulationConfig config =
            makeConfig(Boids::SearchMethod::Bounded, 7.5f, 32, 3, false);
        Boids::initSimulation(static_cast<int>(initial.positions.size()), config);
        Boids::setSimulationState(initial.positions, initial.velocities);
        Boids::stepSimulation(Boids::Implementation::Shared, 0.1f);
        const Boids::StepTimings timings = Boids::lastStepTimings();
        expectFiniteTimings("profiling disabled", timings);
        require(timings.keysMs == 0.0f && timings.sortMs == 0.0f
                    && timings.rangesMs == 0.0f && timings.gatherMs == 0.0f
                    && timings.tasksMs == 0.0f && timings.velocityMs == 0.0f
                    && timings.integrateMs == 0.0f && timings.totalMs == 0.0f,
                "profile=false returned nonzero per-step timing data");
    }

    for (const Boids::Implementation implementation : kImplementations) {
        EndSimulationOnExit cleanup;
        Boids::SimulationConfig config =
            makeConfig(Boids::SearchMethod::Bounded, 7.5f, 32, 3, true);
        Boids::initSimulation(static_cast<int>(initial.positions.size()), config);
        Boids::setSimulationState(initial.positions, initial.velocities);
        Boids::stepSimulation(implementation, 0.1f);
        const Boids::StepTimings timings = Boids::lastStepTimings();
        const std::string label = "profiled " + implementationName(implementation);
        expectFiniteTimings(label, timings);
        require(timings.totalMs > 0.0f, label + ": total timing was not recorded");

        if (implementation == Boids::Implementation::Naive) {
            require(timings.keysMs == 0.0f && timings.sortMs == 0.0f
                        && timings.rangesMs == 0.0f && timings.gatherMs == 0.0f
                        && timings.tasksMs == 0.0f,
                    label + ": unused grid stages were not zero");
        } else if (implementation == Boids::Implementation::Scattered) {
            require(timings.gatherMs == 0.0f && timings.tasksMs == 0.0f,
                    label + ": unused gather/task stages were not zero");
        } else if (implementation == Boids::Implementation::Coherent) {
            require(timings.tasksMs == 0.0f,
                    label + ": unused task stage was not zero");
        }
    }
}

void testInternalGridStagesAndStatePreservation() {
    const HostState initial = makeDenseBoundaryFixture(5.0f);
    EndSimulationOnExit cleanup;
    const Boids::SimulationConfig config =
        makeConfig(Boids::SearchMethod::Fixed, 5.0f, 32, 17, true);
    Boids::initSimulation(static_cast<int>(initial.positions.size()), config);
    Boids::setSimulationState(initial.positions, initial.velocities);
    Boids::stepSimulation(Boids::Implementation::Coherent, 0.1f);
    const RawSimulationState before = readRawState();
    const Boids::StepTimings timingsBefore = Boids::lastStepTimings();
    const int velocityBlocksBefore = Boids::lastVelocityBlockCount();

    // Device-stage internals are deliberately absent from kernel.h. unitTest() owns their
    // direct checks: index keys, empty-cell start/end ranges, coherent gather, and shared task
    // schedule (including the scan sentinel). This public test also enforces its no-global-state
    // side effect contract.
    Boids::unitTest();

    const RawSimulationState after = readRawState();
    expectRawStateUnchanged("Boids::unitTest active-state preservation", before, after);
    expectTimingsUnchanged("Boids::unitTest active-state preservation", timingsBefore,
                           Boids::lastStepTimings());
    require(Boids::lastVelocityBlockCount() == velocityBlocksBefore,
            "Boids::unitTest changed the last velocity block count");

    // A subsequent profiled shared step checks that unitTest retained the active simulation's
    // configuration as well as its buffers.
    HostState expected = initial;
    stepCpuOracle(expected, 0.1f);
    stepCpuOracle(expected, 0.06f);
    Boids::stepSimulation(Boids::Implementation::Shared, 0.06f);
    expectSimulationMatches("post-unitTest shared step", expected, 2.0e-5f, 1.0e-6f);
    const Boids::StepTimings postUnitTestTimings = Boids::lastStepTimings();
    expectFiniteTimings("post-unitTest profiling", postUnitTestTimings);
    require(postUnitTestTimings.totalMs > 0.0f,
            "Boids::unitTest did not retain the active profile configuration");
}

struct TestCase {
    const char* name;
    std::function<void()> function;
    bool quick;
};

std::vector<TestCase> allTests() {
    return {
        {"known_rule_values", testKnownRuleValues, false},
        {"all_modes_search_matrix", testAllModesAndSearchConfigurations, true},
        {"float_grid_plane_regressions", testFloatGridPlaneRegressions, true},
        {"directed_bounded_non_binary_plane_tangencies",
         testDirectedBoundedNonBinaryPlaneTangencies, true},
        {"shared_face_edge_corner", testSharedFaceEdgeCornerSearch, true},
        {"shared_dense_fixed_width_5", testSharedDenseFixedWidth5, true},
        {"shared_dense_bounded_width_7_5", testSharedDenseBoundedWidth7Point5, true},
        {"shared_packed_task_capacity_bound", testSharedPackedTaskCapacityBound, true},
        {"shared_block_sizes", testSharedBlockSizes, true},
        {"zero_and_singleton", testZeroAndSingleton, false},
        {"velocity_block_count_metadata", testVelocityBlockCountMetadata, true},
        {"speed_clamp_and_wrap", testSpeedClampAndStarterWrap, false},
        {"ordinary_euclidean_not_toroidal",
         testOrdinaryEuclideanDistanceIsNotToroidal, false},
        {"out_of_domain_grid_coordinate_clamping",
         testOutOfDomainGridCoordinateClamping, false},
        {"deterministic_initialization", testDeterministicInitialization, false},
        {"repeated_init_and_end", testRepeatedInitAndEnd, false},
        {"invalid_inputs", testInvalidInputs, false},
        {"persistent_ids_and_backend_switching", testPersistentIdsAndBackendSwitching, false},
        {"short_trajectories", testShortTrajectories, false},
        {"legacy_wrappers", testLegacyWrappers, false},
        {"profiling_stage_bookkeeping", testProfilingStageBookkeeping, false},
        {"internal_grid_stages_and_state_preservation",
         testInternalGridStagesAndStatePreservation, true},
    };
}

void printUsage(const char* program) {
    std::cout << "Usage: " << program << " [--quick]\n"
              << "  default  run the complete CPU-oracle correctness suite\n"
              << "  --quick  run all kernels plus focused grid/shared-memory regressions\n";
}

} // namespace

int main(int argc, char** argv) {
    bool quick = false;
    for (int argument = 1; argument < argc; ++argument) {
        const std::string value(argv[argument]);
        if (value == "--quick") {
            quick = true;
        } else if (value == "--help" || value == "-h") {
            printUsage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << value << '\n';
            printUsage(argv[0]);
            return 2;
        }
    }

    int passed = 0;
    int failed = 0;
    for (const TestCase& test : allTests()) {
        if (quick && !test.quick) {
            continue;
        }

        cleanupNoThrow();
        try {
            test.function();
            ++passed;
            std::cout << "[PASS] " << test.name << '\n';
        } catch (const std::exception& error) {
            ++failed;
            std::cerr << "[FAIL] " << test.name << ": " << error.what() << '\n';
        } catch (...) {
            ++failed;
            std::cerr << "[FAIL] " << test.name << ": unknown non-standard exception\n";
        }
        cleanupNoThrow();
    }

    std::cout << std::scientific << std::setprecision(6)
              << "maximum absolute GPU/CPU errors: position="
              << g_measuredErrors.maximumPosition << " ["
              << (g_measuredErrors.positionContext.empty()
                      ? std::string("no nonzero error")
                      : g_measuredErrors.positionContext)
              << "], velocity=" << g_measuredErrors.maximumVelocity << " ["
              << (g_measuredErrors.velocityContext.empty()
                      ? std::string("no nonzero error")
                      : g_measuredErrors.velocityContext)
              << "]\n";
    std::cout << "simulation_tests: " << passed << " passed, " << failed << " failed"
              << (quick ? " (quick GPU subset)" : "") << '\n';
    return failed == 0 ? 0 : 1;
}
