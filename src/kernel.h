#pragma once

#include <vector>

#include <glm/glm.hpp>

namespace Boids {

enum class Implementation {
    Naive,
    Scattered,
    Coherent,
    Shared
};

enum class SearchMethod {
    Fixed,
    Bounded
};

struct SimulationConfig {
    int blockSize = 128;
    // Widths must be >= 5. Fixed search accepts exactly 5 or 10;
    // bounded search accepts any finite width in the supported range.
    float cellWidth = 10.0f;
    unsigned seed = 1;
    SearchMethod search = SearchMethod::Fixed;
    bool profile = false;
};

struct StepTimings {
    float keysMs = 0.0f;
    float sortMs = 0.0f;
    float rangesMs = 0.0f;
    float gatherMs = 0.0f;
    float tasksMs = 0.0f;
    float velocityMs = 0.0f;
    float integrateMs = 0.0f;
    float totalMs = 0.0f;
};

void initSimulation(int N, const SimulationConfig& config = SimulationConfig{});
void stepSimulation(Implementation implementation, float dt);
StepTimings lastStepTimings();
// Reports velocity-grid blocks from the last step. For Shared, tile T is 32 for
// block-size multiples of 32 (otherwise T=B), capacity C=min(N,cells+N/T), and
// the reported launch is ceil(C/(B/32)) for packed blocks or C for fallback.
int lastVelocityBlockCount();
void setSimulationState(const std::vector<glm::vec3>& positions,
                        const std::vector<glm::vec3>& velocities);
void getSimulationState(std::vector<glm::vec3>& positions,
                        std::vector<glm::vec3>& velocities,
                        std::vector<int>& ids);
void endSimulation();
void unitTest();
void stepSimulationNaive(float dt);
void stepSimulationScatteredGrid(float dt);
void stepSimulationCoherentGrid(float dt);
void stepSimulationSharedGrid(float dt);
void copyBoidsToVBO(float* vbodptr_positions, float* vbodptr_velocities);

}
