#pragma once
#include <vector>
#include <glm/glm.hpp>
namespace Boids {
    void configure(int blockSize, float cellWidthMultiplier, float initialExtent = 100.f);
    void initSimulation(int N);
    void stepSimulationNaive(float dt);
    void stepSimulationScatteredGrid(float dt);
    void stepSimulationCoherentGrid(float dt);
    void stepSimulationLoopGrid(float dt);
    void stepSimulationSharedGrid(float dt);
    void copyBoidsToVBO(float *positions, float *velocities);
    void endSimulation();
    void unitTest();
    // Snapshots are returned in original particle order, including after sorting.
    void getState(std::vector<glm::vec3>& positions, std::vector<glm::vec3>& velocities);
}
