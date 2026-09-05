#pragma once

namespace Boids {
    // Compile-time settings and grid dimensions used by the linked CUDA code.
    // Grid dimensions are populated by initSimulation().
    struct BenchmarkConfig {
        int blockSize;
        int neighborCells; // Fixed preset (8/27), or 0 for dynamic search.
        bool gridLooping;
        int initializationSeed;
        float cellWidth;
        int gridSideCount;
        int gridCellCount;
        int coherentKernel; // 0: global, 1: grouped global, 2: shared memory.
        int sharedTileSize; // Compiled neighbor tile size, including when unused.
    };
    BenchmarkConfig getBenchmarkConfig();

    inline const char* coherentKernelName(int mode) {
        switch (mode) {
        case 0: return "global";
        case 1: return "grouped_global";
        case 2: return "shared";
        default: return nullptr;
        }
    }

    inline bool validCoherentKernelConfig(const BenchmarkConfig& config) {
        return coherentKernelName(config.coherentKernel) != nullptr
            && config.blockSize > 0 && config.blockSize <= 1024
            && (config.sharedTileSize == 32 || config.sharedTileSize == 64
                || config.sharedTileSize == 128)
            && (config.coherentKernel == 0 || (!config.gridLooping
                && config.neighborCells == 27 && config.blockSize > 0
                && config.blockSize % 32 == 0))
            && (config.coherentKernel != 2
                || (config.blockSize / 32) * 6 * config.sharedTileSize * sizeof(float)
                    <= 48 * 1024);
    }

    void initSimulation(int N);
    void stepSimulationNaive(float dt);
    void stepSimulationScatteredGrid(float dt);
    void stepSimulationCoherentGrid(float dt);
    void copyBoidsToVBO(float *vbodptr_positions, float *vbodptr_velocities);

    void endSimulation();
    void unitTest();
}
