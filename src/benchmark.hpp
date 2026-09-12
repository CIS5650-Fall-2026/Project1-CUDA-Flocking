#pragma once

#include "options.hpp"

#include <cstdint>
#include <optional>
#include <ostream>
#include <string>

namespace boids_app {

struct HardwareMetadata {
    std::string gpuName;
    std::string computeCapability;
    std::string cudaDriverApiVersion;
    std::string runtimeVersion;
    std::string compilerVersion;
    std::string gitCommit;
};

struct PhaseMetrics {
    bool available = false;
    double keysMs = 0.0;
    double sortMs = 0.0;
    double rangesMs = 0.0;
    double gatherMs = 0.0;
    double tasksMs = 0.0;
    double velocityMs = 0.0;
    double integrateMs = 0.0;
    double totalMs = 0.0;
};

struct BenchmarkSample {
    int repetition = 0;
    int velocityBlockCount = 0;
    std::optional<double> gpuMsPerStep;
    std::optional<double> simulationFps;
    std::optional<double> wallMsPerStep;
    std::optional<double> applicationFps;
    PhaseMetrics phases;
};

HardwareMetadata queryHardwareMetadata();
Boids::SimulationConfig makeSimulationConfig(const Options& options, bool profile);
std::int64_t logicalBlockCount(const Options& options);
int measuredVelocityBlockCount(const Options& options);

BenchmarkSample runHeadlessRepetition(const Options& options, int repetition);
PhaseMetrics runProfilePass(const Options& options);

void appendCsvRow(const std::string& path, const Options& options,
                  const BenchmarkSample& sample, bool rendered,
                  int framebufferWidth, int framebufferHeight,
                  const HardwareMetadata& hardware);

void printSample(std::ostream& out, const Options& options,
                 const BenchmarkSample& sample, int repetitionCount,
                 bool rendered);

int runHeadless(const Options& options, std::ostream& out, std::ostream& error);

}  // namespace boids_app
