#pragma once

#include "kernel.h"

#include <filesystem>
#include <fstream>
#include <string>

namespace VisualBenchmark {

struct Options {
    bool enabled = false;
    bool help = false;
    int warmup = 100;
    int frames = 500;
    int repeatIndex = 1;
    std::string csv = "visualized.csv";
};

Options parseOptions(int argc, char** argv);
void printUsage();

struct RunInfo {
    std::string algorithm;
    std::string gpuName;
    std::string computeCapability;
    std::string glRenderer;
    std::string glVersion;
    std::string buildConfig;
    Boids::BenchmarkConfig simulation{};
    int boids = 0;
    int deviceIndex = 0;
    int runtimeVersion = 0;
    int driverVersion = 0;
    int windowWidth = 0;
    int windowHeight = 0;
    int framebufferWidth = 0;
    int framebufferHeight = 0;
    int pointSize = 0;
    float dt = 0.0f;
    float cameraTheta = 0.0f;
    float cameraPhi = 0.0f;
    float cameraZoom = 0.0f;
    float lookAtX = 0.0f;
    float lookAtY = 0.0f;
    float lookAtZ = 0.0f;
};

std::string makeCsvRow(const Options& options, const RunInfo& info, double elapsedMs);
const char* csvHeader();

class CsvWriter {
public:
    explicit CsvWriter(const std::filesystem::path& path);
    void append(const std::string& row);
    void close();
private:
    std::ofstream output_;
    void flushChecked();
};

} // namespace VisualBenchmark
