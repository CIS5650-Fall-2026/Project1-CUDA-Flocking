#pragma once

#include "kernel.h"

#include <string>

namespace boids_app {

enum class ProgramKind {
    Headless,
    Viewer
};

struct Options {
    Boids::Implementation mode = Boids::Implementation::Coherent;
    Boids::SearchMethod search = Boids::SearchMethod::Fixed;
    int boids = 5000;
    int blockSize = 128;
    float cellWidth = 10.0f;
    unsigned seed = 1;
    float dt = 0.2f;
    int warmup = 50;
    int steps = 200;
    int repetitions = 3;
    std::string csvPath;
    bool profile = false;

    // Viewer-only controls. A viewer without --benchmark or --steps remains
    // interactive until the window is closed.
    bool benchmark = false;
    bool stepsSpecified = false;
    int width = 1280;
    int height = 720;
    std::string captureDir;
    int captureEvery = 1;
    int captureStart = 0;
    bool captureEverySpecified = false;
    bool captureStartSpecified = false;
};

struct ParseResult {
    Options options;
    bool ok = false;
    bool helpRequested = false;
    std::string error;
};

ParseResult parseOptions(int argc, const char* const argv[], ProgramKind kind);
std::string usage(const std::string& executable, ProgramKind kind);

const char* implementationName(Boids::Implementation implementation);
const char* searchMethodName(Boids::SearchMethod search);

}  // namespace boids_app
