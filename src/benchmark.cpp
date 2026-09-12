#include "benchmark.hpp"

#include "kernel.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>

#ifndef BOIDS_GIT_COMMIT
#define BOIDS_GIT_COMMIT "unknown"
#endif

#ifndef BOIDS_COMPILER_VERSION
#ifdef __VERSION__
#define BOIDS_COMPILER_VERSION __VERSION__
#else
#define BOIDS_COMPILER_VERSION "unknown"
#endif
#endif

namespace boids_app {
namespace {

constexpr const char* kCsvHeader =
    "mode,search,boids,block_size,block_count,logical_block_count,cell_width,"
    "seed,dt,warmup,steps,"
    "repetition,gpu_ms_per_step,simulation_fps,wall_ms_per_step,application_fps,"
    "rendered,width,height,gpu_name,compute_capability,cuda_driver_api_version,"
    "runtime_version,compiler_version,git_commit,keys_ms,sort_ms,ranges_ms,"
    "gather_ms,tasks_ms,velocity_ms,integrate_ms,profile_total_ms";

void checkCuda(cudaError_t status, const std::string& operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(operation + ": " + cudaGetErrorString(status));
    }
}

class CudaEvent {
public:
    CudaEvent() {
        checkCuda(cudaEventCreate(&event_), "cudaEventCreate");
    }

    ~CudaEvent() {
        if (event_) {
            cudaEventDestroy(event_);
        }
    }

    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    cudaEvent_t get() const { return event_; }

private:
    cudaEvent_t event_ = nullptr;
};

class SimulationSession {
public:
    SimulationSession(const Options& options, bool profile) {
        // Mark active before calling into the simulation so a C++ exception or
        // post-initialization CUDA error still releases partial allocations.
        active_ = true;
        try {
            Boids::initSimulation(options.boids, makeSimulationConfig(options, profile));
            checkCuda(cudaGetLastError(), "initializing simulation");
            checkCuda(cudaDeviceSynchronize(), "synchronizing simulation initialization");
        } catch (...) {
            try {
                Boids::endSimulation();
            } catch (...) {
            }
            active_ = false;
            throw;
        }
    }

    ~SimulationSession() {
        try {
            close();
        } catch (...) {
            // Destructors cannot report cleanup failures safely. Normal paths
            // call close() explicitly so CUDA release errors remain visible.
        }
    }

    SimulationSession(const SimulationSession&) = delete;
    SimulationSession& operator=(const SimulationSession&) = delete;

    void close() {
        if (active_) {
            active_ = false;
            Boids::endSimulation();
        }
    }

private:
    bool active_ = false;
};

void runSteps(const Options& options, int count) {
    // A zero-boid run is legal and intentionally launches no simulation kernel.
    if (options.boids == 0) {
        return;
    }
    for (int step = 0; step < count; ++step) {
        Boids::stepSimulation(options.mode, options.dt);
    }
}

double checkedTiming(float value, const char* field) {
    if (!std::isfinite(value) || value < 0.0f) {
        throw std::runtime_error(std::string("simulation returned invalid ") + field +
                                 " phase timing");
    }
    return static_cast<double>(value);
}

std::string cudaVersionString(int version) {
    if (version <= 0) {
        return "unknown";
    }
    std::ostringstream out;
    out << version / 1000 << '.' << (version % 1000) / 10;
    return out.str();
}

std::string csvString(const std::string& value) {
    const bool needsQuotes = value.find_first_of(",\"\r\n") != std::string::npos;
    if (!needsQuotes) {
        return value;
    }
    std::string escaped;
    escaped.reserve(value.size() + 2);
    escaped.push_back('"');
    for (char character : value) {
        if (character == '"') {
            escaped.push_back('"');
        }
        escaped.push_back(character);
    }
    escaped.push_back('"');
    return escaped;
}

template <typename Number>
std::string csvNumber(Number value) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(std::numeric_limits<Number>::max_digits10) << value;
    return out.str();
}

std::string csvOptional(const std::optional<double>& value) {
    return value ? csvNumber(*value) : std::string{};
}

std::string csvPhase(bool available, double value) {
    return available ? csvNumber(value) : std::string{};
}

std::string displayMetric(const std::optional<double>& value, int precision) {
    if (!value) {
        return "n/a";
    }
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::fixed << std::setprecision(precision) << *value;
    return out.str();
}

}  // namespace

Boids::SimulationConfig makeSimulationConfig(const Options& options, bool profile) {
    Boids::SimulationConfig config;
    config.blockSize = options.blockSize;
    config.cellWidth = options.cellWidth;
    config.seed = options.seed;
    config.search = options.search;
    config.profile = profile;
    return config;
}

std::int64_t logicalBlockCount(const Options& options) {
    if (options.boids == 0) {
        return 0;
    }
    return (static_cast<std::int64_t>(options.boids) + options.blockSize - 1) /
           options.blockSize;
}

int measuredVelocityBlockCount(const Options& options) {
    const int count = Boids::lastVelocityBlockCount();
    if (count < 0 || (options.boids > 0 && count == 0)) {
        throw std::runtime_error("simulation returned an invalid velocity launch block count");
    }
    return count;
}

HardwareMetadata queryHardwareMetadata() {
    int deviceCount = 0;
    checkCuda(cudaGetDeviceCount(&deviceCount), "cudaGetDeviceCount");
    if (deviceCount <= 0) {
        throw std::runtime_error("no CUDA-capable device is available");
    }

    int device = 0;
    checkCuda(cudaGetDevice(&device), "cudaGetDevice");
    if (device < 0 || device >= deviceCount) {
        throw std::runtime_error("CUDA selected an invalid device index");
    }

    cudaDeviceProp properties{};
    checkCuda(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");

    int driverVersion = 0;
    int runtimeVersion = 0;
    checkCuda(cudaDriverGetVersion(&driverVersion), "cudaDriverGetVersion");
    checkCuda(cudaRuntimeGetVersion(&runtimeVersion), "cudaRuntimeGetVersion");

    HardwareMetadata result;
    result.gpuName = properties.name;
    result.computeCapability = std::to_string(properties.major) + "." +
                               std::to_string(properties.minor);
    result.cudaDriverApiVersion = cudaVersionString(driverVersion);
    result.runtimeVersion = cudaVersionString(runtimeVersion);
    result.compilerVersion = BOIDS_COMPILER_VERSION;
    result.gitCommit = BOIDS_GIT_COMMIT;
    return result;
}

BenchmarkSample runHeadlessRepetition(const Options& options, int repetition) {
    SimulationSession simulation(options, false);
    runSteps(options, options.warmup);
    checkCuda(cudaGetLastError(), "launching warmup steps");
    checkCuda(cudaDeviceSynchronize(), "synchronizing warmup steps");

    CudaEvent start;
    CudaEvent stop;
    checkCuda(cudaEventRecord(start.get()), "recording benchmark start event");
    const auto hostStart = std::chrono::steady_clock::now();

    runSteps(options, options.steps);

    checkCuda(cudaEventRecord(stop.get()), "recording benchmark stop event");
    checkCuda(cudaEventSynchronize(stop.get()), "synchronizing benchmark stop event");
    const auto hostStop = std::chrono::steady_clock::now();
    checkCuda(cudaGetLastError(), "running measured simulation steps");

    float gpuTotalMs = 0.0f;
    checkCuda(cudaEventElapsedTime(&gpuTotalMs, start.get(), stop.get()),
              "reading benchmark CUDA events");

    const double wallTotalMs =
        std::chrono::duration<double, std::milli>(hostStop - hostStart).count();
    BenchmarkSample sample;
    sample.repetition = repetition;
    sample.velocityBlockCount = measuredVelocityBlockCount(options);

    if (std::isfinite(gpuTotalMs) && gpuTotalMs > 0.0f) {
        const double perStep = static_cast<double>(gpuTotalMs) / options.steps;
        sample.gpuMsPerStep = perStep;
        sample.simulationFps = 1000.0 / perStep;
    }
    if (std::isfinite(wallTotalMs) && wallTotalMs > 0.0) {
        const double perStep = wallTotalMs / options.steps;
        sample.wallMsPerStep = perStep;
        // With no renderer, application throughput is the inverse host wall
        // timestep, including enqueue and final synchronization costs.
        sample.applicationFps = 1000.0 / perStep;
    }

    simulation.close();

    return sample;
}

PhaseMetrics runProfilePass(const Options& options) {
    PhaseMetrics averages;
    if (options.boids == 0) {
        // There is deliberately no kernel launch to profile for this valid edge case.
        return averages;
    }

    SimulationSession simulation(options, true);
    runSteps(options, options.warmup);
    checkCuda(cudaGetLastError(), "launching profiling warmup steps");
    checkCuda(cudaDeviceSynchronize(), "synchronizing profiling warmup steps");

    for (int step = 0; step < options.steps; ++step) {
        Boids::stepSimulation(options.mode, options.dt);
        const Boids::StepTimings timing = Boids::lastStepTimings();
        averages.keysMs += checkedTiming(timing.keysMs, "keys");
        averages.sortMs += checkedTiming(timing.sortMs, "sort");
        averages.rangesMs += checkedTiming(timing.rangesMs, "ranges");
        averages.gatherMs += checkedTiming(timing.gatherMs, "gather");
        averages.tasksMs += checkedTiming(timing.tasksMs, "tasks");
        averages.velocityMs += checkedTiming(timing.velocityMs, "velocity");
        averages.integrateMs += checkedTiming(timing.integrateMs, "integrate");
        averages.totalMs += checkedTiming(timing.totalMs, "total");
    }
    checkCuda(cudaGetLastError(), "launching profiled simulation steps");
    checkCuda(cudaDeviceSynchronize(), "synchronizing profiled simulation steps");

    const double divisor = static_cast<double>(options.steps);
    averages.keysMs /= divisor;
    averages.sortMs /= divisor;
    averages.rangesMs /= divisor;
    averages.gatherMs /= divisor;
    averages.tasksMs /= divisor;
    averages.velocityMs /= divisor;
    averages.integrateMs /= divisor;
    averages.totalMs /= divisor;
    averages.available = true;
    simulation.close();
    return averages;
}

void appendCsvRow(const std::string& path, const Options& options,
                  const BenchmarkSample& sample, bool rendered,
                  int framebufferWidth, int framebufferHeight,
                  const HardwareMetadata& hardware) {
    if (path.empty()) {
        return;
    }

    const std::filesystem::path csvPath(path);
    std::error_code filesystemError;
    const bool exists = std::filesystem::exists(csvPath, filesystemError);
    if (filesystemError) {
        throw std::runtime_error("cannot inspect CSV file '" + path + "': " +
                                 filesystemError.message());
    }

    std::uintmax_t size = 0;
    if (exists) {
        size = std::filesystem::file_size(csvPath, filesystemError);
        if (filesystemError) {
            throw std::runtime_error("cannot inspect CSV file '" + path + "': " +
                                     filesystemError.message());
        }
    }

    bool needsLeadingNewline = false;
    if (size > 0) {
        std::ifstream existing(csvPath, std::ios::binary);
        if (!existing) {
            throw std::runtime_error("cannot read existing CSV file '" + path + "'");
        }
        std::string header;
        std::getline(existing, header);
        if (!header.empty() && header.back() == '\r') {
            header.pop_back();
        }
        if (header != kCsvHeader) {
            throw std::runtime_error("CSV schema mismatch for '" + path + "'");
        }
        existing.clear();
        existing.seekg(-1, std::ios::end);
        char finalCharacter = '\0';
        existing.get(finalCharacter);
        needsLeadingNewline = finalCharacter != '\n';
    }

    std::ofstream output(csvPath, std::ios::binary | std::ios::app);
    if (!output) {
        throw std::runtime_error("cannot open CSV file for append: '" + path + "'");
    }
    if (size == 0) {
        output << kCsvHeader << '\n';
    } else if (needsLeadingNewline) {
        output << '\n';
    }

    const PhaseMetrics& phase = sample.phases;
    output
        << csvString(implementationName(options.mode)) << ','
        << csvString(searchMethodName(options.search)) << ','
        << options.boids << ','
        << options.blockSize << ','
        << sample.velocityBlockCount << ','
        << logicalBlockCount(options) << ','
        << csvNumber(options.cellWidth) << ','
        << options.seed << ','
        << csvNumber(options.dt) << ','
        << options.warmup << ','
        << options.steps << ','
        << sample.repetition << ','
        << csvOptional(sample.gpuMsPerStep) << ','
        << csvOptional(sample.simulationFps) << ','
        << csvOptional(sample.wallMsPerStep) << ','
        << csvOptional(sample.applicationFps) << ','
        << (rendered ? "true" : "false") << ','
        << framebufferWidth << ','
        << framebufferHeight << ','
        << csvString(hardware.gpuName) << ','
        << csvString(hardware.computeCapability) << ','
        << csvString(hardware.cudaDriverApiVersion) << ','
        << csvString(hardware.runtimeVersion) << ','
        << csvString(hardware.compilerVersion) << ','
        << csvString(hardware.gitCommit) << ','
        << csvPhase(phase.available, phase.keysMs) << ','
        << csvPhase(phase.available, phase.sortMs) << ','
        << csvPhase(phase.available, phase.rangesMs) << ','
        << csvPhase(phase.available, phase.gatherMs) << ','
        << csvPhase(phase.available, phase.tasksMs) << ','
        << csvPhase(phase.available, phase.velocityMs) << ','
        << csvPhase(phase.available, phase.integrateMs) << ','
        << csvPhase(phase.available, phase.totalMs) << '\n';

    if (!output) {
        throw std::runtime_error("failed while writing CSV file '" + path + "'");
    }
}

void printSample(std::ostream& out, const Options& options,
                 const BenchmarkSample& sample, int repetitionCount,
                 bool rendered) {
    out << "rep " << sample.repetition << '/' << repetitionCount
        << " mode=" << implementationName(options.mode)
        << " search=" << searchMethodName(options.search)
        << " boids=" << options.boids
        << " velocity_blocks=" << sample.velocityBlockCount
        << " logical_blocks=" << logicalBlockCount(options)
        << " gpu_ms/step=" << displayMetric(sample.gpuMsPerStep, 4)
        << " simulation_fps=" << displayMetric(sample.simulationFps, 1)
        << " wall_ms/step=" << displayMetric(sample.wallMsPerStep, 4)
        << " application_fps=" << displayMetric(sample.applicationFps, 1)
        << " rendered=" << (rendered ? "true" : "false");
    if (sample.phases.available) {
        out << " profile_total_ms=" << std::fixed << std::setprecision(4)
            << sample.phases.totalMs;
    }
    out << '\n';
}

int runHeadless(const Options& options, std::ostream& out, std::ostream& error) {
    try {
        const HardwareMetadata hardware = queryHardwareMetadata();
        out << "CUDA " << hardware.gpuName << " (compute "
            << hardware.computeCapability << ", runtime "
            << hardware.runtimeVersion << ")\n";

        for (int repetition = 1; repetition <= options.repetitions; ++repetition) {
            BenchmarkSample sample = runHeadlessRepetition(options, repetition);
            if (options.profile) {
                sample.phases = runProfilePass(options);
            }
            appendCsvRow(options.csvPath, options, sample, false, 0, 0, hardware);
            printSample(out, options, sample, options.repetitions, false);
        }
        return 0;
    } catch (const std::exception& exception) {
        error << "benchmark error: " << exception.what() << '\n';
        return 1;
    }
}

}  // namespace boids_app
