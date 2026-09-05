#include "kernel.h"

#include <cuda_runtime_api.h>

#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <locale>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#ifndef BOIDS_BENCHMARK_BUILD_CONFIG
#define BOIDS_BENCHMARK_BUILD_CONFIG "Unknown"
#endif

namespace {

struct Options {
    std::string algorithm = "all";
    int boids = 5000;
    int warmup = 100;
    int steps = 500;
    int repeats = 3;
    float dt = 0.2f;
    int device = 0;
    std::string csv = "benchmark.csv";
    bool help = false;
};

void printUsage() {
    std::cout
        << "Headless Boids benchmark (no OpenGL context).\n"
        << "Usage: cis5650_boids_benchmark [options]\n"
        << "  --algorithm naive|scattered|coherent|all  (default: all)\n"
        << "  --boids N       Positive particle count (default: 5000)\n"
        << "  --warmup N      Nonnegative warmup steps (default: 100)\n"
        << "  --steps N       Positive measured steps (default: 500)\n"
        << "  --repeats N     Positive independent repeats (default: 3)\n"
        << "  --dt VALUE      Finite positive timestep (default: 0.2)\n"
        << "  --device N      Nonnegative CUDA device index (default: 0)\n"
        << "  --csv PATH      Append results to CSV (default: benchmark.csv)\n"
        << "  --help          Show this help without initializing CUDA\n"
        << "Block size, grid search, cell width, and Coherent kernel are compile-time settings.\n"
        << "Each repeat starts from the same deterministic initial state.\n";
}

int parseInteger(const std::string& option, const std::string& value, int minimum) {
    int result = 0;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
    if (parsed.ec != std::errc() || parsed.ptr != value.data() + value.size()
        || result < minimum) {
        throw std::invalid_argument(option + " requires an integer >= "
            + std::to_string(minimum) + ": " + value);
    }
    return result;
}

float parseTimestep(const std::string& value) {
    std::istringstream input(value);
    input.imbue(std::locale::classic());
    float result = 0.0f;
    input >> std::noskipws >> result;
    if (!input || input.peek() != std::char_traits<char>::eof()
        || !std::isfinite(result) || result <= 0.0f) {
        throw std::invalid_argument("--dt requires a finite positive float: " + value);
    }
    return result;
}

Options parseOptions(int argc, char** argv) {
    Options options;
    std::set<std::string> seen;
    for (int i = 1; i < argc; ++i) {
        const std::string option(argv[i]);
        if (option == "--help") {
            options.help = true;
            continue;
        }
        if (option != "--algorithm" && option != "--boids" && option != "--warmup"
            && option != "--steps" && option != "--repeats" && option != "--dt"
            && option != "--device" && option != "--csv") {
            throw std::invalid_argument("Unknown option: " + option);
        }
        if (!seen.insert(option).second) {
            throw std::invalid_argument("Duplicate option: " + option);
        }
        if (i + 1 >= argc || std::string(argv[i + 1]).rfind("--", 0) == 0) {
            throw std::invalid_argument("Missing value for " + option);
        }
        const std::string value(argv[++i]);
        if (option == "--algorithm") {
            if (value != "naive" && value != "scattered" && value != "coherent"
                && value != "all") {
                throw std::invalid_argument("--algorithm must be naive, scattered, coherent, or all");
            }
            options.algorithm = value;
        } else if (option == "--boids") {
            options.boids = parseInteger(option, value, 1);
        } else if (option == "--warmup") {
            options.warmup = parseInteger(option, value, 0);
        } else if (option == "--steps") {
            options.steps = parseInteger(option, value, 1);
        } else if (option == "--repeats") {
            options.repeats = parseInteger(option, value, 1);
        } else if (option == "--device") {
            options.device = parseInteger(option, value, 0);
        } else if (option == "--dt") {
            options.dt = parseTimestep(value);
        } else if (option == "--csv") {
            if (value.empty()) {
                throw std::invalid_argument("--csv requires a nonempty path");
            }
            options.csv = value;
        }
    }
    return options;
}

void checkCuda(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
    }
}

class CudaEvent {
public:
    CudaEvent() {
        checkCuda(cudaEventCreate(&event_), "cudaEventCreate");
    }
    ~CudaEvent() {
        if (event_ != nullptr) {
            // Best-effort cleanup while another exception may be unwinding.
            cudaEventDestroy(event_);
        }
    }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    cudaEvent_t get() const { return event_; }
    void close() {
        if (event_ != nullptr) {
            const auto event = event_;
            event_ = nullptr;
            checkCuda(cudaEventDestroy(event), "cudaEventDestroy");
        }
    }
private:
    cudaEvent_t event_ = nullptr;
};

class SimulationRun {
public:
    ~SimulationRun() {
        if (active_) {
            Boids::endSimulation();
        }
    }
    SimulationRun() = default;
    SimulationRun(const SimulationRun&) = delete;
    SimulationRun& operator=(const SimulationRun&) = delete;
    void initialize(int boids) {
        active_ = true;
        Boids::initSimulation(boids);
        checkCuda(cudaDeviceSynchronize(), "simulation initialization");
    }
    void close() {
        if (active_) {
            active_ = false;
            Boids::endSimulation();
            checkCuda(cudaGetLastError(), "simulation cleanup");
        }
    }
private:
    bool active_ = false;
};

std::string csvText(const std::string& value) {
    std::string escaped = "\"";
    for (const char character : value) {
        if (character == '"') {
            escaped += '"';
        }
        escaped += character;
    }
    escaped += '"';
    return escaped;
}

const char* csvHeader() {
    return "algorithm,grid_search_mode,fixed_neighbor_cells,compiled_grid_search_mode,"
        "compiled_fixed_neighbor_cells,boids,block_size,dt,seed,"
        "warmup_steps,measured_steps,repeat,wall_ms_per_step,cuda_ms_per_step,"
        "steps_per_second,gpu_name,compute_capability,cuda_runtime_version,"
        "cuda_driver_version,build_config,device_index,grid_cell_width,grid_side_count,grid_cell_count,"
        "coherent_kernel,compiled_coherent_kernel,shared_tile_size,compiled_shared_tile_size";
}

class CsvWriter {
public:
    explicit CsvWriter(const std::filesystem::path& path) {
        bool hasContent = false;
        bool needsNewline = false;
        if (std::filesystem::exists(path)) {
            if (!std::filesystem::is_regular_file(path)) {
                throw std::runtime_error("CSV path is not a regular file: " + path.string());
            }
            hasContent = std::filesystem::file_size(path) != 0;
            if (hasContent) {
                std::ifstream input(path, std::ios::binary);
                if (!input) {
                    throw std::runtime_error("Cannot read existing CSV: " + path.string());
                }
                std::string header;
                if (!std::getline(input, header)) {
                    throw std::runtime_error("Cannot read existing CSV header: " + path.string());
                }
                if (!header.empty() && header.back() == '\r') {
                    header.pop_back();
                }
                if (header != csvHeader()) {
                    throw std::runtime_error("Existing CSV header does not match; use a different --csv path: "
                        + path.string());
                }
                input.clear();
                input.seekg(-1, std::ios::end);
                char last = '\0';
                if (!input.get(last)) {
                    throw std::runtime_error("Cannot inspect existing CSV: " + path.string());
                }
                needsNewline = last != '\n';
            }
        }
        // app preserves existing rows; missing parent directories are not created.
        output_.open(path, std::ios::binary | std::ios::app);
        output_.imbue(std::locale::classic());
        if (!output_) {
            throw std::runtime_error("Cannot open CSV for append: " + path.string());
        }
        if (!hasContent) {
            output_ << csvHeader() << '\n';
        } else if (needsNewline) {
            output_ << '\n';
        }
        flushChecked();
    }
    void append(const std::string& row) {
        output_ << row << '\n';
        flushChecked();
    }
    void close() {
        output_.close();
        if (output_.fail()) {
            throw std::runtime_error("Failed to close CSV output");
        }
    }
private:
    void flushChecked() {
        output_.flush();
        if (!output_) {
            throw std::runtime_error("Failed to write CSV output");
        }
    }
    std::ofstream output_;
};

struct Algorithm {
    const char* name;
    void (*step)(float);
};

std::vector<Algorithm> selectedAlgorithms(const std::string& selected) {
    std::vector<Algorithm> result;
    for (const Algorithm algorithm : {
        Algorithm{"naive", Boids::stepSimulationNaive},
        Algorithm{"scattered", Boids::stepSimulationScatteredGrid},
        Algorithm{"coherent", Boids::stepSimulationCoherentGrid}}) {
        if (selected == "all" || selected == algorithm.name) {
            result.push_back(algorithm);
        }
    }
    return result;
}

int runBenchmark(const Options& options) {
    // Validate and open the destination before any GPU work, without truncation.
    CsvWriter csv(options.csv);
    std::cout << "Appending repeat results to: " << options.csv << '\n';

    const std::string buildConfig = BOIDS_BENCHMARK_BUILD_CONFIG;
    if (buildConfig != "Release") {
        std::cerr << "Warning: build configuration is " << buildConfig
            << "; do not use these results for formal performance analysis.\n";
    }

    int deviceCount = 0;
    checkCuda(cudaGetDeviceCount(&deviceCount), "cudaGetDeviceCount");
    if (options.device >= deviceCount) {
        throw std::invalid_argument("--device is outside the available CUDA device range");
    }
    checkCuda(cudaSetDevice(options.device), "cudaSetDevice");
    cudaDeviceProp device{};
    checkCuda(cudaGetDeviceProperties(&device, options.device), "cudaGetDeviceProperties");
    const auto compiledConfig = Boids::getBenchmarkConfig();
    if (compiledConfig.blockSize <= 0 || compiledConfig.blockSize > device.maxThreadsPerBlock
        || compiledConfig.blockSize > device.maxThreadsDim[0]) {
        throw std::runtime_error("Compiled block size is invalid for the selected device");
    }
    if (options.boids > std::numeric_limits<int>::max() - (compiledConfig.blockSize - 1)) {
        throw std::invalid_argument("--boids is too large for the existing integer launch-grid calculation");
    }
    if (compiledConfig.gridLooping ? compiledConfig.neighborCells != 0
        : (compiledConfig.neighborCells != 8 && compiledConfig.neighborCells != 27)) {
        throw std::runtime_error("Compiled grid search metadata is inconsistent");
    }
    if (!Boids::validCoherentKernelConfig(compiledConfig)) {
        throw std::runtime_error("Compiled Coherent kernel metadata is inconsistent");
    }
    int runtimeVersion = 0;
    int driverVersion = 0;
    checkCuda(cudaRuntimeGetVersion(&runtimeVersion), "cudaRuntimeGetVersion");
    checkCuda(cudaDriverGetVersion(&driverVersion), "cudaDriverGetVersion");

    std::cout << "GPU: " << device.name << " (SM " << device.major << '.' << device.minor
        << "), build: " << buildConfig << ", block size: " << compiledConfig.blockSize
        << ", compiled grid search: " << (compiledConfig.gridLooping ? "dynamic" : "fixed")
        << ", fixed neighbor cells: " << compiledConfig.neighborCells
        << ", compiled Coherent kernel: " << Boids::coherentKernelName(compiledConfig.coherentKernel)
        << ", compiled shared tile: " << compiledConfig.sharedTileSize << '\n'
        << "Wall time includes host submission and completion; CUDA event time spans the complete batch.\n"
        << "CUDA event time is not a sum of isolated kernel execution times.\n";

    CudaEvent startEvent;
    CudaEvent stopEvent;
    for (const auto& algorithm : selectedAlgorithms(options.algorithm)) {
        for (int repeat = 0; repeat < options.repeats; ++repeat) {
            SimulationRun simulation;
            simulation.initialize(options.boids);
            const auto config = Boids::getBenchmarkConfig();
            if (!std::isfinite(config.cellWidth) || config.cellWidth <= 0.0f
                || config.gridSideCount <= 0 || config.gridCellCount <= 0) {
                throw std::runtime_error("Invalid grid metadata after simulation initialization");
            }
            for (int step = 0; step < options.warmup; ++step) {
                algorithm.step(options.dt);
            }
            checkCuda(cudaDeviceSynchronize(), "warmup completion");

            const auto wallStart = std::chrono::steady_clock::now();
            checkCuda(cudaEventRecord(startEvent.get(), 0), "record batch start");
            for (int step = 0; step < options.steps; ++step) {
                algorithm.step(options.dt);
            }
            checkCuda(cudaEventRecord(stopEvent.get(), 0), "record batch stop");
            checkCuda(cudaEventSynchronize(stopEvent.get()), "wait for batch stop");
            const auto wallStop = std::chrono::steady_clock::now();

            float cudaMilliseconds = 0.0f;
            checkCuda(cudaEventElapsedTime(&cudaMilliseconds, startEvent.get(), stopEvent.get()),
                "cudaEventElapsedTime");
            const double wallMilliseconds =
                std::chrono::duration<double, std::milli>(wallStop - wallStart).count();
            if (!std::isfinite(wallMilliseconds) || wallMilliseconds <= 0.0
                || !std::isfinite(cudaMilliseconds) || cudaMilliseconds < 0.0f) {
                throw std::runtime_error("Invalid elapsed time from benchmark timers");
            }
            const double wallPerStep = wallMilliseconds / options.steps;
            const double cudaPerStep = static_cast<double>(cudaMilliseconds) / options.steps;
            const double stepsPerSecond = 1000.0 / wallPerStep;
            simulation.close();

            const bool naive = std::string(algorithm.name) == "naive";
            const bool coherent = std::string(algorithm.name) == "coherent";
            std::ostringstream row;
            row.imbue(std::locale::classic());
            row << std::setprecision(std::numeric_limits<double>::max_digits10)
                << csvText(algorithm.name)
                << ',' << csvText(naive ? "none" : (config.gridLooping ? "dynamic" : "fixed"))
                << ',' << (naive ? 0 : config.neighborCells)
                << ',' << csvText(config.gridLooping ? "dynamic" : "fixed")
                << ',' << config.neighborCells << ',' << options.boids << ',' << config.blockSize
                << ',' << options.dt << ',' << config.initializationSeed
                << ',' << options.warmup << ',' << options.steps << ',' << repeat + 1
                << ',' << wallPerStep << ',' << cudaPerStep << ',' << stepsPerSecond
                << ',' << csvText(device.name)
                << ',' << csvText(std::to_string(device.major) + "." + std::to_string(device.minor))
                << ',' << runtimeVersion << ',' << driverVersion << ',' << csvText(buildConfig)
                << ',' << options.device << ',' << (naive ? 0.0f : config.cellWidth)
                << ',' << (naive ? 0 : config.gridSideCount)
                << ',' << (naive ? 0 : config.gridCellCount)
                << ',' << csvText(coherent ? Boids::coherentKernelName(config.coherentKernel) : "none")
                << ',' << csvText(Boids::coherentKernelName(config.coherentKernel))
                << ',' << (coherent && config.coherentKernel == 2 ? config.sharedTileSize : 0)
                << ',' << config.sharedTileSize;
            csv.append(row.str());
            std::cout << algorithm.name << " repeat " << repeat + 1 << '/' << options.repeats
                << ": " << std::fixed << std::setprecision(6) << wallPerStep
                << " wall ms/step, " << cudaPerStep << " CUDA ms/step, "
                << std::setprecision(2) << stepsPerSecond << " steps/s\n";
        }
    }
    stopEvent.close();
    startEvent.close();
    csv.close();
    std::cout.flush();
    if (!std::cout) {
        throw std::runtime_error("Failed to write console output");
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::cout.imbue(std::locale::classic());
    std::cerr.imbue(std::locale::classic());
    try {
        const Options options = parseOptions(argc, argv);
        if (options.help) {
            printUsage();
            std::cout.flush();
            return std::cout ? 0 : 1;
        }
        return runBenchmark(options);
    } catch (const std::exception& error) {
        std::cerr << "Benchmark error: " << error.what() << '\n';
        return 1;
    }
}
