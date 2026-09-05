#include "visualBenchmark.hpp"

#include <charconv>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <set>
#include <sstream>
#include <stdexcept>
#include <system_error>

namespace VisualBenchmark {
namespace {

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

} // namespace

Options parseOptions(int argc, char** argv) {
    Options options;
    bool hasMeasurementParameter = false;
    std::set<std::string> seen;
    for (int i = 1; i < argc; ++i) {
        const std::string option(argv[i]);
        if (option != "--benchmark" && option != "--help" && option != "--warmup"
            && option != "--frames" && option != "--repeat-index" && option != "--csv") {
            throw std::invalid_argument("Unknown option: " + option);
        }
        if (!seen.insert(option).second) {
            throw std::invalid_argument("Duplicate option: " + option);
        }
        if (option == "--benchmark") {
            options.enabled = true;
            continue;
        }
        if (option == "--help") {
            options.help = true;
            continue;
        }
        hasMeasurementParameter = true;
        if (i + 1 >= argc || std::string(argv[i + 1]).rfind("--", 0) == 0) {
            throw std::invalid_argument("Missing value for " + option);
        }
        const std::string value(argv[++i]);
        if (option == "--warmup") {
            options.warmup = parseInteger(option, value, 0);
        } else if (option == "--frames") {
            options.frames = parseInteger(option, value, 1);
        } else if (option == "--repeat-index") {
            options.repeatIndex = parseInteger(option, value, 1);
        } else if (option == "--csv") {
            if (value.empty()) {
                throw std::invalid_argument("--csv requires a nonempty path");
            }
            options.csv = value;
        }
    }
    if (!options.help && hasMeasurementParameter && !options.enabled) {
        throw std::invalid_argument("Measurement options require --benchmark");
    }
    return options;
}

void printUsage() {
    std::cout
        << "Boids viewer and fixed-frame visualized benchmark.\n"
        << "Usage: cis5650_boids [options]\n"
        << "  No options       Run the normal interactive viewer\n"
        << "  --benchmark      Measure one independent visualized sample, then exit\n"
        << "  --warmup N       Nonnegative warmup frames (default: 100)\n"
        << "  --frames N       Positive measured frames (default: 500)\n"
        << "  --repeat-index N Positive label for this sample (default: 1)\n"
        << "  --csv PATH       Append results to CSV (default: visualized.csv)\n"
        << "  --help           Show help without initializing CUDA or OpenGL\n"
        << "Algorithm, boid count, timestep, block size, grid search, and Coherent kernel\n"
        << "remain compile-time settings. Start a new process for each repeat.\n"
        << "--repeat-index labels one sample; it does not run additional repeats.\n";
    std::cout.flush();
    if (!std::cout) {
        throw std::runtime_error("Failed to write help output");
    }
}

const char* csvHeader() {
    return "mode,algorithm,grid_search_mode,fixed_neighbor_cells,compiled_grid_search_mode,"
        "compiled_fixed_neighbor_cells,boids,block_size,dt,seed,"
        "warmup_frames,measured_frames,repeat,total_wall_ms,wall_ms_per_frame,fps,"
        "window_width,window_height,framebuffer_width,framebuffer_height,point_size,"
        "camera_theta,camera_phi,camera_zoom,look_at_x,look_at_y,look_at_z,"
        "swap_interval_requested,device_index,gpu_name,compute_capability,"
        "cuda_runtime_version,cuda_driver_version,gl_renderer,gl_version,build_config,"
        "grid_cell_width,grid_side_count,grid_cell_count,"
        "coherent_kernel,compiled_coherent_kernel,shared_tile_size,compiled_shared_tile_size";
}

std::string makeCsvRow(const Options& options, const RunInfo& info, double elapsedMs) {
    if (options.warmup < 0 || options.frames <= 0 || options.repeatIndex <= 0
        || !std::isfinite(elapsedMs) || elapsedMs <= 0.0) {
        throw std::invalid_argument("Invalid completed visualized measurement");
    }
    if (info.algorithm != "naive" && info.algorithm != "scattered"
        && info.algorithm != "coherent") {
        throw std::invalid_argument("Unknown visualized algorithm in run metadata");
    }
    const bool naive = info.algorithm == "naive";
    const bool coherent = info.algorithm == "coherent";
    const auto& config = info.simulation;
    if (info.boids <= 0 || config.blockSize <= 0 || config.blockSize > 1024
        || !Boids::validCoherentKernelConfig(config)
        || (config.gridLooping ? config.neighborCells != 0
            : (config.neighborCells != 8 && config.neighborCells != 27))
        || !std::isfinite(info.dt) || info.dt <= 0.0f) {
        throw std::invalid_argument("Invalid simulation metadata for visualized measurement");
    }
    if (info.windowWidth <= 0 || info.windowHeight <= 0 || info.framebufferWidth <= 0
        || info.framebufferHeight <= 0 || info.pointSize <= 0) {
        throw std::invalid_argument("Invalid rendering dimensions for visualized measurement");
    }
    if (!std::isfinite(info.cameraTheta) || !std::isfinite(info.cameraPhi)
        || !std::isfinite(info.cameraZoom) || !std::isfinite(info.lookAtX)
        || !std::isfinite(info.lookAtY) || !std::isfinite(info.lookAtZ)) {
        throw std::invalid_argument("Non-finite camera metadata for visualized measurement");
    }
    if (!naive && (!std::isfinite(config.cellWidth) || config.cellWidth <= 0.0f
        || config.gridSideCount <= 0 || config.gridCellCount <= 0)) {
        throw std::invalid_argument("Grid metadata must be collected after simulation initialization");
    }
    const double perFrame = elapsedMs / options.frames;
    const double fps = 1000.0 / perFrame;
    if (!std::isfinite(perFrame) || perFrame <= 0.0 || !std::isfinite(fps)) {
        throw std::invalid_argument("Invalid derived visualized timing values");
    }
    std::ostringstream row;
    row.imbue(std::locale::classic());
    row << std::setprecision(std::numeric_limits<double>::max_digits10)
        << csvText("visualized") << ',' << csvText(info.algorithm)
        << ',' << csvText(naive ? "none" : (config.gridLooping ? "dynamic" : "fixed"))
        << ',' << (naive ? 0 : config.neighborCells)
        << ',' << csvText(config.gridLooping ? "dynamic" : "fixed")
        << ',' << config.neighborCells
        << ',' << info.boids << ',' << config.blockSize << ',' << info.dt
        << ',' << config.initializationSeed << ',' << options.warmup
        << ',' << options.frames << ',' << options.repeatIndex << ',' << elapsedMs
        << ',' << perFrame << ',' << fps << ',' << info.windowWidth
        << ',' << info.windowHeight << ',' << info.framebufferWidth
        << ',' << info.framebufferHeight << ',' << info.pointSize
        << ',' << info.cameraTheta << ',' << info.cameraPhi << ',' << info.cameraZoom
        << ',' << info.lookAtX << ',' << info.lookAtY << ',' << info.lookAtZ
        << ',' << 0 << ',' << info.deviceIndex << ',' << csvText(info.gpuName)
        << ',' << csvText(info.computeCapability) << ',' << info.runtimeVersion
        << ',' << info.driverVersion << ',' << csvText(info.glRenderer)
        << ',' << csvText(info.glVersion) << ',' << csvText(info.buildConfig)
        << ',' << (naive ? 0.0f : config.cellWidth)
        << ',' << (naive ? 0 : config.gridSideCount)
        << ',' << (naive ? 0 : config.gridCellCount)
        << ',' << csvText(coherent ? Boids::coherentKernelName(config.coherentKernel) : "none")
        << ',' << csvText(Boids::coherentKernelName(config.coherentKernel))
        << ',' << (coherent && config.coherentKernel == 2 ? config.sharedTileSize : 0)
        << ',' << config.sharedTileSize;
    return row.str();
}

CsvWriter::CsvWriter(const std::filesystem::path& path) {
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
                throw std::runtime_error("Existing CSV header does not match visualized results; use a different --csv path: "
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
    // Append only; do not create missing parent directories or erase existing data.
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

void CsvWriter::append(const std::string& row) {
    output_ << row << '\n';
    flushChecked();
}

void CsvWriter::close() {
    output_.close();
    if (output_.fail()) {
        throw std::runtime_error("Failed to close visualized CSV output");
    }
}

void CsvWriter::flushChecked() {
    output_.flush();
    if (!output_) {
        throw std::runtime_error("Failed to write visualized CSV output");
    }
}

} // namespace VisualBenchmark
