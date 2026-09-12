#include "options.hpp"

#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <string>

namespace boids_app {
namespace {

template <typename Integer>
bool parseInteger(const std::string& text, Integer minimum, Integer maximum,
                  Integer& value, std::string& reason) {
    if (text.empty()) {
        reason = "value is empty";
        return false;
    }

    Integer parsed{};
    const char* begin = text.data();
    const char* end = begin + text.size();
    const auto result = std::from_chars(begin, end, parsed, 10);
    if (result.ec == std::errc::result_out_of_range) {
        reason = "value is outside the supported integer range";
        return false;
    }
    if (result.ec != std::errc{} || result.ptr != end) {
        reason = "expected a base-10 integer";
        return false;
    }
    if (parsed < minimum || parsed > maximum) {
        std::ostringstream message;
        message << "expected a value in [" << minimum << ", " << maximum << "]";
        reason = message.str();
        return false;
    }

    value = parsed;
    return true;
}

bool parseFiniteFloat(const std::string& text, float minimum, bool minimumInclusive,
                      float& value, std::string& reason) {
    if (text.empty()) {
        reason = "value is empty";
        return false;
    }

    errno = 0;
    char* end = nullptr;
    const float parsed = std::strtof(text.c_str(), &end);
    if (end != text.c_str() + text.size()) {
        reason = "expected a floating-point number";
        return false;
    }
    if (errno == ERANGE) {
        reason = "value is outside the supported floating-point range";
        return false;
    }
    if (!std::isfinite(parsed)) {
        reason = "value must be finite";
        return false;
    }
    if ((minimumInclusive && parsed < minimum) ||
        (!minimumInclusive && parsed <= minimum)) {
        std::ostringstream message;
        message << "value must be " << (minimumInclusive ? ">= " : "> ") << minimum;
        reason = message.str();
        return false;
    }

    value = parsed;
    return true;
}

std::string optionError(const std::string& option, const std::string& value,
                        const std::string& reason) {
    return "invalid value for " + option + " ('" + value + "'): " + reason;
}

}  // namespace

const char* implementationName(Boids::Implementation implementation) {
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
    return "unknown";
}

const char* searchMethodName(Boids::SearchMethod search) {
    switch (search) {
        case Boids::SearchMethod::Fixed:
            return "fixed";
        case Boids::SearchMethod::Bounded:
            return "bounded";
    }
    return "unknown";
}

ParseResult parseOptions(int argc, const char* const argv[], ProgramKind kind) {
    ParseResult result;
    result.options = Options{};

    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--help") {
            result.ok = true;
            result.helpRequested = true;
            return result;
        }
    }

    auto fail = [&](const std::string& error) {
        result.ok = false;
        result.error = error;
        return result;
    };

    for (int i = 1; i < argc; ++i) {
        const std::string option = argv[i];
        auto nextValue = [&]() -> const char* {
            if (i + 1 >= argc) {
                return nullptr;
            }
            return argv[++i];
        };

        if (option == "--profile") {
            result.options.profile = true;
            continue;
        }
        if (option == "--benchmark") {
            if (kind != ProgramKind::Viewer) {
                return fail("--benchmark is only valid for the viewer executable");
            }
            result.options.benchmark = true;
            continue;
        }

        const bool takesValue =
            option == "--mode" || option == "--search" || option == "--boids" ||
            option == "--block-size" || option == "--cell-width" ||
            option == "--seed" || option == "--dt" || option == "--warmup" ||
            option == "--steps" || option == "--repetitions" ||
            option == "--csv" || option == "--width" || option == "--height" ||
            option == "--capture-dir" || option == "--capture-every" ||
            option == "--capture-start";
        if (!takesValue) {
            return fail("unknown option: " + option);
        }

        const char* raw = nextValue();
        if (!raw) {
            return fail("missing value after " + option);
        }
        const std::string value = raw;
        std::string reason;

        if (option == "--mode") {
            if (value == "naive") {
                result.options.mode = Boids::Implementation::Naive;
            } else if (value == "scattered") {
                result.options.mode = Boids::Implementation::Scattered;
            } else if (value == "coherent") {
                result.options.mode = Boids::Implementation::Coherent;
            } else if (value == "shared") {
                result.options.mode = Boids::Implementation::Shared;
            } else {
                return fail(optionError(option, value,
                                        "expected naive, scattered, coherent, or shared"));
            }
        } else if (option == "--search") {
            if (value == "fixed") {
                result.options.search = Boids::SearchMethod::Fixed;
            } else if (value == "bounded") {
                result.options.search = Boids::SearchMethod::Bounded;
            } else {
                return fail(optionError(option, value, "expected fixed or bounded"));
            }
        } else if (option == "--boids") {
            if (!parseInteger(value, 0, std::numeric_limits<int>::max(),
                              result.options.boids, reason)) {
                return fail(optionError(option, value, reason));
            }
        } else if (option == "--block-size") {
            if (!parseInteger(value, 1, 1024, result.options.blockSize, reason)) {
                return fail(optionError(option, value, reason));
            }
        } else if (option == "--cell-width") {
            if (!parseFiniteFloat(value, 5.0f, true, result.options.cellWidth, reason)) {
                return fail(optionError(option, value, reason));
            }
        } else if (option == "--seed") {
            if (!parseInteger(value, 0U, std::numeric_limits<unsigned>::max(),
                              result.options.seed, reason)) {
                return fail(optionError(option, value, reason));
            }
        } else if (option == "--dt") {
            if (!parseFiniteFloat(value, 0.0f, false, result.options.dt, reason)) {
                return fail(optionError(option, value, reason));
            }
        } else if (option == "--warmup") {
            if (!parseInteger(value, 0, std::numeric_limits<int>::max(),
                              result.options.warmup, reason)) {
                return fail(optionError(option, value, reason));
            }
        } else if (option == "--steps") {
            if (!parseInteger(value, 1, std::numeric_limits<int>::max(),
                              result.options.steps, reason)) {
                return fail(optionError(option, value, reason));
            }
            result.options.stepsSpecified = true;
        } else if (option == "--repetitions") {
            if (!parseInteger(value, 1, std::numeric_limits<int>::max(),
                              result.options.repetitions, reason)) {
                return fail(optionError(option, value, reason));
            }
        } else if (option == "--csv") {
            if (value.empty()) {
                return fail("--csv path must not be empty");
            }
            result.options.csvPath = value;
        } else if (option == "--width" || option == "--height") {
            if (kind != ProgramKind::Viewer) {
                return fail(option + " is only valid for the viewer executable");
            }
            int& dimension = option == "--width" ? result.options.width
                                                   : result.options.height;
            if (!parseInteger(value, 1, 32768, dimension, reason)) {
                return fail(optionError(option, value, reason));
            }
        } else if (option == "--capture-dir") {
            if (kind != ProgramKind::Viewer) {
                return fail("--capture-dir is only valid for the viewer executable");
            }
            if (value.empty()) {
                return fail("--capture-dir path must not be empty");
            }
            result.options.captureDir = value;
        } else if (option == "--capture-every") {
            if (kind != ProgramKind::Viewer) {
                return fail("--capture-every is only valid for the viewer executable");
            }
            if (!parseInteger(value, 1, std::numeric_limits<int>::max(),
                              result.options.captureEvery, reason)) {
                return fail(optionError(option, value, reason));
            }
            result.options.captureEverySpecified = true;
        } else if (option == "--capture-start") {
            if (kind != ProgramKind::Viewer) {
                return fail("--capture-start is only valid for the viewer executable");
            }
            if (!parseInteger(value, 0, std::numeric_limits<int>::max(),
                              result.options.captureStart, reason)) {
                return fail(optionError(option, value, reason));
            }
            result.options.captureStartSpecified = true;
        }
    }

    if (kind == ProgramKind::Viewer) {
        if (result.options.benchmark && !result.options.captureDir.empty()) {
            return fail("capture is disabled with --benchmark because readback contaminates timing");
        }
        if (result.options.captureDir.empty() &&
            (result.options.captureEverySpecified || result.options.captureStartSpecified)) {
            return fail("--capture-every and --capture-start require --capture-dir");
        }
        if (!result.options.benchmark && !result.options.csvPath.empty()) {
            return fail("viewer CSV output requires --benchmark");
        }
    }
    if (result.options.search == Boids::SearchMethod::Fixed &&
        result.options.cellWidth != 5.0f && result.options.cellWidth != 10.0f) {
        return fail("--search fixed requires --cell-width to be exactly 5 or 10; "
                    "use --search bounded for other widths");
    }

    result.ok = true;
    return result;
}

std::string usage(const std::string& executable, ProgramKind kind) {
    std::ostringstream out;
    out << "Usage: " << executable << " [options]\n\n"
        << (kind == ProgramKind::Headless
                ? "Run a finite, render-free CUDA flocking benchmark.\n"
                : "Run the CUDA/OpenGL flocking viewer (interactive by default).\n")
        << "\nSimulation and measurement options:\n"
        << "  --mode MODE          naive|scattered|coherent|shared (default: coherent)\n"
        << "  --search METHOD      fixed|bounded (default: fixed)\n"
        << "  --boids N            boid count, including 0 (default: 5000)\n"
        << "  --block-size N       CUDA threads per block, 1..1024 (default: 128)\n"
        << "  --cell-width VALUE   finite width >=5; fixed allows 5 or 10 (default: 10)\n"
        << "  --seed N             initialization seed, 0..UINT_MAX (default: 1)\n"
        << "  --dt VALUE           positive finite timestep (default: 0.2)\n"
        << "  --warmup N           unmeasured steps (default: 50)\n"
        << "  --steps N            measured steps (headless default: 200)\n"
        << "  --repetitions N      independently reset runs (default: 3)\n"
        << "  --csv FILE           append rows to a schema-checked CSV\n"
        << "  --profile            run a separate phase-timing pass\n"
        << "  --help               show this help and exit\n";

    if (kind == ProgramKind::Viewer) {
        out << "\nViewer options:\n"
            << "  --benchmark          finite rendered benchmark (default 200 steps)\n"
            << "  --width N            initial window width (default: 1280)\n"
            << "  --height N           initial window height (default: 720)\n"
            << "  --capture-dir DIR    write vertically-corrected binary PPM frames\n"
            << "  --capture-every N    capture every Nth frame (default: 1)\n"
            << "  --capture-start N    first zero-based frame eligible (default: 0)\n"
            << "\nWithout --benchmark, --steps makes the viewer finite; otherwise it runs\n"
            << "until Escape or the window close button. Capture and benchmark are mutually\n"
            << "exclusive, and viewer CSV output is only available with --benchmark.\n";
    }

    return out.str();
}

}  // namespace boids_app
