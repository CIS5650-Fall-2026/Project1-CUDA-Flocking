#include "options.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

int failures = 0;

void expect(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

boids_app::ParseResult parse(std::initializer_list<const char*> arguments,
                             boids_app::ProgramKind kind) {
    std::vector<const char*> argv(arguments);
    return boids_app::parseOptions(static_cast<int>(argv.size()), argv.data(), kind);
}

void expectInvalid(std::initializer_list<const char*> arguments,
                   boids_app::ProgramKind kind,
                   const std::string& expectedText) {
    const auto result = parse(arguments, kind);
    expect(!result.ok, "expected invalid command line");
    expect(result.error.find(expectedText) != std::string::npos,
           "diagnostic should contain '" + expectedText + "', got '" + result.error + "'");
}

void testDefaults() {
    const auto headless = parse({"boids_benchmark"}, boids_app::ProgramKind::Headless);
    expect(headless.ok, "headless defaults parse");
    expect(headless.options.mode == Boids::Implementation::Coherent,
           "default mode is coherent");
    expect(headless.options.search == Boids::SearchMethod::Fixed,
           "default search is fixed");
    expect(headless.options.boids == 5000, "default boid count is 5000");
    expect(headless.options.blockSize == 128, "default block size is 128");
    expect(headless.options.cellWidth == 10.0f, "default cell width is 10");
    expect(headless.options.dt == 0.2f, "default dt is 0.2");
    expect(headless.options.warmup == 50 && headless.options.steps == 200 &&
               headless.options.repetitions == 3,
           "headless duration defaults are finite");

    const auto viewer = parse({"cis5650_boids"}, boids_app::ProgramKind::Viewer);
    expect(viewer.ok, "viewer defaults parse");
    expect(!viewer.options.benchmark && !viewer.options.stepsSpecified,
           "no-argument viewer is interactive and unbounded");
    expect(viewer.options.width == 1280 && viewer.options.height == 720,
           "viewer dimensions default to 1280x720");
}

void testCompleteHeadlessCommand() {
    const auto result = parse(
        {"boids_benchmark", "--mode", "shared", "--search", "bounded",
         "--boids", "0", "--block-size", "1024", "--cell-width", "5",
         "--seed", "4294967295", "--dt", "0.125", "--warmup", "0",
         "--steps", "1", "--repetitions", "7", "--csv", "out,put.csv",
         "--profile"},
        boids_app::ProgramKind::Headless);
    expect(result.ok, "complete valid headless command parses: " + result.error);
    expect(result.options.mode == Boids::Implementation::Shared, "shared mode parsed");
    expect(result.options.search == Boids::SearchMethod::Bounded,
           "bounded search parsed");
    expect(result.options.boids == 0 && result.options.blockSize == 1024,
           "integer limits parsed");
    expect(result.options.seed == 4294967295U, "maximum unsigned seed parsed");
    expect(std::fabs(result.options.dt - 0.125f) < 1e-7f, "floating dt parsed");
    expect(result.options.profile && result.options.stepsSpecified,
           "profile and explicit steps parsed");
}

void testViewerCommand() {
    const auto benchmark = parse(
        {"cis5650_boids", "--benchmark", "--steps", "10", "--repetitions", "2",
         "--width", "1920", "--height", "1080", "--csv", "viewer.csv"},
        boids_app::ProgramKind::Viewer);
    expect(benchmark.ok, "rendered benchmark options parse: " + benchmark.error);
    expect(benchmark.options.benchmark && benchmark.options.stepsSpecified,
           "viewer benchmark and explicit steps recorded");

    const auto capture = parse(
        {"cis5650_boids", "--steps", "20", "--capture-dir", "frames",
         "--capture-every", "3", "--capture-start", "2"},
        boids_app::ProgramKind::Viewer);
    expect(capture.ok, "capture options parse: " + capture.error);
    expect(capture.options.captureEvery == 3 && capture.options.captureStart == 2,
           "capture cadence parsed");
}

void testCellWidthSearchRules() {
    const auto bounded = parse(
        {"bench", "--search", "bounded", "--cell-width", "7.5"},
        boids_app::ProgramKind::Headless);
    expect(bounded.ok, "bounded search accepts a finite width above 5: " + bounded.error);
    expect(std::fabs(bounded.options.cellWidth - 7.5f) < 1e-7f,
           "bounded cell width is retained");

    expectInvalid({"bench", "--search", "fixed", "--cell-width", "7.5"},
                  boids_app::ProgramKind::Headless, "exactly 5 or 10");
    // Validation is deliberately performed after parsing all arguments.
    const auto reordered = parse(
        {"bench", "--cell-width", "7.5", "--search", "bounded"},
        boids_app::ProgramKind::Headless);
    expect(reordered.ok, "bounded width validation is independent of option order");
}

void testInvalidInputs() {
    using boids_app::ProgramKind;
    expectInvalid({"bench", "--bogus"}, ProgramKind::Headless, "unknown option");
    expectInvalid({"bench", "--boids"}, ProgramKind::Headless, "missing value");
    expectInvalid({"bench", "--boids", "-1"}, ProgramKind::Headless, "[0,");
    expectInvalid({"bench", "--boids", "2147483648"}, ProgramKind::Headless,
                  "integer range");
    expectInvalid({"bench", "--block-size", "0"}, ProgramKind::Headless, "[1, 1024]");
    expectInvalid({"bench", "--block-size", "1025"}, ProgramKind::Headless,
                  "[1, 1024]");
    expectInvalid({"bench", "--cell-width", "4.999"}, ProgramKind::Headless, ">= 5");
    expectInvalid({"bench", "--cell-width", "nan"}, ProgramKind::Headless, "finite");
    expectInvalid({"bench", "--cell-width", "inf"}, ProgramKind::Headless, "finite");
    expectInvalid({"bench", "--dt", "0"}, ProgramKind::Headless, "> 0");
    expectInvalid({"bench", "--dt", "-0.1"}, ProgramKind::Headless, "> 0");
    expectInvalid({"bench", "--steps", "0"}, ProgramKind::Headless, "[1,");
    expectInvalid({"bench", "--repetitions", "99999999999999999999"},
                  ProgramKind::Headless, "integer range");
    expectInvalid({"bench", "--benchmark"}, ProgramKind::Headless, "only valid");
    expectInvalid({"bench", "--width", "10"}, ProgramKind::Headless, "only valid");
    expectInvalid({"viewer", "--capture-every", "2"}, ProgramKind::Viewer,
                  "require --capture-dir");
    expectInvalid({"viewer", "--benchmark", "--capture-dir", "frames"},
                  ProgramKind::Viewer, "contaminates timing");
    expectInvalid({"viewer", "--csv", "viewer.csv"}, ProgramKind::Viewer,
                  "requires --benchmark");
}

void testHelp() {
    const auto result = parse({"bench", "--help"}, boids_app::ProgramKind::Headless);
    expect(result.ok && result.helpRequested, "--help is a successful parse");
    const std::string text = boids_app::usage("bench", boids_app::ProgramKind::Headless);
    expect(text.find("--mode") != std::string::npos &&
               text.find("--profile") != std::string::npos,
           "help lists shared options");
}

}  // namespace

int main() {
    testDefaults();
    testCompleteHeadlessCommand();
    testViewerCommand();
    testCellWidthSearchRules();
    testInvalidInputs();
    testHelp();

    if (failures != 0) {
        std::cerr << failures << " CLI test(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "CLI parsing tests passed\n";
    return EXIT_SUCCESS;
}
