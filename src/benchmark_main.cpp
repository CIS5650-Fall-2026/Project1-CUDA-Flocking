#include "benchmark.hpp"
#include "options.hpp"

#include <iostream>
#include <string>
#include <vector>

int main(int argc, char* argv[]) {
    std::vector<const char*> arguments;
    arguments.reserve(static_cast<std::size_t>(argc));
    for (int i = 0; i < argc; ++i) {
        arguments.push_back(argv[i]);
    }
    const boids_app::ParseResult parsed =
        boids_app::parseOptions(argc, arguments.data(),
                                boids_app::ProgramKind::Headless);
    const std::string executable = argc > 0 ? argv[0] : "boids_benchmark";
    if (parsed.helpRequested) {
        std::cout << boids_app::usage(executable, boids_app::ProgramKind::Headless);
        return 0;
    }
    if (!parsed.ok) {
        std::cerr << "argument error: " << parsed.error << "\n\n"
                  << boids_app::usage(executable, boids_app::ProgramKind::Headless);
        return 2;
    }
    return boids_app::runHeadless(parsed.options, std::cout, std::cerr);
}
