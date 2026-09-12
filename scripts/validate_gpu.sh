#!/usr/bin/env bash
# Run on the NVIDIA workstation. This does not need an OpenGL display.
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
build_dir="${1:-${project_dir}/build-validation}"
report_dir="${2:-${project_dir}/.local/validation}"
cuda_root="${CUDA_ROOT:-/usr/local/cuda-12.8}"
export PATH="${cuda_root}/bin:${PATH}"

mkdir -p "${report_dir}"
for executable in cmake nvcc compute-sanitizer nvidia-smi; do
    command -v "${executable}" >/dev/null || {
        printf 'Required command is missing: %s\n' "${executable}" >&2
        exit 1
    }
done

nvidia-smi > "${report_dir}/nvidia-smi.txt"
nvcc --version > "${report_dir}/nvcc.txt"

# RelWithDebInfo retains optimization and adds source locations for diagnostics.
cmake -S "${project_dir}" -B "${build_dir}" \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DBOIDS_BUILD_VIEWER=OFF \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-89}" \
    -DCMAKE_CUDA_COMPILER="${cuda_root}/bin/nvcc" \
    -DCCCL_DIR="${cuda_root}/targets/x86_64-linux/lib/cmake/cccl" \
    2>&1 | tee "${report_dir}/configure.txt"
cmake --build "${build_dir}" --parallel 4 2>&1 | tee "${report_dir}/build.txt"
ctest --test-dir "${build_dir}" --output-on-failure 2>&1 | tee "${report_dir}/ctest.txt"

for check in memcheck initcheck racecheck synccheck; do
    printf 'Running Compute Sanitizer %s\n' "${check}"
    sanitizer_options=(--tool "${check}" --error-exitcode 99)
    if [[ "${check}" == memcheck ]]; then
        sanitizer_options+=(--leak-check full)
    fi
    compute-sanitizer "${sanitizer_options[@]}" \
        --log-file "${report_dir}/${check}.txt" \
        "${build_dir}/bin/boids_tests" --quick \
        2>&1 | tee "${report_dir}/${check}-tests.txt"
done

printf 'Validation passed. Reports: %s\n' "${report_dir}"
