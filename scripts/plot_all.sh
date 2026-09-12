#!/usr/bin/env bash
# Regenerate the figures used in README.md from the recorded, matched cohorts.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python_bin="${BOIDS_PYTHON:-python3}"
main_csv="${1:-results/benchmarks/full/measurements.csv}"
extra_csv="${2:-results/benchmarks/block32/measurements.csv}"
dense_csv="${3:-results/benchmarks/dense/measurements.csv}"

plot() {
    "${python_bin}" scripts/plot_results.py --input "${main_csv}" "${extra_csv}" "${dense_csv}" \
        --output-dir results/plots "$@"
}
plot --plots scaling --modes naive,scattered,coherent \
    --boid-counts 1000,5000,10000,20000,50000,100000 \
    --summary-csv scaling-summary.csv
plot --plots blocks --boid-counts 10000,100000 \
    --summary-csv blocks-summary.csv
plot --plots cells --modes scattered,coherent --searches fixed \
    --boid-counts 10000,100000 --summary-csv cells-summary.csv
plot --plots speedups --modes coherent,shared --block-sizes 128 \
    --boid-counts 100000,250000,1000000,2000000,4000000 --summary-csv extras128-summary.csv
plot --plots speedups --modes coherent,shared --block-sizes 32 \
    --boid-counts 250000,1000000 --speedups-file speedups_block32.png \
    --summary-csv extras32-summary.csv
plot --plots phases --modes scattered,coherent,shared --phase-boids 100000 \
    --summary-csv phases-summary.csv
