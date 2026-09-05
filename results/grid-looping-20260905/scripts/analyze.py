#!/usr/bin/env python3
"""Validate measured Grid-Looping CSV observations and regenerate summaries/figures.

Usage: python results/grid-looping-20260905/scripts/analyze.py
Inputs are read only. This script does not launch benchmarks or use a GPU.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parents[1]
POPULATIONS = (1000, 5000, 10000, 20000)
ALGORITHMS = ("scattered", "coherent")
REPEATS = (1, 2, 3, 4, 5)
# configuration: (search mode, fixed preset, actual width)
CONFIGURATIONS = {
    "fixed8": ("fixed", 8, 10.0),
    "fixed27": ("fixed", 27, 5.0),
    "dynamic10": ("dynamic", 0, 10.0),
    "dynamic5": ("dynamic", 0, 5.0),
    "dynamic7p5": ("dynamic", 0, 7.5),
    "dynamic2p5": ("dynamic", 0, 2.5),
}
BASE_COLUMNS = (
    "algorithm,grid_search_mode,fixed_neighbor_cells,compiled_grid_search_mode,"
    "compiled_fixed_neighbor_cells,boids,block_size,dt,seed,warmup_steps,measured_steps,"
    "repeat,wall_ms_per_step,cuda_ms_per_step,steps_per_second,gpu_name,"
    "compute_capability,cuda_runtime_version,cuda_driver_version,build_config,"
    "device_index,grid_cell_width,grid_side_count,grid_cell_count"
).split(",")
EXTRA_COLUMNS = ["configuration", "collection_repeat", "sequence"]
INT_COLUMNS = {
    "fixed_neighbor_cells", "compiled_fixed_neighbor_cells", "boids", "block_size",
    "seed", "warmup_steps", "measured_steps", "repeat", "cuda_runtime_version",
    "cuda_driver_version", "device_index", "grid_side_count", "grid_cell_count",
    "collection_repeat", "sequence",
}
FLOAT_COLUMNS = {
    "dt", "wall_ms_per_step", "cuda_ms_per_step", "steps_per_second", "grid_cell_width",
}
COLORS = {"scattered": "#0072B2", "coherent": "#D55E00"}
LABELS = {"scattered": "Scattered", "coherent": "Coherent"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_and_validate() -> tuple[list[dict], dict]:
    path = ROOT / "raw" / "headless.csv"
    contents = path.read_bytes()
    reader = csv.DictReader(io.StringIO(contents.decode("utf-8-sig"), newline=""))
    expected_columns = BASE_COLUMNS + EXTRA_COLUMNS
    require(reader.fieldnames is not None, "Input CSV has no header")
    require(len(reader.fieldnames) == len(expected_columns)
            and set(reader.fieldnames) == set(expected_columns),
            "Input CSV header must contain the new headless schema and collection metadata")
    rows = list(reader)
    require(len(rows) == 240, f"Expected 240 observations, found {len(rows)}")
    observed = set()
    for line, row in enumerate(rows, start=2):
        require(None not in row and all(value not in (None, "") for value in row.values()),
                f"Malformed/incomplete row at CSV line {line}")
        for name in INT_COLUMNS:
            text = row[name]
            require(text.isascii() and text.isdecimal(), f"Invalid integer {name} at line {line}")
            row[name] = int(text)
        for name in FLOAT_COLUMNS:
            row[name] = float(row[name])
            require(math.isfinite(row[name]), f"Non-finite {name} at line {line}")
        conf, algorithm, boids, repeat = (
            row["configuration"], row["algorithm"], row["boids"], row["collection_repeat"])
        require(conf in CONFIGURATIONS and algorithm in ALGORITHMS
                and boids in POPULATIONS and repeat in REPEATS,
                f"Unexpected configuration/population/repeat at line {line}")
        key = conf, algorithm, boids, repeat
        require(key not in observed, f"Duplicate observation {key}")
        observed.add(key)
        mode, cells, width = CONFIGURATIONS[conf]
        side = 2 * (math.floor(100.0 / width) + 1)
        require(row["grid_search_mode"] == row["compiled_grid_search_mode"] == mode,
                f"Search-mode mismatch at line {line}")
        require(row["fixed_neighbor_cells"] == row["compiled_fixed_neighbor_cells"] == cells,
                f"Fixed-preset mismatch at line {line}")
        require(row["grid_cell_width"] == width and row["grid_side_count"] == side
                and row["grid_cell_count"] == side ** 3,
                f"Grid width/dimensions mismatch at line {line}")
        require(row["block_size"] == 128 and row["seed"] == 1
                and row["warmup_steps"] == 100 and row["measured_steps"] == 500,
                f"Measurement protocol mismatch at line {line}")
        require(math.isclose(row["dt"], 0.2, rel_tol=0.0, abs_tol=1e-8)
                and row["repeat"] == 1 and row["build_config"] == "Release",
                f"Timestep/fresh-process repeat/build mismatch at line {line}")
        require(row["device_index"] == 0 and row["cuda_runtime_version"] > 0
                and row["cuda_driver_version"] > 0,
                f"Invalid device metadata at line {line}")
        require(row["wall_ms_per_step"] > 0 and row["cuda_ms_per_step"] >= 0
                and row["steps_per_second"] > 0,
                f"Invalid elapsed time or throughput at line {line}")
        require(math.isclose(row["steps_per_second"], 1000.0 / row["wall_ms_per_step"],
                             rel_tol=1e-12, abs_tol=0.0),
                f"Throughput does not match wall time at line {line}")
    expected = {(c, a, n, r) for c in CONFIGURATIONS for a in ALGORITHMS
                for n in POPULATIONS for r in REPEATS}
    require(observed == expected, "Experiment matrix has missing or extra observations")
    require(sorted(row["sequence"] for row in rows) == list(range(1, 241)),
            "Sequence labels must be unique and cover 1 through 240")
    environment_columns = ("gpu_name", "compute_capability", "cuda_runtime_version",
                           "cuda_driver_version", "device_index", "build_config")
    require(len({tuple(row[name] for name in environment_columns) for row in rows}) == 1,
            "Device or build metadata differs between observations")
    provenance = {
        "status": "passed",
        "input": str(path.relative_to(ROOT)).replace("\\", "/"),
        "sha256": hashlib.sha256(contents).hexdigest(),
        "observations": len(rows),
        "configurations": len(CONFIGURATIONS),
        "groups": 48,
        "samples_per_group": 5,
        "device": {name: rows[0][name] for name in environment_columns},
        "protocol": {
            "block_size": 128, "seed": 1, "dt": rows[0]["dt"],
            "warmup_steps": 100, "measured_steps": 500,
            "native_repeat": 1, "collection_repeats": list(REPEATS),
            "summary": "median and observed min-max of five independent process samples",
            "speedup": "fixed median wall time / dynamic median wall time at equal cell width",
        },
    }
    return rows, provenance


def summarize(rows: list[dict]) -> list[dict]:
    groups = {}
    for row in rows:
        key = row["configuration"], row["algorithm"], row["boids"]
        groups.setdefault(key, []).append(row)
    result = []
    for conf, (mode, cells, width) in CONFIGURATIONS.items():
        for algorithm in ALGORITHMS:
            for boids in POPULATIONS:
                samples = groups[conf, algorithm, boids]
                record = {
                    "configuration": conf, "algorithm": algorithm, "boids": boids,
                    "grid_search_mode": mode, "fixed_neighbor_cells": cells,
                    "grid_cell_width": width, "block_size": 128, "samples": len(samples),
                }
                for metric in ("wall_ms_per_step", "cuda_ms_per_step", "steps_per_second"):
                    values = [sample[metric] for sample in samples]
                    record[f"{metric}_median"] = statistics.median(values)
                    record[f"{metric}_min"] = min(values)
                    record[f"{metric}_max"] = max(values)
                result.append(record)
    require(len(result) == 48, "Summary does not contain 48 groups")
    return result


def compute_speedups(summary: list[dict]) -> list[dict]:
    groups = {(row["configuration"], row["algorithm"], row["boids"]): row
              for row in summary}
    result = []
    for width, fixed, dynamic in ((10.0, "fixed8", "dynamic10"),
                                  (5.0, "fixed27", "dynamic5")):
        for algorithm in ALGORITHMS:
            for boids in POPULATIONS:
                fixed_time = groups[fixed, algorithm, boids]["wall_ms_per_step_median"]
                dynamic_time = groups[dynamic, algorithm, boids]["wall_ms_per_step_median"]
                result.append({
                    "algorithm": algorithm, "boids": boids, "grid_cell_width": width,
                    "fixed_configuration": fixed, "dynamic_configuration": dynamic,
                    "fixed_wall_ms_per_step_median": fixed_time,
                    "dynamic_wall_ms_per_step_median": dynamic_time,
                    "dynamic_over_fixed_speedup": fixed_time / dynamic_time,
                })
    require(len(result) == 16, "Speedup table does not contain 16 matched comparisons")
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw_figure(summary: list[dict], speedups: list[dict]) -> dict:
    sys.dont_write_bytecode = True
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "build" / "boids-analysis-matplotlib-cache"))
    try:
        import matplotlib
    except ModuleNotFoundError:
        # Optional local fallback; a normal installation via requirements.txt works elsewhere.
        fallback = PROJECT_ROOT / "build" / "boids-analysis-deps"
        if not fallback.is_dir():
            raise
        sys.path.insert(0, str(fallback))
        import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 12, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "svg.fonttype": "none", "svg.hashsalt": "boids-grid-looping",
        "savefig.facecolor": "white",
    })
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.6, 4.9))
    fig.subplots_adjust(left=0.073, right=0.985, bottom=0.20, top=0.77, wspace=0.27)
    fig.suptitle("Grid-Looping: matched widths and cell-width tuning", x=0.53, y=0.975,
                 fontsize=15, fontweight="bold")
    fig.text(0.53, 0.908,
             "Headless | block size 128 | 100 warmup + 500 measured steps | 5 independent runs",
             ha="center", fontsize=10, color="#555555")
    left.axhline(1.0, color="#888888", linewidth=1, linestyle=":", zorder=1)
    for algorithm in ALGORITHMS:
        for width, style, marker in ((10.0, "-", "o"), (5.0, "--", "s")):
            points = sorted((row for row in speedups if row["algorithm"] == algorithm
                             and row["grid_cell_width"] == width), key=lambda row: row["boids"])
            left.plot([row["boids"] for row in points],
                      [row["dynamic_over_fixed_speedup"] for row in points],
                      color=COLORS[algorithm], linestyle=style, marker=marker,
                      linewidth=1.8, markersize=4.8,
                      label=f"{LABELS[algorithm]}, w={width:g}")
    left.set_title("Dynamic / fixed speedup at equal width", loc="left", pad=13)
    left.set_xlabel("Boid count")
    left.set_ylabel("Speedup (1x = equal wall time)")
    left.set_xticks(POPULATIONS, ["1k", "5k", "10k", "20k"])
    left.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}x"))
    left.grid(axis="y", color="#E2E2E2", linewidth=0.7)
    left.legend(fontsize=8.6, ncol=2, loc="best", frameon=True, framealpha=0.95,
                edgecolor="#dddddd", columnspacing=0.9)

    for algorithm in ALGORITHMS:
        points = sorted((row for row in summary if row["algorithm"] == algorithm
                         and row["boids"] == 10000 and row["grid_search_mode"] == "dynamic"),
                        key=lambda row: row["grid_cell_width"])
        values = [row["steps_per_second_median"] for row in points]
        errors = [[value - row["steps_per_second_min"] for value, row in zip(values, points)],
                  [row["steps_per_second_max"] - value for value, row in zip(values, points)]]
        right.errorbar([row["grid_cell_width"] for row in points], values, yerr=errors,
                       color=COLORS[algorithm], marker="o", linewidth=1.8,
                       markersize=4.8, capsize=3.5, label=LABELS[algorithm])
    right.set_title("Dynamic search at 10,000 boids", loc="left", pad=13)
    right.set_xlabel("Cell width (maximum rule radius = 5)")
    right.set_ylabel("Throughput (simulation steps/s)")
    right.set_xticks([2.5, 5.0, 7.5, 10.0])
    right.set_ylim(bottom=0)
    right.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    right.grid(axis="y", color="#E2E2E2", linewidth=0.7)
    right.legend(fontsize=9, loc="best", frameon=False)
    fig.text(0.073, 0.068,
             "Left: fixed median wall time / dynamic median wall time; values above 1x favor dynamic search.",
             fontsize=9, color="#555555")
    fig.text(0.073, 0.030,
             "Right: median throughput; error bars show the observed min-max across five runs, not confidence intervals.",
             fontsize=9, color="#555555")
    directory = ROOT / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / "grid-looping.png", dpi=220)
    fig.savefig(directory / "grid-looping.svg", metadata={"Date": None})
    plt.close(fig)
    return {"matplotlib": matplotlib.__version__}


def main() -> None:
    rows, validation = load_and_validate()
    summary = summarize(rows)
    speedups = compute_speedups(summary)
    validation["plot_environment"] = draw_figure(summary, speedups)
    write_csv(ROOT / "summary" / "summary.csv", summary)
    write_csv(ROOT / "summary" / "speedups.csv", speedups)
    validation["matched_speedup_comparisons"] = len(speedups)
    path = ROOT / "summary" / "validation.json"
    path.write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
    print("Validated 240 measurements; wrote 48 summary groups, 16 matched-width comparisons, and PNG/SVG figures.")


if __name__ == "__main__":
    main()
