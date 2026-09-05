#!/usr/bin/env python3
"""Validate recorded Shared-Memory measurements and regenerate summaries/figures.

Run: python results/shared-memory-20260905/scripts/analyze.py [--input COLLECTION_DIR]
Inputs are read only. No benchmarks or GPU work are launched by this script.
Install plotting dependencies from this script directory's requirements.txt.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parents[1]
POPULATIONS = (1000, 5000, 10000, 20000, 50000, 100000)
REPEATS = (1, 2, 3, 4, 5)
VERIFY_LOCAL = False
WORK_DIR = PROJECT_ROOT / "build/shared-memory-work"
# name: (effective/compiled kernel label, compiled tile size)
CONFIGURATIONS = {
    "global": ("global", 32),
    "grouped_global": ("grouped_global", 32),
    "shared32": ("shared", 32),
    "shared64": ("shared", 64),
    "shared128": ("shared", 128),
}
SHARED = ("shared32", "shared64", "shared128")
BASE_COLUMNS = (
    "algorithm,grid_search_mode,fixed_neighbor_cells,compiled_grid_search_mode,"
    "compiled_fixed_neighbor_cells,boids,block_size,dt,seed,warmup_steps,measured_steps,"
    "repeat,wall_ms_per_step,cuda_ms_per_step,steps_per_second,gpu_name,"
    "compute_capability,cuda_runtime_version,cuda_driver_version,build_config,"
    "device_index,grid_cell_width,grid_side_count,grid_cell_count,coherent_kernel,"
    "compiled_coherent_kernel,shared_tile_size,compiled_shared_tile_size"
).split(",")
EXTRA_COLUMNS = ["configuration", "collection_repeat", "sequence"]
INT_COLUMNS = {
    "fixed_neighbor_cells", "compiled_fixed_neighbor_cells", "boids", "block_size",
    "seed", "warmup_steps", "measured_steps", "repeat", "cuda_runtime_version",
    "cuda_driver_version", "device_index", "grid_side_count", "grid_cell_count",
    "shared_tile_size", "compiled_shared_tile_size", "collection_repeat", "sequence",
}
FLOAT_COLUMNS = {
    "dt", "wall_ms_per_step", "cuda_ms_per_step", "steps_per_second", "grid_cell_width",
}
METRICS = ("wall_ms_per_step", "cuda_ms_per_step", "steps_per_second")
LABELS = {
    "global": "Original global", "grouped_global": "Grouped global (tile 32)",
    "shared32": "Shared: tile 32", "shared64": "Shared: tile 64",
    "shared128": "Shared: tile 128",
}
COLORS = {
    "global": "#404040", "grouped_global": "#CC79A7", "shared32": "#0072B2",
    "shared64": "#D55E00", "shared128": "#009E73",
}
MARKERS = {"global": "o", "grouped_global": "D", "shared32": "s", "shared64": "^", "shared128": "v"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(contents: bytes) -> str:
    return hashlib.sha256(contents).hexdigest()


def valid_hash(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def validate_provenance(raw: bytes, text_rows: list[dict]) -> dict:
    manifest = json.loads((ROOT / "collection.json").read_text(encoding="utf-8-sig"))
    require(manifest["raw_sha256"] == sha256(raw), "Raw CSV hash does not match collection.json")
    protocol = {"warmup": 100, "steps": 500, "seed": 1, "independent_repeats": 5,
                "block_size": 128, "fixed_neighbor_cells": 27, "grid_cell_width": 5}
    for name, expected in protocol.items():
        require(manifest[name] == expected, f"Manifest protocol mismatch: {name}")
    require(manifest["dt"] == 0.2, "Manifest timestep mismatch")
    expected_configs = [[name, 0 if mode == "global" else 1 if mode == "grouped_global" else 2, tile]
                        for name, (mode, tile) in CONFIGURATIONS.items()]
    require(manifest["configurations"] == expected_configs, "Manifest configuration matrix mismatch")
    require(manifest["populations"] == list(POPULATIONS), "Manifest population matrix mismatch")
    binaries = manifest["binaries"]
    require(set(binaries) == set(CONFIGURATIONS) and all(valid_hash(h) for h in binaries.values()),
            "Missing or malformed benchmark binary hashes")
    source_hashes = manifest["source_sha256"]
    require(source_hashes and all(valid_hash(h) for h in source_hashes.values()),
            "Missing or malformed source hashes")
    with zipfile.ZipFile(ROOT / "source-snapshot.zip") as archive:
        names = archive.namelist()
        normalized = {name.replace("\\", "/"): digest for name, digest in source_hashes.items()}
        require(len(normalized) == len(source_hashes), "Duplicate normalized source hash paths")
        require(len(names) == len(set(names)) and set(names) == set(normalized),
                "Source snapshot files differ from the manifest")
        for name, digest in normalized.items():
            require(sha256(archive.read(name)) == digest, f"Source snapshot hash mismatch: {name}")
    cases = manifest["cases"]
    require(len(cases) == len(text_rows), "Manifest case count differs from raw observations")
    require([case["sequence"] for case in cases] == list(range(1, len(cases) + 1)),
            "Manifest sequence is incomplete or out of order")
    local_samples = 0
    for case, row in zip(cases, text_rows):
        for key in ("sequence", "boids", "collection_repeat"):
            require(case[key] == int(row[key]), f"Manifest/CSV mismatch at sequence {row['sequence']}: {key}")
        require(case["configuration"] == row["configuration"], "Manifest/CSV configuration mismatch")
        require(valid_hash(case["source_csv_sha256"]), "Malformed source sample hash")
        # Optional local verification; build artifacts are not required to reproduce published plots.
        sample = WORK_DIR / "logs" / f"sample-{case['sequence']:03}.csv"
        if VERIFY_LOCAL:
            require(sample.is_file(), f"Missing native sample for --verify-local: {sample}")
            sample_bytes = sample.read_bytes()
            require(sha256(sample_bytes) == case["source_csv_sha256"], f"Native sample hash mismatch: {sample}")
            native = csv.DictReader(io.StringIO(sample_bytes.decode("utf-8-sig"), newline=""))
            require(native.fieldnames == BASE_COLUMNS, "Native sample has an unexpected schema")
            require(list(native) == [{name: row[name] for name in BASE_COLUMNS}],
                    f"Combined row differs from native sample: {sample}")
            local_samples += 1
    local_binaries = 0
    for name, digest in binaries.items():
        binary = WORK_DIR / "binaries" / name / "cis5650_boids_benchmark.exe"
        if VERIFY_LOCAL:
            require(binary.is_file(), f"Missing local binary for --verify-local: {binary}")
            require(sha256(binary.read_bytes()) == digest, f"Local benchmark binary hash mismatch: {name}")
            local_binaries += 1
    return {
        "raw_sha256": sha256(raw), "source_snapshot_files_verified": len(source_hashes),
        "recorded_binary_hashes": len(binaries), "local_binary_hashes_verified": local_binaries,
        "recorded_sample_hashes": len(cases), "local_native_sample_hashes_verified": local_samples,
        "note": "Local build artifacts from --work-dir are checked only with --verify-local; source-snapshot and raw hashes are always checked.",
    }


def load_and_validate() -> tuple[list[dict], dict]:
    path = ROOT / "raw/headless.csv"
    contents = path.read_bytes()
    reader = csv.DictReader(io.StringIO(contents.decode("utf-8-sig"), newline=""))
    require(reader.fieldnames == BASE_COLUMNS + EXTRA_COLUMNS, "Unexpected CSV schema or column order")
    text_rows = list(reader)
    expected = {(c, n, r) for c in CONFIGURATIONS for n in POPULATIONS for r in REPEATS}
    require(len(text_rows) == len(expected), f"Expected {len(expected)} observations, found {len(text_rows)}")
    rows, observed = [], set()
    for line, text_row in enumerate(text_rows, start=2):
        require(None not in text_row and all(value not in (None, "") for value in text_row.values()),
                f"Malformed/incomplete row at CSV line {line}")
        row = dict(text_row)
        for name in INT_COLUMNS:
            value = row[name]
            require(value.isascii() and value.isdecimal(), f"Invalid integer {name} at line {line}")
            row[name] = int(value)
        for name in FLOAT_COLUMNS:
            row[name] = float(row[name])
            require(math.isfinite(row[name]), f"Non-finite {name} at line {line}")
        key = row["configuration"], row["boids"], row["collection_repeat"]
        require(key in expected and key not in observed, f"Unexpected or duplicate observation {key}")
        observed.add(key)
        mode, tile = CONFIGURATIONS[row["configuration"]]
        require(row["algorithm"] == "coherent" and row["coherent_kernel"] == row["compiled_coherent_kernel"] == mode,
                f"Algorithm or kernel mismatch at line {line}")
        require(row["shared_tile_size"] == (tile if mode == "shared" else 0)
                and row["compiled_shared_tile_size"] == tile, f"Tile size mismatch at line {line}")
        require(row["grid_search_mode"] == row["compiled_grid_search_mode"] == "fixed"
                and row["fixed_neighbor_cells"] == row["compiled_fixed_neighbor_cells"] == 27,
                f"Search-mode mismatch at line {line}")
        require(row["grid_cell_width"] == 5.0 and row["grid_side_count"] == 42
                and row["grid_cell_count"] == 42 ** 3, f"Grid geometry mismatch at line {line}")
        require(row["block_size"] == 128 and row["seed"] == 1 and row["warmup_steps"] == 100
                and row["measured_steps"] == 500, f"Measurement protocol mismatch at line {line}")
        require(math.isclose(row["dt"], 0.2, rel_tol=0.0, abs_tol=1e-8)
                and row["repeat"] == 1 and row["build_config"] == "Release",
                f"Timestep/fresh-process repeat/build mismatch at line {line}")
        require(row["device_index"] == 0 and row["cuda_runtime_version"] > 0
                and row["cuda_driver_version"] > 0, f"Invalid device metadata at line {line}")
        require(row["wall_ms_per_step"] > 0 and row["cuda_ms_per_step"] >= 0
                and row["steps_per_second"] > 0, f"Invalid timing at line {line}")
        require(math.isclose(row["steps_per_second"], 1000.0 / row["wall_ms_per_step"], rel_tol=1e-12),
                f"Throughput does not match wall time at line {line}")
        require(row["collection_repeat"] == (row["sequence"] - 1) // 30 + 1,
                f"Sequence does not match its collection round at line {line}")
        rows.append(row)
    require(observed == expected, "Experiment matrix has missing or extra observations")
    require([row["sequence"] for row in rows] == list(range(1, len(rows) + 1)),
            "Raw sequence must be unique, complete, and ordered")
    environment_columns = ("gpu_name", "compute_capability", "cuda_runtime_version",
                           "cuda_driver_version", "device_index", "build_config")
    require(len({tuple(row[name] for name in environment_columns) for row in rows}) == 1,
            "Device or build metadata differs between observations")
    validation = {
        "status": "passed", "observations": len(rows), "configurations": len(CONFIGURATIONS),
        "groups": len(CONFIGURATIONS) * len(POPULATIONS), "samples_per_group": len(REPEATS),
        "device": {name: rows[0][name] for name in environment_columns},
        "provenance": validate_provenance(contents, text_rows),
        "protocol": {
            "algorithm": "coherent", "fixed_neighbor_cells": 27, "grid_cell_width": 5,
            "block_size": 128, "seed": 1, "dt": rows[0]["dt"], "warmup_steps": 100,
            "measured_steps": 500, "native_repeat": 1, "collection_repeats": list(REPEATS),
            "scope": "Complete simulation steps including grouped-query setup, when applicable",
            "summary": "Median and observed min-max across five independent fresh-process samples",
            "speedup": "Baseline median wall time / shared median wall time; values above 1 favor shared",
            "speedup_envelope": "Baseline min / shared max through baseline max / shared min; not a confidence interval",
            "grouped_global_control_tile_size": 32,
            "attribution": "Shared32 matches grouped-global query mapping and batch size; shared64/shared128 also change batching",
        },
    }
    return rows, validation


def summarize(rows: list[dict]) -> list[dict]:
    groups = {}
    for row in rows:
        groups.setdefault((row["configuration"], row["boids"]), []).append(row)
    result = []
    for conf, (mode, tile) in CONFIGURATIONS.items():
        for boids in POPULATIONS:
            samples = groups[conf, boids]
            record = {
                "configuration": conf, "algorithm": "coherent", "boids": boids,
                "coherent_kernel": mode, "shared_tile_size": tile if mode == "shared" else 0,
                "compiled_shared_tile_size": tile, "fixed_neighbor_cells": 27,
                "grid_cell_width": 5, "block_size": 128, "samples": len(samples),
            }
            for metric in METRICS:
                values = [sample[metric] for sample in samples]
                record[f"{metric}_median"] = statistics.median(values)
                record[f"{metric}_min"] = min(values)
                record[f"{metric}_max"] = max(values)
            result.append(record)
    return result


def compute_speedups(summary: list[dict]) -> list[dict]:
    groups = {(row["configuration"], row["boids"]): row for row in summary}
    result = []
    for conf in SHARED:
        for boids in POPULATIONS:
            shared = groups[conf, boids]
            record = {"shared_configuration": conf, "shared_tile_size": CONFIGURATIONS[conf][1],
                      "boids": boids, "grouped_global_control_tile_size": 32,
                      "shared_wall_ms_per_step_median": shared["wall_ms_per_step_median"]}
            for baseline in ("global", "grouped_global"):
                reference = groups[baseline, boids]
                med, low, high = (reference[f"wall_ms_per_step_{stat}"] for stat in ("median", "min", "max"))
                record[f"{baseline}_wall_ms_per_step_median"] = med
                prefix = f"shared_over_{baseline}"
                record[f"{prefix}_speedup"] = med / shared["wall_ms_per_step_median"]
                record[f"{prefix}_envelope_low"] = low / shared["wall_ms_per_step_max"]
                record[f"{prefix}_envelope_high"] = high / shared["wall_ms_per_step_min"]
                record[f"{prefix}_wall_time_reduction_percent"] = 100 * (1 - shared["wall_ms_per_step_median"] / med)
                record[f"{prefix}_observed_ranges_overlap"] = (
                    max(low, shared["wall_ms_per_step_min"]) <= min(high, shared["wall_ms_per_step_max"]))
            result.append(record)
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw_figure(summary: list[dict], speedups: list[dict]) -> dict:
    sys.dont_write_bytecode = True
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "build/boids-analysis-matplotlib-cache"))
    try:
        import matplotlib
    except ModuleNotFoundError:
        fallback = PROJECT_ROOT / "build/boids-analysis-deps"
        if not fallback.is_dir():
            raise
        sys.path.insert(0, str(fallback))
        import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullLocator

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
        "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "svg.fonttype": "none", "svg.hashsalt": "boids-shared-memory",
        "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))
    fig.subplots_adjust(left=0.055, right=0.988, bottom=0.25, top=0.72, wspace=0.29)
    fig.suptitle("Shared memory: complete-step performance and attribution", x=0.52, y=0.973,
                 fontsize=16, fontweight="bold")
    fig.text(0.52, 0.913,
             "Coherent | fixed 27 cells, width 5 | block 128 | 100 warmup + 500 measured steps | 5 independent runs",
             ha="center", fontsize=10, color="#555555")
    for conf in CONFIGURATIONS:
        points = [row for row in summary if row["configuration"] == conf]
        values = [row["steps_per_second_median"] for row in points]
        errors = [[value - row["steps_per_second_min"] for value, row in zip(values, points)],
                  [row["steps_per_second_max"] - value for value, row in zip(values, points)]]
        axes[0].errorbar(POPULATIONS, values, yerr=errors, color=COLORS[conf],
                         marker=MARKERS[conf], linestyle="--" if conf == "grouped_global" else "-",
                         linewidth=1.6, markersize=4.5, capsize=3, label=LABELS[conf])
    axes[0].set_title("A  Complete-step throughput", loc="left", pad=12)
    axes[0].set_ylabel("Simulation steps/s (log scale)")
    axes[0].set_yscale("log")
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    axes[0].yaxis.set_minor_locator(NullLocator())
    for axis, baseline, title in zip(axes[1:], ("global", "grouped_global"),
                                      ("B  Shared / original global", "C  Shared / grouped global (tile 32)")):
        axis.axhline(1.0, color="#888888", linewidth=1, linestyle=":", zorder=1)
        max_high = 1.0
        for conf in SHARED:
            points = [row for row in speedups if row["shared_configuration"] == conf]
            prefix = f"shared_over_{baseline}"
            values = [row[f"{prefix}_speedup"] for row in points]
            low = [row[f"{prefix}_envelope_low"] for row in points]
            high = [row[f"{prefix}_envelope_high"] for row in points]
            axis.plot(POPULATIONS, values, color=COLORS[conf], marker=MARKERS[conf],
                      linewidth=1.7, markersize=4.5)
            axis.fill_between(POPULATIONS, low, high, color=COLORS[conf], alpha=0.12)
            max_high = max(max_high, *high)
        axis.set_title(title, loc="left", pad=12)
        axis.set_ylabel("Speedup (above 1x favors shared)")
        axis.set_ylim(0, max_high * 1.08)
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}x"))
    for axis in axes:
        axis.set_xscale("log")
        axis.set_xlabel("Boid count (log scale)")
        axis.set_xticks(POPULATIONS, ["1k", "5k", "10k", "20k", "50k", "100k"])
        axis.xaxis.set_minor_locator(NullLocator())
        axis.grid(axis="y", color="#E2E2E2", linewidth=0.7)
        axis.tick_params(axis="x", labelsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.875),
               ncol=5, frameon=False, fontsize=9.5, columnspacing=2.0)
    fig.text(0.055, 0.135,
             "A: median throughput; bars show observed min-max. B/C: baseline median wall time / shared median wall time.",
             fontsize=9.5, color="#555555")
    fig.text(0.055, 0.089,
             "Bands: baseline min / shared max through baseline max / shared min; these envelopes are not confidence intervals.",
             fontsize=9.5, color="#555555")
    fig.text(0.055, 0.043,
             "C uses the same query grouping; only shared tile 32 also matches control batching. All timings include setup and complete steps.",
             fontsize=9.5, color="#555555")
    directory = ROOT / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / "shared-memory.png", dpi=220)
    fig.savefig(directory / "shared-memory.svg", metadata={"Date": None})
    plt.close(fig)
    return {"matplotlib": matplotlib.__version__}


def main() -> None:
    global ROOT, VERIFY_LOCAL, WORK_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT,
                        help="Collection directory containing raw/headless.csv, collection.json, and source-snapshot.zip")
    parser.add_argument("--verify-local", action="store_true",
                        help="Also require and verify the original 150 sample CSVs and five binaries in build/shared-memory-work")
    parser.add_argument("--work-dir", type=Path, default=WORK_DIR,
                        help="Local collector work directory for --verify-local (default: build/shared-memory-work)")
    options = parser.parse_args()
    ROOT = options.input.resolve()
    VERIFY_LOCAL = options.verify_local
    WORK_DIR = options.work_dir.resolve()
    rows, validation = load_and_validate()
    summary = summarize(rows)
    speedups = compute_speedups(summary)
    require(len(summary) == 30 and len(speedups) == 18, "Unexpected summary dimensions")
    validation["speedup_comparisons"] = len(speedups) * 2
    validation["speedup_ranges"] = {}
    for baseline in ("global", "grouped_global"):
        prefix = f"shared_over_{baseline}"
        entries = {}
        for conf in ("all_tiles", *SHARED):
            points = [row for row in speedups if conf == "all_tiles" or row["shared_configuration"] == conf]
            values = [row[f"{prefix}_speedup"] for row in points]
            entries[conf] = {
                "minimum": min(values), "maximum": max(values), "comparisons": len(values),
                "medians_above_1": sum(value > 1 for value in values),
                "observed_ranges_overlap": sum(row[f"{prefix}_observed_ranges_overlap"] for row in points),
            }
        validation["speedup_ranges"][f"vs_{baseline}"] = entries
    validation["best_configuration_by_population"] = [
        {"boids": n, "configuration": min((row for row in summary if row["boids"] == n),
                                           key=lambda row: row["wall_ms_per_step_median"])["configuration"]}
        for n in POPULATIONS
    ]
    validation["plot_environment"] = draw_figure(summary, speedups)
    write_csv(ROOT / "summary/summary.csv", summary)
    write_csv(ROOT / "summary/speedups.csv", speedups)
    (ROOT / "summary/validation.json").write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
    print("Validated 150 measurements; wrote 30 groups, 36 baseline comparisons, and PNG/SVG figures.")


if __name__ == "__main__":
    main()
