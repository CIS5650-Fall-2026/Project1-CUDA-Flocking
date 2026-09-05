#!/usr/bin/env python3
"""Validate the complete Boids experiment matrix and produce CSV/PNG/SVG results.

Run with the bundled Python runtime. Inputs are the three CSV files in ../raw.
This script never runs a GPU executable and never edits raw observations.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import sys
import zipfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parents[1]
PLOT_DEPS = PROJECT_ROOT / "build" / "boids-analysis-deps"
if PLOT_DEPS.is_dir():
    sys.path.insert(0, str(PLOT_DEPS))
sys.dont_write_bytecode = True
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "build" / "boids-analysis-matplotlib-cache"))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, ScalarFormatter, NullLocator, NullFormatter, LogLocator

N_VALUES = (1000, 5000, 10000, 20000)
B_VALUES = (64, 128, 256, 512)
CONFIGS = (
    ("naive", 0, "naive"),
    ("scattered", 8, "s8"),
    ("coherent", 8, "c8"),
    ("scattered", 27, "s27"),
    ("coherent", 27, "c27"),
)
CONFIG_ORDER = {code: index for index, (_, _, code) in enumerate(CONFIGS)}
LABELS = {
    "naive": "Naive", "s8": "Scattered (8 cells)", "c8": "Coherent (8 cells)",
    "s27": "Scattered (27 cells)", "c27": "Coherent (27 cells)",
}
STYLES = {
    "naive": dict(color="#444444", marker="o", linestyle="-"),
    "s8": dict(color="#0072B2", marker="s", linestyle="-"),
    "c8": dict(color="#D55E00", marker="^", linestyle="-"),
    "s27": dict(color="#0072B2", marker="s", linestyle="--"),
    "c27": dict(color="#D55E00", marker="^", linestyle="--"),
}
HEADLESS_HEADER = (
    "algorithm,neighbor_cells,compiled_neighbor_cells,boids,block_size,dt,seed,"
    "warmup_steps,measured_steps,repeat,wall_ms_per_step,cuda_ms_per_step,"
    "steps_per_second,gpu_name,compute_capability,cuda_runtime_version,"
    "cuda_driver_version,build_config,device_index,grid_cell_width,grid_side_count,grid_cell_count"
).split(",")
VISUAL_HEADER = (
    "mode,algorithm,neighbor_cells,compiled_neighbor_cells,boids,block_size,dt,seed,"
    "warmup_frames,measured_frames,repeat,total_wall_ms,wall_ms_per_frame,fps,"
    "window_width,window_height,framebuffer_width,framebuffer_height,point_size,"
    "camera_theta,camera_phi,camera_zoom,look_at_x,look_at_y,look_at_z,"
    "swap_interval_requested,device_index,gpu_name,compute_capability,"
    "cuda_runtime_version,cuda_driver_version,gl_renderer,gl_version,build_config,"
    "grid_cell_width,grid_side_count,grid_cell_count"
).split(",")
INT_FIELDS = {
    "neighbor_cells", "compiled_neighbor_cells", "boids", "block_size", "seed",
    "warmup_steps", "measured_steps", "warmup_frames", "measured_frames", "repeat",
    "cuda_runtime_version", "cuda_driver_version", "device_index", "grid_side_count",
    "grid_cell_count", "window_width", "window_height", "framebuffer_width",
    "framebuffer_height", "point_size", "swap_interval_requested",
}
TEXT_FIELDS = {
    "mode", "algorithm", "gpu_name", "compute_capability", "build_config",
    "gl_renderer", "gl_version",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_raw(relative: str, header: list[str], expected_rows: int) -> tuple[pd.DataFrame, dict]:
    path = ROOT / relative
    run_archive = ROOT / "raw" / "runs.zip"
    if relative.startswith("raw/runs/") and run_archive.is_file():
        # Member names retain the original paths recorded by the collection audit.
        with zipfile.ZipFile(run_archive) as archive:
            contents = archive.read(relative)
    else:
        require(path.is_file(), f"Required input is missing: {relative}")
        contents = path.read_bytes()
    rows = list(csv.reader(io.StringIO(contents.decode("utf-8-sig"), newline="")))
    require(bool(rows) and rows[0] == header, f"Unexpected CSV header: {relative}")
    require(len(rows) - 1 == expected_rows,
            f"{relative}: expected {expected_rows} observations, found {len(rows) - 1}")
    require(all(len(row) == len(header) for row in rows[1:]),
            f"Malformed or incomplete CSV record: {relative}")
    data = pd.DataFrame(rows[1:], columns=header)
    for column in header:
        require(data[column].ne("").all(), f"Empty {column} in {relative}")
        if column not in TEXT_FIELDS:
            values = pd.to_numeric(data[column], errors="raise")
            require(np.isfinite(values.to_numpy(dtype=float)).all(),
                    f"Non-finite {column} in {relative}")
            if column in INT_FIELDS:
                require(np.equal(values, np.floor(values)).all(),
                        f"Noninteger {column} in {relative}")
                values = values.astype(np.int64)
            data[column] = values
    data["source_file"] = relative
    data["source_record"] = np.arange(2, len(data) + 2)
    provenance = {
        "file": relative, "sha256": hashlib.sha256(contents).hexdigest(),
        "bytes": len(contents), "rows": len(data),
    }
    return data, provenance


def check_common(data: pd.DataFrame, label: str) -> None:
    require(data["build_config"].eq("Release").all(), f"Non-Release result in {label}")
    require(data["seed"].eq(1).all(), f"Seed differs from protocol in {label}")
    require(np.isclose(data["dt"], float(np.float32(0.2)), rtol=0, atol=1e-8).all(),
            f"Timestep differs from 0.2f in {label}")
    require(data["device_index"].eq(0).all(), f"Device index differs from 0 in {label}")
    require(data["cuda_runtime_version"].gt(0).all() and data["cuda_driver_version"].gt(0).all(),
            f"Missing CUDA version metadata in {label}")
    mapping = {(algorithm, cells): code for algorithm, cells, code in CONFIGS}
    keys = list(zip(data["algorithm"], data["neighbor_cells"]))
    require(all(key in mapping for key in keys), f"Unknown algorithm/cell configuration in {label}")
    data["configuration"] = [mapping[key] for key in keys]
    for row in data.itertuples(index=False):
        if row.algorithm == "naive":
            require(row.compiled_neighbor_cells == 8,
                    f"Naive must have only the 8-cell compiled baseline in {label}")
            expected_width, expected_side, expected_count = 0.0, 0, 0
        else:
            require(row.compiled_neighbor_cells == row.neighbor_cells,
                    f"Compiled/effective cell mismatch in {label}")
            expected_width, expected_side, expected_count = (
                (10.0, 22, 10648) if row.neighbor_cells == 8 else (5.0, 42, 74088)
            )
        require(row.grid_cell_width == expected_width and row.grid_side_count == expected_side
                and row.grid_cell_count == expected_count,
                f"Unexpected grid metadata in {label}, record {row.source_record}")


def check_matrix(data: pd.DataFrame, expected: set[tuple], label: str) -> None:
    group_columns = ["configuration", "boids", "block_size"]
    actual = set(data[group_columns].itertuples(index=False, name=None))
    missing, extra = expected - actual, actual - expected
    require(not missing and not extra,
            f"{label} matrix mismatch. Missing={sorted(missing)}, extra={sorted(extra)}")
    require(not data.duplicated(group_columns + ["repeat"]).any(),
            f"Duplicate configuration/repeat in {label}; appended runs must not be pooled silently")
    for group, records in data.groupby(group_columns, sort=False):
        require(len(records) == 5 and set(records["repeat"]) == {1, 2, 3, 4, 5},
                f"{label} {group}: expected exactly repeats 1..5")


def prepare_data() -> tuple[pd.DataFrame, dict]:
    a1, p1 = read_raw("raw/A-headless.csv", HEADLESS_HEADER, 100)
    a2, p2 = read_raw("raw/A-visualized.csv", VISUAL_HEADER, 100)
    b, p3 = read_raw("raw/B-headless.csv", HEADLESS_HEADER, 75)
    expected_a = {(code, n, 128) for _, _, code in CONFIGS for n in N_VALUES}
    expected_b = {(code, 10000, block) for _, _, code in CONFIGS for block in (64, 256, 512)}
    for label, data, expected in (("A1", a1, expected_a), ("A2", a2, expected_a), ("B", b, expected_b)):
        check_common(data, label)
        check_matrix(data, expected, label)
    for label, data in (("A1", a1), ("B", b)):
        require(data["warmup_steps"].eq(100).all() and data["measured_steps"].eq(500).all(),
                f"Incorrect warmup/measured step counts in {label}")
        require(data["wall_ms_per_step"].gt(0).all() and data["cuda_ms_per_step"].ge(0).all(),
                f"Invalid elapsed times in {label}")
        require(np.isclose(data["steps_per_second"], 1000.0 / data["wall_ms_per_step"],
                           rtol=1e-10, atol=1e-8).all(), f"Inconsistent throughput calculation in {label}")
        data["mode"] = "headless"
        data["experiment"] = label
        data["wall_ms"] = data["wall_ms_per_step"]
        data["cuda_ms"] = data["cuda_ms_per_step"]
        data["throughput_fps"] = data["steps_per_second"]
        data["warmup_count"] = data["warmup_steps"]
        data["measured_count"] = data["measured_steps"]
    require(a2["mode"].eq("visualized").all(), "A2 contains a non-visualized record")
    require(a2["warmup_frames"].eq(100).all() and a2["measured_frames"].eq(500).all(),
            "A2 frame counts differ from protocol")
    require(a2["total_wall_ms"].gt(0).all() and a2["wall_ms_per_frame"].gt(0).all(),
            "Invalid elapsed times in A2")
    require(np.isclose(a2["wall_ms_per_frame"], a2["total_wall_ms"] / 500,
                       rtol=1e-10, atol=1e-10).all(), "Inconsistent A2 ms/frame")
    require(np.isclose(a2["fps"], 1000.0 / a2["wall_ms_per_frame"],
                       rtol=1e-10, atol=1e-8).all(), "Inconsistent A2 FPS")
    require(a2["swap_interval_requested"].eq(0).all(), "A2 did not request swap interval 0")
    visual_fixed = ["window_width", "window_height", "framebuffer_width", "framebuffer_height",
                    "point_size", "camera_theta", "camera_phi", "camera_zoom",
                    "look_at_x", "look_at_y", "look_at_z", "gl_renderer", "gl_version"]
    for column in visual_fixed:
        require(a2[column].nunique(dropna=False) == 1, f"A2 changed {column} between samples")
    for column in ("window_width", "window_height", "framebuffer_width", "framebuffer_height", "point_size"):
        require(a2[column].gt(0).all(), f"A2 has nonpositive {column}")
    camera_expected = {"camera_theta": 1.22, "camera_phi": -0.70, "camera_zoom": 4.0,
                       "look_at_x": 0.0, "look_at_y": 0.0, "look_at_z": 0.0}
    for column, expected in camera_expected.items():
        require(np.isclose(a2[column], float(np.float32(expected)), rtol=0, atol=1e-7).all(),
                f"A2 changed default {column}")
    a2["experiment"] = "A2"
    a2["wall_ms"] = a2["wall_ms_per_frame"]
    a2["cuda_ms"] = np.nan
    a2["throughput_fps"] = a2["fps"]
    a2["warmup_count"] = a2["warmup_frames"]
    a2["measured_count"] = a2["measured_frames"]
    data = pd.concat([a1, a2, b], ignore_index=True)
    shared = ["gpu_name", "compute_capability", "cuda_runtime_version", "cuda_driver_version",
              "device_index", "build_config", "dt", "seed"]
    for column in shared:
        require(data[column].nunique(dropna=False) == 1, f"Experiment changed {column}")
    require(len(data) == 275, "Expected 275 complete observations")
    require(data.groupby(["mode", "configuration", "boids", "block_size"]).ngroups == 55,
            "Expected 55 unique configurations")
    metadata = {
        "inputs": [p1, p2, p3], "rows": 275, "configurations": 55,
        "headless_rows": 175, "visualized_rows": 100,
        "protocol": {"warmup": 100, "measured": 500, "repeats": 5, "dt": 0.2, "seed": 1},
        "environment": {column: native(data[column].iloc[0]) for column in shared},
        "visualized_environment": {column: native(a2[column].iloc[0]) for column in visual_fixed},
        "visualized_fps_observed": {"minimum": float(a2["fps"].min()), "maximum": float(a2["fps"].max())},
    }
    audit_path = ROOT / "provenance" / "recollection-audit.json"
    audit_bytes = audit_path.read_bytes()
    audit = json.loads(audit_bytes.decode("utf-8-sig"))
    require(audit["accepted_rows"] == 275 and audit["superseded_rows_retained"] == 30,
            "Recollection audit counts do not match the accepted protocol")
    require(len(audit["replacements"]) == 2, "Expected two timestamp-justified replacement jobs")
    retained_count = 0
    audit_sources = []
    for replacement in audit["replacements"]:
        original, original_provenance = read_raw(replacement["original_csv"], HEADLESS_HEADER, 15)
        accepted, accepted_provenance = read_raw(replacement["replacement_csv"], HEADLESS_HEADER, 15)
        retained_count += len(original)
        matches = a1[HEADLESS_HEADER].merge(accepted[HEADLESS_HEADER], on=HEADLESS_HEADER,
                                          how="inner", validate="one_to_one")
        require(len(matches) == 15, "Accepted A1 data does not contain every replacement observation")
        audit_sources.extend([original_provenance, accepted_provenance])
    require(retained_count == 30, "Expected 30 superseded observations retained outside the aggregate")
    metadata["recollection_audit"] = {
        "file": "provenance/recollection-audit.json",
        "sha256": hashlib.sha256(audit_bytes).hexdigest(),
        "accepted_rows": 275, "superseded_rows_retained": retained_count,
        "capture_build_ended_at": audit["capture_build_ended_at"],
        "replacements": audit["replacements"], "source_csvs": audit_sources,
    }
    return data, metadata


def native(value):
    return value.item() if isinstance(value, np.generic) else value


def summarize(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (mode, config, n, block), group in data.groupby(
            ["mode", "configuration", "boids", "block_size"], sort=False):
        first = group.iloc[0]
        wall = group["wall_ms"].to_numpy(dtype=float)
        row = {
            "experiment": first["experiment"], "mode": mode, "configuration": config,
            "algorithm": first["algorithm"], "neighbor_cells": int(first["neighbor_cells"]),
            "compiled_neighbor_cells": int(first["compiled_neighbor_cells"]),
            "boids": int(n), "block_size": int(block), "repeat_count": len(group),
            "particle_blocks": (int(n) + int(block) - 1) // int(block),
            "grid_clear_blocks": (int(first["grid_cell_count"]) + int(block) - 1) // int(block),
            "warmup_count": 100, "measured_count": 500, "dt": float(first["dt"]), "seed": 1,
            "median_wall_ms": float(np.median(wall)), "min_wall_ms": float(np.min(wall)),
            "max_wall_ms": float(np.max(wall)),
            "median_fps": float(1000.0 / np.median(wall)),
            "min_fps": float(1000.0 / np.max(wall)), "max_fps": float(1000.0 / np.min(wall)),
            "wall_range_percent_of_median": float(100.0 * np.ptp(wall) / np.median(wall)),
            "median_cuda_ms": float(group["cuda_ms"].median()) if mode == "headless" else np.nan,
            "min_cuda_ms": float(group["cuda_ms"].min()) if mode == "headless" else np.nan,
            "max_cuda_ms": float(group["cuda_ms"].max()) if mode == "headless" else np.nan,
            "grid_cell_width": float(first["grid_cell_width"]),
            "grid_side_count": int(first["grid_side_count"]),
            "grid_cell_count": int(first["grid_cell_count"]),
            "source_file": first["source_file"],
        }
        require(np.isclose(row["median_fps"], np.median(group["throughput_fps"]), rtol=1e-12),
                "Median/inverse timing consistency check failed")
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["_mode"] = summary["mode"].map({"headless": 0, "visualized": 1})
    summary["_configuration"] = summary["configuration"].map(CONFIG_ORDER)
    return summary.sort_values(["_mode", "block_size", "boids", "_configuration"]).drop(
        columns=["_mode", "_configuration"]).reset_index(drop=True)


def compute_speedups(summary: pd.DataFrame) -> pd.DataFrame:
    comparisons = (
        ("coherent_vs_scattered", "s8", "c8"),
        ("coherent_vs_scattered", "s27", "c27"),
        ("27_vs_8", "s8", "s27"),
        ("27_vs_8", "c8", "c27"),
    )
    records = []
    for (mode, n, block), group in summary.groupby(["mode", "boids", "block_size"], sort=True):
        indexed = group.set_index("configuration")
        require(set(indexed.index) == set(CONFIG_ORDER), "Speedup group lacks a required implementation")
        for kind, baseline, candidate in comparisons:
            base = float(indexed.loc[baseline, "median_wall_ms"])
            test = float(indexed.loc[candidate, "median_wall_ms"])
            records.append({
                "mode": mode, "boids": int(n), "block_size": int(block),
                "comparison": kind, "baseline_configuration": baseline,
                "candidate_configuration": candidate, "baseline_median_wall_ms": base,
                "candidate_median_wall_ms": test, "speedup": base / test,
                "time_reduction_percent": 100.0 * (1.0 - test / base),
            })
    result = pd.DataFrame(records)
    require(len(result) == 44, "Expected 44 within-mode matched speedup comparisons")
    return result


def select_font() -> str:
    for name in ("Helvetica Neue", "Helvetica", "Arial", "Aptos"):
        try:
            font_manager.findfont(name, fallback_to_default=False)
            return name
        except ValueError:
            pass
    return "DejaVu Sans"


def configure_plots() -> str:
    font = select_font()
    plt.rcParams.update({
        "font.family": font, "font.size": 11, "axes.labelsize": 11,
        "axes.titlesize": 12, "axes.edgecolor": "#555555", "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.labelsize": 10, "ytick.labelsize": 10,
        "legend.fontsize": 10, "legend.frameon": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "svg.fonttype": "none", "savefig.facecolor": "white",
    })
    return font


def save_figure(fig, name: str) -> None:
    folder = ROOT / "figures"
    fig.savefig(folder / f"{name}.png", dpi=220, bbox_inches="tight",
                metadata={"Software": "Boids reproducible benchmark analysis"})
    fig.savefig(folder / f"{name}.svg", bbox_inches="tight",
                metadata={"Date": None, "Creator": "Boids reproducible benchmark analysis"})
    plt.close(fig)


def setup_fps_axes(ax, x_values, block_axis=False) -> None:
    ax.set_yscale("log")
    if block_axis:
        ax.set_xscale("log", base=2)
    ax.set_xticks(x_values)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{int(value):,}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(3.0, 4.0, 6.0, 7.0, 8.0, 9.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", color="#D9DDE2", linewidth=0.7, alpha=0.9)
    ax.set_axisbelow(True)
    ax.margins(x=0.055)


def draw_fps_plot(summary: pd.DataFrame, metadata: dict, mode: str, block_sweep=False) -> None:
    if block_sweep:
        subset = summary[(summary["mode"] == "headless") & (summary["boids"] == 10000)]
        x_column, x_values = "block_size", B_VALUES
        name = "B-headless-fps-vs-block-size"
        title = "Block size and simulation throughput"
        subtitle = "10,000 boids; no visualization"
        x_label = "Threads per block (log2 scale)"
    else:
        subset = summary[(summary["mode"] == mode) & (summary["block_size"] == 128)]
        x_column, x_values = "boids", N_VALUES
        name = f"A-{mode}-fps-vs-boids"
        title = "Boids throughput without visualization" if mode == "headless" else "Boids throughput with visualization"
        subtitle = "128 threads per block"
        x_label = "Number of boids"
    fig, ax = plt.subplots(figsize=(9.2, 6.5))
    fig.subplots_adjust(left=0.11, right=0.975, top=0.85, bottom=0.25)
    fig.suptitle(title, fontsize=16, y=0.985)
    fig.text(0.5, 0.93, subtitle, ha="center", fontsize=11, color="#444444")
    for _, _, config in CONFIGS:
        series = subset[subset["configuration"] == config].sort_values(x_column)
        require(tuple(series[x_column]) == tuple(x_values), f"Incomplete plot series: {name}/{config}")
        median = series["median_fps"].to_numpy()
        errors = np.vstack([median - series["min_fps"].to_numpy(),
                            series["max_fps"].to_numpy() - median])
        ax.errorbar(series[x_column], median, yerr=errors,
                    label=LABELS[config], capsize=3.5, capthick=1, elinewidth=1,
                    linewidth=1.8, markersize=6, **STYLES[config])
    setup_fps_axes(ax, x_values, block_sweep)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Simulation FPS (steps/s, log scale)" if mode == "headless"
                  else "Rendered FPS (frames/s, log scale)")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.102), ncol=3,
               columnspacing=1.5, handlelength=3)
    fig.text(0.5, 0.061, "Median of 5 independent runs; error bars show min-max, not confidence intervals.",
             ha="center", fontsize=9.5)
    fig.text(0.5, 0.033, "100 warmup steps/frames; 500 measured; dt = 0.2; seed = 1.",
             ha="center", fontsize=9.5)
    fig.text(0.5, 0.006, metadata["environment"]["gpu_name"], ha="center", fontsize=9.5, color="#444444")
    save_figure(fig, name)


def draw_speedup_plot(speedups: pd.DataFrame, kind: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.98, top=0.81, bottom=0.24, wspace=0.16)
    if kind == "coherent_vs_scattered":
        title = "Coherent versus scattered grid"
        pairs = [("c8", "8 cells", "#0072B2", "-", "o"),
                 ("c27", "27 cells", "#D55E00", "--", "s")]
        ylabel = "Speedup = scattered time / coherent time"
        note = "Above 1: coherent is faster. Ratios use median wall times; no paired-run or CI claim."
        name = "A-coherent-speedup"
    else:
        title = "27-cell versus 8-cell search"
        pairs = [("s27", "Scattered", "#0072B2", "-", "s"),
                 ("c27", "Coherent", "#D55E00", "-", "^")]
        ylabel = "Speedup = 8-cell time / 27-cell time"
        note = "Above 1: 27-cell search is faster. Ratios use median wall times; no paired-run or CI claim."
        name = "A-grid27-speedup"
    fig.suptitle(title, fontsize=16, y=0.98)
    fig.text(0.5, 0.922, "128 threads per block; 5 independent repetitions per configuration", ha="center", fontsize=11)
    all_y = [1.0]
    for ax, mode, heading in zip(axes, ("headless", "visualized"),
                                  ("Without visualization", "With visualization")):
        ax.set_title(heading, pad=12)
        group = speedups[(speedups["mode"] == mode) & (speedups["block_size"] == 128)
                         & (speedups["comparison"] == kind)]
        for candidate, label, color, linestyle, marker in pairs:
            values = group[group["candidate_configuration"] == candidate].sort_values("boids")
            require(tuple(values["boids"]) == N_VALUES, "Incomplete speedup plot")
            ax.plot(values["boids"], values["speedup"], label=label, color=color,
                    linestyle=linestyle, marker=marker, linewidth=1.8, markersize=6)
            all_y.extend(values["speedup"].tolist())
        ax.axhline(1.0, color="#555555", linewidth=1.0, linestyle=":")
        ax.set_xticks(N_VALUES)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{int(value):,}"))
        ax.set_xlabel("Number of boids")
        ax.grid(True, color="#E0E3E7", linewidth=0.7)
        ax.margins(x=0.055)
    axes[0].set_ylabel(ylabel)
    low, high = min(all_y), max(all_y)
    padding = max((high - low) * 0.13, 0.08)
    axes[0].set_ylim(max(0, low - padding), high + padding)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.10), ncol=2, handlelength=3)
    fig.text(0.5, 0.047, note, ha="center", fontsize=9.5)
    fig.text(0.5, 0.016, "Each comparison uses the same mode, boid count, block size, timestep, and initial seed.",
             ha="center", fontsize=9.5)
    save_figure(fig, name)


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for record in frame[columns].itertuples(index=False, name=None):
        items = [f"{value:.6g}" if isinstance(value, (float, np.floating)) else str(value) for value in record]
        lines.append("| " + " | ".join(items) + " |")
    return "\n".join(lines)


def write_notes(summary: pd.DataFrame, speedups: pd.DataFrame, metadata: dict) -> None:
    selected = summary[(summary["boids"] == 10000) & (summary["block_size"] == 128)]
    chosen_speedups = speedups[(speedups["boids"] == 10000) & (speedups["block_size"] == 128)]
    block_data = summary[(summary["mode"] == "headless") & (summary["boids"] == 10000)]
    best_indices = block_data.groupby("configuration")["median_wall_ms"].idxmin()
    observed_best = block_data.loc[best_indices].sort_values("configuration")
    largest_ranges = summary.nlargest(5, "wall_range_percent_of_median")
    visual = metadata["visualized_environment"]
    notes = [
        "# Boids experiment analysis", "",
        "The input matrix contains 275 measured samples in 55 configurations. Every configuration has repeats 1 through 5.",
        "Raw observations are preserved. The analysis rejects missing, duplicated, incomplete, non-Release, or incompatible-protocol records; it does not impute values or filter accepted observations by measured performance.",
        "An additional 30 original observations remain archived in raw/runs.zip and are excluded from these summaries. Two early A1 jobs overlapped auxiliary media-capture compilation according to recorded timestamps, so the complete jobs were superseded and recollected. This decision used the overlap audit, not whether their timings were fast or slow. The 275 accepted observations include all 30 replacement observations.",
        "See provenance/recollection-audit.json and the run manifest for the original and replacement job identities. The analysis checks the retained/replacement record counts and confirms that every replacement observation appears in the accepted A1 table.", "",
        "## Method", "",
        "Each sample starts from initialization seed 1, advances 100 warmup steps/frames, then measures 500 steps/frames at dt=0.2.",
        "Headless timing covers complete simulation steps and host submission/completion overhead. Visualized wall time covers the viewer's complete frame path, including CUDA-OpenGL interoperability, VBO updates, rendering and buffer swapping. Therefore, the difference between these modes includes the full viewer path, not only rasterization.",
        "Median FPS is 1000 divided by the median wall time in milliseconds. With five samples, this equals the median of their individual FPS values. Error-bar endpoints are the smallest and largest observed FPS values; they are not confidence intervals.",
        "CUDA event measurements are retained as supplemental headless diagnostics. They are not a sum of isolated kernel execution times, and no CUDA event value is substituted for whole-frame FPS.",
        "Speedup equals baseline median wall time divided by candidate median wall time. Coherent/scattered uses scattered as baseline; 27/8 uses 8-cell as baseline. A value above 1 favors the candidate. Independent repetitions are not artificially paired.",
        "The block-size plot reuses the B=128, N=10,000 headless observations from experiment A. Those samples are not collected or counted twice.",
        "particle_blocks is ceil(boids / block_size); grid_clear_blocks is ceil(grid_cell_count / block_size), with 0 for Naive. These describe the explicit per-particle and grid-clearing kernel launches, not every kernel in the pipeline or Thrust's internal launch configuration.",
        "The visualized program requested swap interval 0. This metadata does not independently prove that driver-level VSync or frame limiting was disabled.",
        f"Recorded visualized framebuffer: {visual['framebuffer_width']} x {visual['framebuffer_height']}; point size: {visual['point_size']}. Camera and rendering metadata are constant across visualized samples.",
        "The scene volume stays fixed as N changes, so particle density changes too. Performance conclusions should describe the measured range rather than assume linear grid scaling or a universally faster block size.", "",
        "## Source and output files", "",
        "Inputs: raw/A-headless.csv, raw/A-visualized.csv, raw/B-headless.csv. SHA-256 hashes, environment details, and exact record counts are in validation.json.",
        "summary.csv contains per-configuration median/min/max times and FPS. speedups.csv contains the within-mode comparisons. PNG and SVG figures are in figures/.",
        "The analysis script is scripts/analyze_results.py. Run it with the bundled Python runtime recorded in validation.json; NumPy, pandas, and Matplotlib versions are recorded there too.", "",
        "## Observed values at N=10,000, B=128", "",
        markdown_table(selected, ["mode", "configuration", "median_wall_ms", "median_fps", "min_fps", "max_fps"]), "",
        markdown_table(chosen_speedups, ["mode", "baseline_configuration", "candidate_configuration", "speedup"]), "",
        "## Lowest observed median across tested block sizes", "",
        "These are the minima of the tested medians, not claims that the winning block size is universal or statistically distinguishable.", "",
        markdown_table(observed_best, ["configuration", "block_size", "median_wall_ms", "min_wall_ms", "max_wall_ms"]), "",
        "## Largest observed repeat ranges", "",
        "The range statistic is 100 times (maximum wall time - minimum wall time) / median wall time. All measurements, including the endpoints, remain in the outputs.", "",
        markdown_table(largest_ranges, ["mode", "configuration", "boids", "block_size", "wall_range_percent_of_median"]), "",
    ]
    (ROOT / "summary" / "analysis-notes.md").write_text("\n".join(notes), encoding="utf-8")


def main() -> int:
    try:
        data, metadata = prepare_data()
        summary = summarize(data)
        speedups = compute_speedups(summary)
        # Do not accept data that changed while it was being inspected.
        for source in metadata["inputs"]:
            require(hashlib.sha256((ROOT / source["file"]).read_bytes()).hexdigest() == source["sha256"],
                    f"Input changed during analysis: {source['file']}")
        (ROOT / "summary").mkdir(exist_ok=True)
        (ROOT / "figures").mkdir(exist_ok=True)
        summary.to_csv(ROOT / "summary" / "summary.csv", index=False, float_format="%.17g")
        speedups.to_csv(ROOT / "summary" / "speedups.csv", index=False, float_format="%.17g")
        metadata["font"] = configure_plots()
        metadata["analysis_utc"] = datetime.now(timezone.utc).isoformat()
        metadata["software"] = {
            "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "numpy": np.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__,
            "plotting_dependencies": "build/boids-analysis-deps (missing Matplotlib and dependencies installed locally; bundled runtime unchanged)",
            "dependency_install": "<bundled-python> -m pip install --no-cache-dir --no-deps --only-binary=:all: --target build/boids-analysis-deps matplotlib==3.11.1 contourpy==1.3.3 cycler==0.12.1 fonttools==4.64.0 kiwisolver==1.5.1 pyparsing==3.3.2",
        }
        metadata["outputs"] = {"summary_rows": len(summary), "speedup_rows": len(speedups),
                               "figures": 5, "formats": ["png", "svg"]}
        draw_fps_plot(summary, metadata, "headless")
        draw_fps_plot(summary, metadata, "visualized")
        draw_fps_plot(summary, metadata, "headless", block_sweep=True)
        draw_speedup_plot(speedups, "coherent_vs_scattered")
        draw_speedup_plot(speedups, "27_vs_8")
        write_notes(summary, speedups, metadata)
        (ROOT / "summary" / "validation.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"observations": len(data), "configurations": len(summary),
                          "speedup_comparisons": len(speedups), "figures": 5,
                          "summary": "summary/summary.csv", "font": metadata["font"]}))
        return 0
    except Exception as error:
        print(f"Analysis failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
