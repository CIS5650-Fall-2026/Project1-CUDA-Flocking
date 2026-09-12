#!/usr/bin/env python3
"""Plot real CUDA Flocking measurements without mixing experiment cohorts."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


MODES = ("naive", "scattered", "coherent", "shared")
SEARCHES = ("fixed", "bounded")
PLOT_NAMES = ("scaling", "blocks", "cells", "speedups", "phases")
COLORS = {"naive": "#4c78a8", "scattered": "#f58518",
          "coherent": "#54a24b", "shared": "#e45756"}
STYLES = {"fixed": "-", "bounded": "--"}
MARKERS = ("o", "s", "^", "D", "v", "P", "X")
PHASES = (("keys_ms", "Keys"), ("sort_ms", "Sort"),
          ("ranges_ms", "Ranges"), ("gather_ms", "Gather"),
          ("tasks_ms", "Tasks"), ("velocity_ms", "Velocity"),
          ("integrate_ms", "Integrate"))
METRICS = ("gpu_ms_per_step", "simulation_fps", "wall_ms_per_step",
           "application_fps", *(name for name, _ in PHASES), "profile_total_ms")
REQUIRED = {
    "mode", "search", "boids", "block_size", "block_count",
    "logical_block_count", "cell_width", "seed", "dt", "warmup", "steps",
    "repetition", "rendered", "width", "height", "gpu_name",
    "compute_capability", "cuda_driver_api_version", "runtime_version",
    "compiler_version", "git_commit", *METRICS,
}
SUMMARY_FIELDS = ("plot", "panel", "series", "x", "metric", "unit",
                  "samples", "median", "minimum", "maximum")


class PlotError(RuntimeError):
    pass


def warn(message: str) -> None:
    print(f"plot warning: {message}", file=sys.stderr)


def as_int(text: str, label: str, minimum: int = 0) -> int:
    try:
        value = int(text, 10)
    except ValueError as exc:
        raise PlotError(f"{label} is not an integer: {text!r}") from exc
    if value < minimum:
        raise PlotError(f"{label} must be at least {minimum}")
    return value


def as_float(text: str, label: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise PlotError(f"{label} is not numeric: {text!r}") from exc
    if not math.isfinite(value):
        raise PlotError(f"{label} must be finite")
    return value


def as_metric(text: str, label: str) -> Optional[float]:
    if not text.strip():
        return None
    value = as_float(text, label)
    if value < 0:
        raise PlotError(f"{label} must not be negative")
    return value


def as_bool(text: str, label: str) -> bool:
    value = text.strip().lower()
    if value in ("true", "1", "yes"):
        return True
    if value in ("false", "0", "no"):
        return False
    raise PlotError(f"{label} must be true or false")


def parse_row(raw: Mapping[str, str], label: str, index: int) -> Dict[str, object]:
    mode, search = raw["mode"].lower(), raw["search"].lower()
    if mode not in MODES or search not in SEARCHES:
        raise PlotError(f"{label}: invalid mode/search {mode!r}/{search!r}")
    boids = as_int(raw["boids"], f"{label} boids")
    block_size = as_int(raw["block_size"], f"{label} block_size", 1)
    logical = as_int(raw["logical_block_count"], f"{label} logical_block_count")
    expected_logical = (boids + block_size - 1) // block_size if boids else 0
    if logical != expected_logical:
        raise PlotError(f"{label}: logical_block_count={logical}, expected {expected_logical}")
    cell = as_float(raw["cell_width"], f"{label} cell_width")
    if cell < 5 or (search == "fixed" and cell not in (5.0, 10.0)):
        raise PlotError(f"{label}: invalid cell width {cell:g} for {search} search")
    blocks = as_int(raw["block_count"], f"{label} block_count")
    valid_blocks = (0 < blocks <= boids) if boids else blocks == 0
    if not valid_blocks or (mode != "shared" and blocks != expected_logical):
        raise PlotError(f"{label}: invalid velocity block_count={blocks}")
    rendered = as_bool(raw["rendered"], f"{label} rendered")
    width, height = as_int(raw["width"], f"{label} width"), as_int(raw["height"], f"{label} height")
    if (rendered and (not width or not height)) or (not rendered and (width or height)):
        raise PlotError(f"{label}: dimensions do not match rendered={rendered}")
    row: Dict[str, object] = {
        "_index": index, "mode": mode, "search": search, "boids": boids,
        "block_size": block_size, "block_count": blocks,
        "logical_block_count": logical, "cell_width": cell,
        "seed": as_int(raw["seed"], f"{label} seed"),
        "dt": as_float(raw["dt"], f"{label} dt"),
        "warmup": as_int(raw["warmup"], f"{label} warmup"),
        "steps": as_int(raw["steps"], f"{label} steps", 1),
        "repetition": as_int(raw["repetition"], f"{label} repetition", 1),
        "rendered": rendered, "width": width, "height": height,
    }
    for name in ("gpu_name", "compute_capability", "cuda_driver_api_version",
                 "runtime_version", "compiler_version", "git_commit"):
        row[name] = raw[name]
    for name in METRICS:
        row[name] = as_metric(raw[name], f"{label} {name}")
    if row["wall_ms_per_step"] is None or row["application_fps"] is None:
        raise PlotError(f"{label}: missing wall/application headline metrics")
    if not rendered and (row["gpu_ms_per_step"] is None or row["simulation_fps"] is None):
        raise PlotError(f"{label}: missing headless CUDA headline metrics")
    return row


def read_csvs(paths: Sequence[Path]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for path in paths:
        if not path.is_file():
            raise PlotError(f"input CSV does not exist: {path}")
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            missing = REQUIRED - set(reader.fieldnames or ())
            if missing:
                raise PlotError(f"{path} is missing columns: {', '.join(sorted(missing))}")
            for line, raw in enumerate(reader, 2):
                rows.append(parse_row(raw, f"{path}:{line}", len(rows)))
    if not rows:
        raise PlotError("input CSV files contain no measurement rows")
    return rows


def choices(text: str, allowed: Sequence[str]) -> Tuple[str, ...]:
    values = tuple(dict.fromkeys(part.strip().lower() for part in text.split(",")))
    if not values or any(value not in allowed for value in values):
        raise argparse.ArgumentTypeError(f"choose a comma list from {', '.join(allowed)}")
    return values


def positive_ints(text: str) -> Tuple[int, ...]:
    parts = tuple(part.strip() for part in text.split(","))
    if not parts or any(not part for part in parts):
        raise argparse.ArgumentTypeError("expected a comma-separated list of positive integers")
    try:
        values = tuple(dict.fromkeys(int(part, 10) for part in parts))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "expected a comma-separated list of positive integers") from exc
    if any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("values must be positive integers")
    return values


def close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-6, abs_tol=1e-7)


def select_cohort(rows: List[Dict[str, object]], args) -> List[Dict[str, object]]:
    selected = [row for row in rows
                if (args.seed is None or row["seed"] == args.seed)
                and (args.dt is None or close(row["dt"], args.dt))
                and (args.gpu_name is None or row["gpu_name"] == args.gpu_name)
                and (args.compute_capability is None or row["compute_capability"] == args.compute_capability)
                and (args.cuda_driver_api_version is None or row["cuda_driver_api_version"] == args.cuda_driver_api_version)
                and (args.runtime_version is None or row["runtime_version"] == args.runtime_version)
                and (args.compiler_version is None or row["compiler_version"] == args.compiler_version)
                and (args.git_commit is None or row["git_commit"] == args.git_commit)
                and (args.warmup is None or row["warmup"] == args.warmup)
                and (args.steps is None or row["steps"] == args.steps)
                and row["mode"] in args.modes and row["search"] in args.searches
                and (args.boid_counts is None or row["boids"] in args.boid_counts)
                and (args.block_sizes is None or row["block_size"] in args.block_sizes)
                and (args.render_width is None or not row["rendered"]
                     or row["width"] == args.render_width)
                and (args.render_height is None or not row["rendered"]
                     or row["height"] == args.render_height)]
    if not selected:
        raise PlotError("the requested filters selected no rows")
    cohort_fields = ("seed", "dt", "gpu_name", "compute_capability",
                     "cuda_driver_api_version", "runtime_version", "compiler_version",
                     "git_commit", "warmup", "steps")
    ambiguous = [name for name in cohort_fields
                 if len({row[name] for row in selected}) > 1]
    if len({(row["width"], row["height"]) for row in selected if row["rendered"]}) > 1:
        ambiguous.append("rendered resolution")
    if ambiguous:
        raise PlotError("refusing to combine cohorts differing in: " + ", ".join(ambiguous))
    return selected


def stats(values: Iterable[float]) -> Tuple[int, float, float, float]:
    sample = list(values)
    if not sample:
        raise ValueError("empty sample")
    return len(sample), statistics.median(sample), min(sample), max(sample)


def add_summary(output: List[dict], plot: str, panel: str, series: str,
                x: object, metric: str, unit: str, result) -> None:
    count, median, minimum, maximum = result
    output.append(dict(plot=plot, panel=panel, series=series, x=x, metric=metric,
                       unit=unit, samples=count, median=median,
                       minimum=minimum, maximum=maximum))


def line_groups(ax, rows, x_name, metric, series_fn, label_fn, color_fn, style_fn,
                plot, panel, unit, summary) -> int:
    grouped = defaultdict(list)
    for row in rows:
        if row[metric] is not None:
            grouped[(series_fn(row), row[x_name])].append(row[metric])
    series_values = sorted({key[0] for key in grouped}, key=str)
    for number, series in enumerate(series_values):
        points = sorted((x, stats(values)) for (key, x), values in grouped.items()
                        if key == series)
        xs, med = [p[0] for p in points], [p[1][1] for p in points]
        low = [p[1][1] - p[1][2] for p in points]
        high = [p[1][3] - p[1][1] for p in points]
        ax.errorbar(xs, med, yerr=[low, high], label=label_fn(series),
                    color=color_fn(series), linestyle=style_fn(series),
                    marker=MARKERS[number % len(MARKERS)], capsize=3)
        for x, result in points:
            add_summary(summary, plot, panel, label_fn(series), x, metric, unit, result)
    return len(series_values)


def finish(ax, xlabel: str, ylabel: str, title: str, log_x: bool = False) -> None:
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    if log_x:
        ax.set_xscale("log")
    ax.grid(True, which="both", alpha=.25)
    if ax.lines:
        ax.legend(fontsize=8)


def save(plt, fig, path: Path, args) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def base_rows(rows, args):
    return [row for row in rows if row["block_size"] == args.baseline_block_size
            and close(row["cell_width"], args.baseline_cell_width)
            and row["search"] == args.baseline_search]


def multi_point_sweeps(rows, x_name, series_fn):
    x_values = defaultdict(set)
    for row in rows:
        x_values[series_fn(row)].add(row[x_name])
    return [row for row in rows if len(x_values[series_fn(row)]) >= 2]


def plot_scaling(plt, rows, args, summary) -> bool:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    selected = base_rows(rows, args)
    common = dict(x_name="boids", series_fn=lambda r: (r["mode"], r["search"]),
                  label_fn=lambda key: key[0], color_fn=lambda key: COLORS[key[0]],
                  style_fn=lambda key: STYLES[key[1]], plot="scaling", summary=summary)
    headless = [r for r in selected if not r["rendered"]]
    rendered = [r for r in selected if r["rendered"]]
    left = line_groups(axes[0], headless, metric="simulation_fps", panel="headless",
                       unit="timesteps/s", **common)
    right = line_groups(axes[1], rendered, metric="application_fps", panel="rendered",
                        unit="frames/s", **common)
    finish(axes[0], "Boids", "Simulation throughput (timesteps/s)",
           "Headless CUDA-event throughput", bool(headless) and all(r["boids"] > 0 for r in headless))
    resolution = {(r["width"], r["height"]) for r in rendered}
    suffix = f" ({next(iter(resolution))[0]}×{next(iter(resolution))[1]})" if resolution else ""
    finish(axes[1], "Boids", "Rendered application throughput (frames/s)",
           "Rendered wall-clock throughput" + suffix,
           bool(rendered) and all(r["boids"] > 0 for r in rendered))
    if not left: warn("no matching headless scaling rows")
    if not right: warn("no matching rendered scaling rows")
    if not (left or right):
        plt.close(fig); return False
    fig.suptitle(args.title_prefix + "Count scaling")
    save(plt, fig, args.output_dir / args.scaling_file, args); return True


def plot_blocks(plt, rows, args, summary) -> bool:
    selected = [r for r in rows if not r["rendered"]
                and close(r["cell_width"], args.baseline_cell_width)
                and r["search"] == args.baseline_search]
    series = lambda r: (r["mode"], r["boids"], r["search"])
    selected = multi_point_sweeps(selected, "block_size", series)
    fig, ax = plt.subplots(figsize=(8, 5))
    count = line_groups(ax, selected, "block_size", "simulation_fps",
                        series,
                        lambda k: f"{k[0]}, N={k[1]:,}", lambda k: COLORS[k[0]],
                        lambda k: STYLES[k[2]], "blocks", "headless", "timesteps/s", summary)
    if not count: warn("no matching block-size rows"); plt.close(fig); return False
    finish(ax, "CUDA block size (threads)", "Simulation throughput (timesteps/s)",
           args.title_prefix + "Block-size sweep")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")  # Keep the slow naive and fast grid sweeps readable together.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8)
    save(plt, fig, args.output_dir / args.blocks_file, args); return True


def plot_cells(plt, rows, args, summary) -> bool:
    selected = [r for r in rows if not r["rendered"]
                and r["block_size"] == args.baseline_block_size and r["mode"] != "naive"]
    series = lambda r: (r["mode"], r["boids"], r["search"])
    selected = multi_point_sweeps(selected, "cell_width", series)
    fig, ax = plt.subplots(figsize=(8, 5))
    count = line_groups(ax, selected, "cell_width", "simulation_fps",
                        series,
                        lambda k: f"{k[0]}, {k[2]}, N={k[1]:,}", lambda k: COLORS[k[0]],
                        lambda k: STYLES[k[2]], "cells", "headless", "timesteps/s", summary)
    if not count: warn("no matching cell-width rows"); plt.close(fig); return False
    finish(ax, "Grid cell width (simulation units)", "Simulation throughput (timesteps/s)",
           args.title_prefix + "Cell-width sweep")
    save(plt, fig, args.output_dir / args.cells_file, args); return True


def ratios(rows, compare, baseline_name, candidate_name, identity, series):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    representative = {}
    for row in rows:
        name, value = compare(row), row["gpu_ms_per_step"]
        if name in (baseline_name, candidate_name) and value is not None:
            key = identity(row)
            groups[key][name][row["repetition"]].append((row["_index"], value))
            representative[key] = row
    output, missing = defaultdict(list), 0
    for key, pair in groups.items():
        if baseline_name not in pair or candidate_name not in pair:
            missing += 1; continue
        row = representative[key]
        repetitions = set(pair[baseline_name]) & set(pair[candidate_name])
        for repetition in repetitions:
            base, candidate = sorted(pair[baseline_name][repetition]), sorted(pair[candidate_name][repetition])
            if len(base) != len(candidate): warn(f"unequal repeated samples for {key}; pairing overlap")
            for (_, base_ms), (_, candidate_ms) in zip(base, candidate):
                if candidate_ms > 0:
                    output[(series(row), row["boids"])].append(base_ms / candidate_ms)
    if missing: warn(f"skipped {missing} unmatched {candidate_name}/{baseline_name} configurations")
    return output


def draw_ratios(ax, groups, label_fn, color_fn, style_fn, panel, metric, summary) -> int:
    values = sorted({key[0] for key in groups}, key=str)
    for number, series in enumerate(values):
        points = sorted((x, stats(sample)) for (key, x), sample in groups.items() if key == series)
        ax.errorbar([p[0] for p in points], [p[1][1] for p in points],
                    yerr=[[p[1][1] - p[1][2] for p in points],
                          [p[1][3] - p[1][1] for p in points]],
                    label=label_fn(series), color=color_fn(series), linestyle=style_fn(series),
                    marker=MARKERS[number % len(MARKERS)], capsize=3)
        for x, result in points:
            add_summary(summary, "speedups", panel, label_fn(series), x, metric, "×", result)
    return len(values)


def plot_speedups(plt, rows, args, summary) -> bool:
    rows = [r for r in rows if not r["rendered"]]
    common = lambda r: (r["boids"], r["block_size"], r["cell_width"], r["seed"],
                        r["dt"], r["warmup"], r["steps"], r["gpu_name"],
                        r["compute_capability"], r["cuda_driver_api_version"],
                        r["runtime_version"], r["compiler_version"], r["git_commit"])
    shared = ratios([r for r in rows if r["mode"] in ("coherent", "shared")],
                    lambda r: r["mode"], "coherent", "shared",
                    lambda r: common(r) + (r["search"],),
                    lambda r: (r["search"], r["cell_width"], r["block_size"]))
    bounded = ratios(rows, lambda r: r["search"], "fixed", "bounded",
                     lambda r: common(r) + (r["mode"],),
                     lambda r: (r["mode"], r["cell_width"], r["block_size"]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    left = draw_ratios(axes[0], shared,
                       lambda k: f"{k[0]}, width={k[1]:g}, block={k[2]}",
                       lambda k: COLORS["shared"], lambda k: STYLES[k[0]],
                       "shared_vs_coherent", "coherent_ms/shared_ms", summary)
    right = draw_ratios(axes[1], bounded,
                        lambda k: f"{k[0]}, width={k[1]:g}, block={k[2]}",
                        lambda k: COLORS[k[0]], lambda k: STYLES["bounded"],
                        "bounded_vs_fixed", "fixed_ms/bounded_ms", summary)
    for ax in axes: ax.axhline(1, color="black", linewidth=1, alpha=.6)
    finish(axes[0], "Boids", "Speedup (×)", "Shared vs coherent (>1 favors shared)",
           bool(shared) and all(key[1] > 0 for key in shared))
    finish(axes[1], "Boids", "Speedup (×)", "Bounded vs fixed (>1 favors bounded)",
           bool(bounded) and all(key[1] > 0 for key in bounded))
    if not left: warn("no matched shared/coherent measurements")
    if not right: warn("no matched bounded/fixed measurements")
    if not (left or right): plt.close(fig); return False
    fig.suptitle(args.title_prefix + "Matched optimization speedups")
    save(plt, fig, args.output_dir / args.speedups_file, args); return True


def plot_phases(plt, rows, args, summary) -> bool:
    selected = [r for r in base_rows(rows, args)
                if not r["rendered"] and r["profile_total_ms"] is not None]
    if not selected: warn("no matching phase-profile rows"); return False
    count = args.phase_boids if args.phase_boids is not None else max(r["boids"] for r in selected)
    selected = [r for r in selected if r["boids"] == count]
    modes = [mode for mode in MODES if any(r["mode"] == mode for r in selected)]
    if not modes: warn(f"no phase rows at N={count}"); return False
    fig, ax = plt.subplots(figsize=(8, 5)); bottoms = [0.0] * len(modes)
    for number, (field, display) in enumerate(PHASES):
        medians = []
        for mode in modes:
            result = stats(r[field] for r in selected if r["mode"] == mode and r[field] is not None)
            medians.append(result[1]); add_summary(summary, "phases", f"N={count}", mode,
                                                   display, field, "ms/timestep", result)
        ax.bar(modes, medians, bottom=bottoms, label=display, color=f"C{number % 10}")
        bottoms = [left + right for left, right in zip(bottoms, medians)]
    totals = [stats(r["profile_total_ms"] for r in selected
                    if r["mode"] == mode and r["profile_total_ms"] is not None) for mode in modes]
    for mode, result in zip(modes, totals):
        add_summary(summary, "phases", f"N={count}", mode, "profile total",
                    "profile_total_ms", "ms/timestep", result)
    ax.errorbar(range(len(modes)), [r[1] for r in totals],
                yerr=[[r[1] - r[2] for r in totals], [r[3] - r[1] for r in totals]],
                fmt="kD", capsize=4, label="Profile total (median, min–max)")
    finish(ax, "Implementation", "Profiled GPU time (ms/timestep)",
           args.title_prefix + f"Phase breakdown, N={count:,}")
    save(plt, fig, args.output_dir / args.phases_file, args); return True


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    result.add_argument("--input", nargs="+", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, default=Path("plots"))
    result.add_argument("--plots", type=lambda v: choices(v, PLOT_NAMES), default=PLOT_NAMES)
    result.add_argument("--modes", type=lambda v: choices(v, MODES), default=MODES)
    result.add_argument("--searches", type=lambda v: choices(v, SEARCHES), default=SEARCHES)
    result.add_argument("--boid-counts", type=positive_ints,
                        help="comma-separated positive boid counts to include")
    result.add_argument("--block-sizes", type=positive_ints,
                        help="comma-separated positive CUDA block sizes to include")
    result.add_argument("--seed", type=int); result.add_argument("--dt", type=float)
    result.add_argument("--gpu-name"); result.add_argument("--git-commit")
    result.add_argument("--compute-capability"); result.add_argument("--cuda-driver-api-version")
    result.add_argument("--runtime-version"); result.add_argument("--compiler-version")
    result.add_argument("--warmup", type=int); result.add_argument("--steps", type=int)
    result.add_argument("--render-width", type=int); result.add_argument("--render-height", type=int)
    result.add_argument("--baseline-block-size", type=int, default=128)
    result.add_argument("--baseline-cell-width", type=float, default=10.0)
    result.add_argument("--baseline-search", choices=SEARCHES, default="fixed")
    result.add_argument("--phase-boids", type=int); result.add_argument("--dpi", type=int, default=180)
    result.add_argument("--scaling-file", default="count_scaling.png")
    result.add_argument("--blocks-file", default="block_size.png")
    result.add_argument("--cells-file", default="cell_width.png")
    result.add_argument("--speedups-file", default="speedups.png")
    result.add_argument("--phases-file", default="phase_breakdown.png")
    result.add_argument("--summary-csv", type=Path)
    result.add_argument("--title-prefix", default="")
    result.add_argument("--validate-only", action="store_true",
                        help="validate data/cohort without importing matplotlib")
    result.add_argument("--show", action="store_true")
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = parser(); args = arguments.parse_args(argv)
    if (args.render_width is None) != (args.render_height is None):
        arguments.error("--render-width and --render-height must be supplied together")
    if args.dpi <= 0 or args.baseline_block_size <= 0:
        arguments.error("--dpi and --baseline-block-size must be positive")
    if not math.isfinite(args.baseline_cell_width) or args.baseline_cell_width < 5:
        arguments.error("--baseline-cell-width must be finite and at least 5")
    if args.dt is not None and not math.isfinite(args.dt): arguments.error("--dt must be finite")
    try:
        rows = select_cohort(read_csvs(args.input), args)
    except (OSError, csv.Error, PlotError) as exc:
        print(f"plot error: {exc}", file=sys.stderr); return 2
    first = rows[0]
    print(f"validated {len(rows)} measured row(s): GPU={first['gpu_name']!r}, "
          f"commit={first['git_commit']}, seed={first['seed']}, dt={first['dt']:g}")
    if args.validate_only: return 0
    try:
        import matplotlib
        if not args.show: matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("plot error: matplotlib is required to render plots", file=sys.stderr); return 2
    creators = dict(scaling=plot_scaling, blocks=plot_blocks, cells=plot_cells,
                    speedups=plot_speedups, phases=plot_phases)
    summary: List[dict] = []; created = 0
    try:
        for name in args.plots: created += bool(creators[name](plt, rows, args, summary))
        if args.summary_csv:
            path = args.summary_csv if args.summary_csv.is_absolute() else args.output_dir / args.summary_csv
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
                writer.writeheader(); writer.writerows(summary)
            print(f"wrote {path}")
        if args.show: plt.show()
    except (OSError, PlotError, ValueError) as exc:
        print(f"plot error: {exc}", file=sys.stderr); return 2
    if not created:
        print("plot error: no requested plot had matching measured data", file=sys.stderr); return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
