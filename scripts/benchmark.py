#!/usr/bin/env python3
"""Run the CUDA Flocking benchmark matrix, one fresh process per configuration."""

from __future__ import annotations

import argparse
import csv
import math
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


MODES = ("naive", "scattered", "coherent", "shared")
SEARCHES = ("fixed", "bounded")
SCHEMA = (
    "mode", "search", "boids", "block_size", "block_count",
    "logical_block_count", "cell_width", "seed", "dt", "warmup", "steps",
    "repetition", "gpu_ms_per_step", "simulation_fps", "wall_ms_per_step",
    "application_fps", "rendered", "width", "height", "gpu_name",
    "compute_capability", "cuda_driver_api_version", "runtime_version",
    "compiler_version", "git_commit", "keys_ms", "sort_ms", "ranges_ms",
    "gather_ms", "tasks_ms", "velocity_ms", "integrate_ms", "profile_total_ms",
)
PHASES = ("keys_ms", "sort_ms", "ranges_ms", "gather_ms", "tasks_ms",
          "velocity_ms", "integrate_ms", "profile_total_ms")
PROVENANCE = ("gpu_name", "compute_capability", "cuda_driver_api_version",
              "runtime_version", "compiler_version", "git_commit")
MANIFEST = ("id", "status", "group", "target", "mode", "search", "boids",
            "block_size", "cell_width", "repetitions", "exit_code", "duration_s",
            "rows", "raw_csv", "stdout_log", "stderr_log", "error", "command")


class RunnerError(RuntimeError):
    pass


@dataclass(frozen=True)
class Case:
    group: str
    target: str
    mode: str
    search: str
    boids: int
    block: int
    cell: float

    def key(self) -> Tuple[object, ...]:
        return self.target, self.mode, self.search, self.boids, self.block, self.cell

    def slug(self) -> str:
        cell = format(self.cell, "g").replace(".", "p")
        return f"{self.target}-{self.mode}-{self.search}-n{self.boids}-b{self.block}-c{cell}"


def comma_values(text: str, converter, label: str) -> Tuple:
    try:
        values = tuple(converter(part.strip()) for part in text.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid {label} list: {text!r}") from exc
    if not values:
        raise argparse.ArgumentTypeError(f"{label} list must not be empty")
    return tuple(dict.fromkeys(values))


def names(text: str, allowed: Sequence[str], label: str) -> Tuple[str, ...]:
    values = comma_values(text.lower(), str, label)
    invalid = [value for value in values if value not in allowed]
    if invalid:
        raise argparse.ArgumentTypeError(
            f"invalid {label}: {', '.join(invalid)}; choose from {', '.join(allowed)}")
    return values


def ints(text: str, label: str) -> Tuple[int, ...]:
    values = comma_values(text, int, label)
    if any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError(f"{label} values must be positive")
    return values


def floats(text: str, label: str) -> Tuple[float, ...]:
    values = comma_values(text, float, label)
    if any(not math.isfinite(value) or value < 5.0 for value in values):
        raise argparse.ArgumentTypeError(f"{label} values must be finite and >= 5")
    return values


def targets(text: str) -> Tuple[str, ...]:
    if text.strip().lower() == "both":
        return "headless", "viewer"
    return names(text, ("headless", "viewer"), "targets")


def parser() -> argparse.ArgumentParser:
    repo = Path(__file__).resolve().parents[1]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=("smoke", "scaling", "blocks", "cells", "extras", "all"), default="smoke")
    p.add_argument("--quick-smoke", action="store_true", help="run the smoke matrix with 2 warmup steps, 5 measured steps, and one repetition unless overridden")
    p.add_argument("--headless-exe", "--benchmark-exe", default="build/bin/boids_benchmark")
    p.add_argument("--viewer-exe", default="build/bin/cis5650_boids")
    p.add_argument("--targets", type=targets, help="headless, viewer, both, or a comma list; overrides suite defaults")
    p.add_argument("--output-dir", default=str(repo / "results" / "benchmarks" / timestamp))
    p.add_argument("--working-dir", default=str(repo))
    p.add_argument("--warmup", type=int)
    p.add_argument("--steps", type=int)
    p.add_argument("--repetitions", type=int)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--dt", type=float, default=0.2)
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--cell-width", type=float, default=10.0)
    p.add_argument("--viewer-width", type=int, default=1280)
    p.add_argument("--viewer-height", type=int, default=720)
    p.add_argument("--scaling-counts", "--counts", type=lambda x: ints(x, "scaling counts"), default=(1000, 5000, 10000, 20000, 50000, 100000))
    p.add_argument("--scaling-modes", "--modes", type=lambda x: names(x, MODES, "scaling modes"), default=("naive", "scattered", "coherent"))
    p.add_argument("--naive-max-boids", type=int, default=100000)
    p.add_argument("--block-counts", "--grid-counts", type=lambda x: ints(x, "block counts"), default=(10000, 100000))
    p.add_argument("--block-sizes", "--grid-block-sizes", type=lambda x: ints(x, "block sizes"), default=(32, 64, 128, 256, 512, 1024))
    p.add_argument("--block-modes", "--grid-modes", type=lambda x: names(x, MODES, "block modes"), default=MODES)
    p.add_argument("--cell-counts", type=lambda x: ints(x, "cell counts"), default=(10000, 100000))
    p.add_argument("--cell-widths", type=lambda x: floats(x, "cell widths"), default=(5.0, 10.0))
    p.add_argument("--cell-modes", type=lambda x: names(x, MODES, "cell modes"), default=("scattered", "coherent"))
    p.add_argument("--extra-counts", type=lambda x: ints(x, "extra counts"), default=(100000, 250000, 1000000))
    p.add_argument("--extra-modes", type=lambda x: names(x, MODES, "extra modes"), default=("coherent", "shared"))
    p.add_argument("--extra-searches", type=lambda x: names(x, SEARCHES, "extra searches"), default=SEARCHES)
    p.add_argument("--extra-cell-widths", type=lambda x: floats(x, "extra cell widths"), default=(5.0, 10.0))
    p.add_argument("--smoke-count", type=int, default=5000)
    p.add_argument("--dry-run", action="store_true", help="print commands without creating files or starting processes")
    return p


def validate_arguments(args) -> None:
    args.warmup = args.warmup if args.warmup is not None else (2 if args.quick_smoke else 50)
    args.steps = args.steps if args.steps is not None else (5 if args.quick_smoke else 200)
    args.repetitions = args.repetitions if args.repetitions is not None else (1 if args.quick_smoke else 3)
    if args.quick_smoke:
        args.suite = "smoke"
    checks = ((args.warmup >= 0, "--warmup must be >= 0"),
              (args.steps > 0, "--steps must be > 0"),
              (args.repetitions > 0, "--repetitions must be > 0"),
              (math.isfinite(args.timeout) and args.timeout > 0, "--timeout must be finite and > 0"),
              (0 <= args.seed <= 0xFFFFFFFF, "--seed must be in [0, UINT_MAX]"),
              (math.isfinite(args.dt) and args.dt > 0, "--dt must be finite and > 0"),
              (1 <= args.block_size <= 1024, "--block-size must be in [1, 1024]"),
              (args.cell_width in (5.0, 10.0), "--cell-width must be 5 or 10 for fixed-search suites"),
              (args.viewer_width > 0 and args.viewer_height > 0, "viewer dimensions must be positive"),
              (args.smoke_count > 0, "--smoke-count must be positive"),
              (args.naive_max_boids >= 0, "--naive-max-boids must be >= 0"),
              (all(1 <= value <= 1024 for value in args.block_sizes), "block sizes must be in [1, 1024]"))
    for valid, message in checks:
        if not valid:
            raise RunnerError(message)
    if "fixed" in args.extra_searches and any(width not in (5.0, 10.0) for width in args.extra_cell_widths):
        raise RunnerError("fixed-search extra cell widths must be exactly 5 or 10")
    if any(width not in (5.0, 10.0) for width in args.cell_widths):
        raise RunnerError("the fixed cell-width sweep accepts only 5 and 10")


def suite_targets(args, default: Tuple[str, ...]) -> Tuple[str, ...]:
    return args.targets or default


def make_cases(args) -> List[Case]:
    selected = ("smoke", "scaling", "blocks", "cells", "extras") if args.suite == "all" else (args.suite,)
    cases: Dict[Tuple[object, ...], Case] = {}

    def add(group: str, defaults: Tuple[str, ...], mode: str, search: str,
            count: int, block: int, cell: float) -> None:
        for target in suite_targets(args, defaults):
            case = Case(group, target, mode, search, count, block, cell)
            cases.setdefault(case.key(), case)

    if "smoke" in selected:
        for mode in MODES:
            add("smoke", ("headless",), mode, "fixed", args.smoke_count, args.block_size, args.cell_width)
        for mode in ("coherent", "shared"):
            add("smoke", ("headless",), mode, "bounded", args.smoke_count, args.block_size, args.cell_width)
    if "scaling" in selected:
        for mode in args.scaling_modes:
            for count in args.scaling_counts:
                if mode != "naive" or count <= args.naive_max_boids:
                    add("scaling", ("headless", "viewer"), mode, "fixed", count, args.block_size, args.cell_width)
    if "blocks" in selected:
        for mode in args.block_modes:
            for count in args.block_counts:
                for block in args.block_sizes:
                    add("blocks", ("headless",), mode, "fixed", count, block, args.cell_width)
    if "cells" in selected:
        for mode in args.cell_modes:
            for count in args.cell_counts:
                for cell in args.cell_widths:
                    add("cells", ("headless",), mode, "fixed", count, args.block_size, cell)
    if "extras" in selected:
        for mode in args.extra_modes:
            for search in args.extra_searches:
                for count in args.extra_counts:
                    for cell in args.extra_cell_widths:
                        add("extras", ("headless",), mode, search, count, args.block_size, cell)
    return list(cases.values())


def command_for(case: Case, args, executable: str, raw_csv: Path) -> List[str]:
    command = [executable, "--mode", case.mode, "--search", case.search,
               "--boids", str(case.boids), "--block-size", str(case.block),
               "--cell-width", format(case.cell, ".9g"), "--seed", str(args.seed),
               "--dt", format(args.dt, ".9g"), "--warmup", str(args.warmup),
               "--steps", str(args.steps), "--repetitions", str(args.repetitions),
               "--csv", str(raw_csv)]
    if case.target == "viewer":
        command += ["--benchmark", "--width", str(args.viewer_width),
                    "--height", str(args.viewer_height)]
    if args.profile:
        command.append("--profile")
    return command


def strict_int(text: str, label: str, minimum: int = 0) -> int:
    if not re.fullmatch(r"[0-9]+", text or ""):
        raise RunnerError(f"{label} is not a nonnegative integer: {text!r}")
    value = int(text)
    if value < minimum:
        raise RunnerError(f"{label} must be >= {minimum}")
    return value


def finite(text: str, label: str, positive: bool = False) -> float:
    if text is None or not text.strip():
        raise RunnerError(f"{label} is blank")
    try:
        value = float(text)
    except ValueError as exc:
        raise RunnerError(f"{label} is not numeric: {text!r}") from exc
    if not math.isfinite(value) or (positive and value <= 0):
        qualifier = "finite and positive" if positive else "finite"
        raise RunnerError(f"{label} must be {qualifier}: {text!r}")
    return value


def same_float(actual: float, expected: float) -> bool:
    return math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-7)


def validate_csv(path: Path, case: Case, args) -> List[Dict[str, str]]:
    if not path.is_file():
        raise RunnerError("process succeeded without producing its CSV")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        records = list(csv.reader(handle))
    if not records or tuple(records[0]) != SCHEMA:
        raise RunnerError("CSV header does not exactly match the benchmark schema")
    if len(set(records[0])) != len(records[0]):
        raise RunnerError("CSV header contains duplicate columns")
    if any(len(record) != len(SCHEMA) for record in records[1:]):
        raise RunnerError("CSV contains a row with missing or extra fields")
    rows = [dict(zip(SCHEMA, record)) for record in records[1:]]
    if len(rows) != args.repetitions:
        raise RunnerError(f"CSV has {len(rows)} rows, expected {args.repetitions}")
    repetitions = [strict_int(row["repetition"], "repetition", 1) for row in rows]
    if sorted(repetitions) != list(range(1, args.repetitions + 1)):
        raise RunnerError("repetition indices must occur exactly once as 1..repetitions")

    expected_rendered = case.target == "viewer"
    expected_dimensions = ((args.viewer_width, args.viewer_height)
                           if expected_rendered else (0, 0))
    run_provenance: Optional[Tuple[str, ...]] = None
    for number, row in enumerate(rows, 2):
        label = f"{path}:{number}"
        if row["mode"] != case.mode or row["search"] != case.search:
            raise RunnerError(f"{label}: mode/search do not match the requested case")
        integer_expected = {"boids": case.boids, "block_size": case.block,
                            "seed": args.seed, "warmup": args.warmup, "steps": args.steps}
        for field, expected in integer_expected.items():
            if strict_int(row[field], f"{label} {field}") != expected:
                raise RunnerError(f"{label}: {field} does not match the request")
        cell = finite(row["cell_width"], f"{label} cell_width", True)
        dt = finite(row["dt"], f"{label} dt", True)
        if cell < 5 or not same_float(cell, case.cell) or not same_float(dt, args.dt):
            raise RunnerError(f"{label}: cell_width or dt does not match the request")
        logical = (case.boids + case.block - 1) // case.block if case.boids else 0
        if strict_int(row["logical_block_count"], f"{label} logical_block_count") != logical:
            raise RunnerError(f"{label}: invalid logical_block_count")
        actual = strict_int(row["block_count"], f"{label} block_count")
        # Shared task packing can change independently of this runner. Its
        # exact launch formula is checked by the simulation tests; retain the
        # recorded count and validate scheduler-independent bounds here.
        valid_blocks = (0 < actual <= case.boids) if case.boids else actual == 0
        if not valid_blocks or (case.mode != "shared" and actual != logical):
            raise RunnerError(f"{label}: invalid actual velocity block_count")
        rendered = row["rendered"].strip().lower()
        if rendered not in ("true", "false") or (rendered == "true") != expected_rendered:
            raise RunnerError(f"{label}: rendered does not match the requested target")
        dimensions = (strict_int(row["width"], f"{label} width"),
                      strict_int(row["height"], f"{label} height"))
        if dimensions != expected_dimensions:
            raise RunnerError(f"{label}: framebuffer {dimensions} differs from requested {expected_dimensions}")
        wall = finite(row["wall_ms_per_step"], f"{label} wall_ms_per_step", True)
        app = finite(row["application_fps"], f"{label} application_fps", True)
        del wall, app
        if expected_rendered:
            if row["gpu_ms_per_step"].strip() or row["simulation_fps"].strip():
                raise RunnerError(f"{label}: rendered rows must leave CUDA simulation headline fields blank")
        else:
            finite(row["gpu_ms_per_step"], f"{label} gpu_ms_per_step", True)
            finite(row["simulation_fps"], f"{label} simulation_fps", True)
        for field in PHASES:
            if not row[field].strip():
                if args.profile:
                    raise RunnerError(f"{label}: --profile requires nonblank {field}")
                continue
            if finite(row[field], f"{label} {field}") < 0:
                raise RunnerError(f"{label}: {field} must be nonnegative")
        provenance = tuple(row[field].strip() for field in PROVENANCE)
        if any(not value for value in provenance):
            raise RunnerError(f"{label}: build/GPU provenance fields must not be blank")
        if run_provenance is not None and provenance != run_provenance:
            raise RunnerError(f"{label}: provenance changed between repetitions")
        run_provenance = provenance
    return rows


def find_executable(value: str, working_dir: Path) -> Optional[str]:
    path = Path(value).expanduser()
    candidate = path if path.is_absolute() else working_dir / path
    if candidate.is_file():
        return str(candidate.resolve())
    found = shutil.which(value)
    return str(Path(found).resolve()) if found else None


def write_text(path: Path, value) -> None:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    path.write_text(value or "", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parser().parse_args(argv)
    try:
        validate_arguments(args)
        cases = make_cases(args)
        working_dir = Path(args.working_dir).expanduser().resolve()
        output = Path(args.output_dir).expanduser().resolve()
        executable_values = {"headless": args.headless_exe, "viewer": args.viewer_exe}
        if args.dry_run:
            for index, case in enumerate(cases, 1):
                raw = output / "raw" / f"{index:04d}-{case.slug()}.csv"
                print(shlex.join(command_for(case, args, executable_values[case.target], raw)))
            print(f"dry run: {len(cases)} fresh processes; no files created", file=sys.stderr)
            return 0
        if not working_dir.is_dir():
            raise RunnerError(f"working directory does not exist: {working_dir}")
        if output.exists() and any(output.iterdir()):
            raise RunnerError(f"output directory is not empty: {output}")
        (output / "raw").mkdir(parents=True, exist_ok=True)
        (output / "logs").mkdir(parents=True, exist_ok=True)
        executables = {target: find_executable(value, working_dir)
                       for target, value in executable_values.items()}

        merged_path, manifest_path = output / "measurements.csv", output / "runs.csv"
        commands_path = output / "commands.txt"
        failures = 0
        aggregate_provenance: Optional[Tuple[str, ...]] = None
        with merged_path.open("w", encoding="utf-8", newline="") as merged_handle, \
             manifest_path.open("w", encoding="utf-8", newline="") as manifest_handle, \
             commands_path.open("w", encoding="utf-8") as commands_handle:
            merged = csv.DictWriter(merged_handle, fieldnames=SCHEMA)
            manifest = csv.DictWriter(manifest_handle, fieldnames=MANIFEST)
            merged.writeheader()
            manifest.writeheader()
            for index, case in enumerate(cases, 1):
                stem = f"{index:04d}-{case.slug()}"
                raw = output / "raw" / f"{stem}.csv"
                stdout_path, stderr_path = output / "logs" / f"{stem}.stdout.log", output / "logs" / f"{stem}.stderr.log"
                executable = executables[case.target] or executable_values[case.target]
                command = command_for(case, args, executable, raw)
                command_text = shlex.join(command)
                commands_handle.write(command_text + "\n")
                commands_handle.flush()
                print(f"[{index}/{len(cases)}] {case.slug()}", flush=True)
                status, error, exit_code, rows = "ok", "", "", []
                started = time.monotonic()
                if executables[case.target] is None:
                    status, error = "missing_executable", f"not found: {executable_values[case.target]}"
                    write_text(stdout_path, "")
                    write_text(stderr_path, error + "\n")
                else:
                    try:
                        result = subprocess.run(command, cwd=working_dir, text=True,
                                                capture_output=True, timeout=args.timeout, check=False)
                        exit_code = result.returncode
                        write_text(stdout_path, result.stdout)
                        write_text(stderr_path, result.stderr)
                        if result.returncode:
                            status, error = "failed", f"process exited with status {result.returncode}"
                        else:
                            try:
                                rows = validate_csv(raw, case, args)
                                provenance = tuple(rows[0][field].strip() for field in PROVENANCE)
                                if aggregate_provenance is not None and provenance != aggregate_provenance:
                                    raise RunnerError("build/GPU provenance differs from earlier successful runs")
                                aggregate_provenance = provenance
                                for row in rows:
                                    merged.writerow(row)
                                merged_handle.flush()
                            except (OSError, csv.Error, RunnerError) as exc:
                                status, error, rows = "invalid_csv", str(exc), []
                    except subprocess.TimeoutExpired as exc:
                        status, error = "timed_out", f"exceeded {args.timeout:g} seconds"
                        write_text(stdout_path, exc.stdout)
                        write_text(stderr_path, exc.stderr)
                    except OSError as exc:
                        status, error = "failed", str(exc)
                        write_text(stdout_path, "")
                        write_text(stderr_path, str(exc) + "\n")
                duration = time.monotonic() - started
                if status != "ok":
                    failures += 1
                    print(f"  {status}: {error}", file=sys.stderr)
                manifest.writerow({"id": index, "status": status, "group": case.group,
                                   "target": case.target, "mode": case.mode,
                                   "search": case.search, "boids": case.boids,
                                   "block_size": case.block, "cell_width": format(case.cell, "g"),
                                   "repetitions": args.repetitions, "exit_code": exit_code,
                                   "duration_s": f"{duration:.6f}", "rows": len(rows),
                                   "raw_csv": str(raw), "stdout_log": str(stdout_path),
                                   "stderr_log": str(stderr_path), "error": error,
                                   "command": command_text})
                manifest_handle.flush()
        print(f"completed {len(cases)} configurations: {len(cases) - failures} valid, {failures} failed")
        print(f"measurements: {merged_path}\nmanifest: {manifest_path}")
        return 1 if failures else 0
    except (OSError, RunnerError) as exc:
        print(f"benchmark runner error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
