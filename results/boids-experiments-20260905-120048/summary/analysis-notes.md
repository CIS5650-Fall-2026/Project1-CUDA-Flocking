# Boids experiment analysis

The input matrix contains 275 measured samples in 55 configurations. Every configuration has repeats 1 through 5.
Raw observations are preserved. The analysis rejects missing, duplicated, incomplete, non-Release, or incompatible-protocol records; it does not impute values or filter accepted observations by measured performance.
An additional 30 original observations remain archived in raw/runs.zip and are excluded from these summaries. Two early A1 jobs overlapped auxiliary media-capture compilation according to recorded timestamps, so the complete jobs were superseded and recollected. This decision used the overlap audit, not whether their timings were fast or slow. The 275 accepted observations include all 30 replacement observations.
See provenance/recollection-audit.json and the run manifest for the original and replacement job identities. The analysis checks the retained/replacement record counts and confirms that every replacement observation appears in the accepted A1 table.

## Method

Each sample starts from initialization seed 1, advances 100 warmup steps/frames, then measures 500 steps/frames at dt=0.2.
Headless timing covers complete simulation steps and host submission/completion overhead. Visualized wall time covers the viewer's complete frame path, including CUDA-OpenGL interoperability, VBO updates, rendering and buffer swapping. Therefore, the difference between these modes includes the full viewer path, not only rasterization.
Median FPS is 1000 divided by the median wall time in milliseconds. With five samples, this equals the median of their individual FPS values. Error-bar endpoints are the smallest and largest observed FPS values; they are not confidence intervals.
CUDA event measurements are retained as supplemental headless diagnostics. They are not a sum of isolated kernel execution times, and no CUDA event value is substituted for whole-frame FPS.
Speedup equals baseline median wall time divided by candidate median wall time. Coherent/scattered uses scattered as baseline; 27/8 uses 8-cell as baseline. A value above 1 favors the candidate. Independent repetitions are not artificially paired.
The block-size plot reuses the B=128, N=10,000 headless observations from experiment A. Those samples are not collected or counted twice.
particle_blocks is ceil(boids / block_size); grid_clear_blocks is ceil(grid_cell_count / block_size), with 0 for Naive. These describe the explicit per-particle and grid-clearing kernel launches, not every kernel in the pipeline or Thrust's internal launch configuration.
The visualized program requested swap interval 0. This metadata does not independently prove that driver-level VSync or frame limiting was disabled.
Recorded visualized framebuffer: 1280 x 720; point size: 2. Camera and rendering metadata are constant across visualized samples.
The scene volume stays fixed as N changes, so particle density changes too. Performance conclusions should describe the measured range rather than assume linear grid scaling or a universally faster block size.

## Source and output files

Inputs: raw/A-headless.csv, raw/A-visualized.csv, raw/B-headless.csv. SHA-256 hashes, environment details, and exact record counts are in validation.json.
summary.csv contains per-configuration median/min/max times and FPS. speedups.csv contains the within-mode comparisons. PNG and SVG figures are in figures/.
The analysis script is scripts/analyze_results.py. Run it with the bundled Python runtime recorded in validation.json; NumPy, pandas, and Matplotlib versions are recorded there too.

## Observed values at N=10,000, B=128

| mode | configuration | median_wall_ms | median_fps | min_fps | max_fps |
| --- | --- | --- | --- | --- | --- |
| headless | naive | 1.00078 | 999.221 | 995.463 | 1001.89 |
| headless | s8 | 0.165017 | 6060 | 5857.96 | 6122.43 |
| headless | c8 | 0.155751 | 6420.52 | 6302.06 | 6509.89 |
| headless | s27 | 0.191979 | 5208.91 | 5033.59 | 5525.86 |
| headless | c27 | 0.212984 | 4695.19 | 3915.8 | 5110.22 |
| visualized | naive | 1.70342 | 587.054 | 566.109 | 607.171 |
| visualized | s8 | 0.890713 | 1122.7 | 804.577 | 1480.89 |
| visualized | c8 | 1.00368 | 996.337 | 782.118 | 1163.18 |
| visualized | s27 | 1.11293 | 898.531 | 867.069 | 1246.24 |
| visualized | c27 | 0.924681 | 1081.45 | 819.606 | 1164.08 |

| mode | baseline_configuration | candidate_configuration | speedup |
| --- | --- | --- | --- |
| headless | s8 | c8 | 1.05949 |
| headless | s27 | c27 | 0.901376 |
| headless | s8 | s27 | 0.859557 |
| headless | c8 | c27 | 0.731278 |
| visualized | s8 | c8 | 0.887451 |
| visualized | s27 | c27 | 1.20358 |
| visualized | s8 | s27 | 0.800334 |
| visualized | c8 | c27 | 1.08543 |

## Lowest observed median across tested block sizes

These are the minima of the tested medians, not claims that the winning block size is universal or statistically distinguishable.

| configuration | block_size | median_wall_ms | min_wall_ms | max_wall_ms |
| --- | --- | --- | --- | --- |
| c27 | 256 | 0.159659 | 0.153463 | 0.166785 |
| c8 | 128 | 0.155751 | 0.153612 | 0.158678 |
| naive | 64 | 0.988967 | 0.984294 | 0.999616 |
| s27 | 64 | 0.171121 | 0.169495 | 0.199269 |
| s8 | 128 | 0.165017 | 0.163334 | 0.170708 |

## Largest observed repeat ranges

The range statistic is 100 times (maximum wall time - minimum wall time) / median wall time. All measurements, including the endpoints, remain in the outputs.

| mode | configuration | boids | block_size | wall_range_percent_of_median |
| --- | --- | --- | --- | --- |
| visualized | s8 | 10000 | 128 | 63.7264 |
| visualized | s27 | 20000 | 128 | 61.666 |
| visualized | s27 | 5000 | 128 | 55.6271 |
| visualized | c8 | 20000 | 128 | 53.5629 |
| headless | c27 | 20000 | 128 | 53.3471 |
