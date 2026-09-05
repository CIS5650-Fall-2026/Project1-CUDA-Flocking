# GPU Boids Experiment Materials

This directory contains the raw data, summary statistics, figures, and screenshots used in the report, together with scripts and records for verification. There are **275 accepted observations across 55 configurations**, with 5 independent runs per configuration.

## Data and Figures

| Contents | File |
| --- | --- |
| Experiment A: without visualization, 100 observations | [A-headless.csv](raw/A-headless.csv) |
| Experiment A: with visualization, 100 observations | [A-visualized.csv](raw/A-visualized.csv) |
| Experiment B: additional block sizes, 75 observations | [B-headless.csv](raw/B-headless.csv) |
| Per-configuration medians and minimum/maximum values | [summary.csv](summary/summary.csv) |
| Coherent/Scattered and 27/8 speedup ratios | [speedups.csv](summary/speedups.csv) |
| Timing definitions, numerical results, and variability | [analysis-notes.md](summary/analysis-notes.md) |

[figures/](figures/) contains five pairs of PNG/SVG charts: boid-count comparisons with and without visualization, block-size comparisons, Coherent comparisons, and 8/27-cell comparisons. PNG files are used in the README; SVG files support scaling and further layout work.

[media/](media/) contains an actual screenshot, a fixed-camera GIF, and capture metadata. The GIF plays at 25 FPS; **this is not a performance measurement**.

## Experimental Setup

| Experiment | Boid count | Block size | Mode |
| --- | --- | --- | --- |
| A | 1000 / 5000 / 10000 / 20000 | 128 | With and without visualization |
| B | 10000 | 64 / 128 / 256 / 512 | Without visualization |

Each point compares Naive, Scattered-8, Coherent-8, Scattered-27, and Coherent-27. Naive is not measured twice for the two neighbor-cell settings. Experiment B reuses the corresponding block-size-128 records from A.

All samples use Release, seed=1, dt=0.2, 100 warmup steps/frames, and 500 measured steps/frames. Plot points represent the median of five repeats; error bars show the observed min–max range, not confidence intervals. The headless metric measures complete simulation-step throughput, while the visualized metric measures complete-frame FPS. Their time difference does not isolate rendering cost. Scene volume is fixed, so increasing the boid count also increases density.

## Verification and Regenerating Figures

Run the following commands from the project root. Statistical verification uses only the Python standard library; it does not run CUDA programs or collect new measurements:

```powershell
python results/boids-experiments-20260905-120048/scripts/verify_statistics.py
```

Regenerating the summary tables and PNG/SVG figures requires NumPy, pandas, and Matplotlib. Versions are listed in [requirements.txt](scripts/requirements.txt); the recorded runtime environment is in [validation.json](summary/validation.json).

```powershell
python -m pip install -r results/boids-experiments-20260905-120048/scripts/requirements.txt
python results/boids-experiments-20260905-120048/scripts/analyze_results.py
```

The plotting script reads the three primary CSV files and the recollection audit data. It updates `summary/` and `figures/` without modifying raw observations or project source code. See [BENCHMARK.md](../../BENCHMARK.md) in the project root for collection parameters and program usage.

## Retained Historical Records

- [raw/runs.zip](raw/runs.zip): byte-preserving archive of 123 individual-run CSV files, containing 275 accepted observations and 30 superseded observations. The primary CSV files contain the accepted data used for analysis; the archive supports verification against the individual runs.
- [collection-manifest.json](provenance/collection-manifest.json): original commands, timestamps, configurations, and hashes. Its `raw/runs/...` paths now refer to identically named ZIP entries, which both analysis scripts can read directly.
- [recollection-audit.json](provenance/recollection-audit.json): reasons and replacement mappings for two early measurement jobs that overlapped compilation of an auxiliary tool. Both complete jobs were recollected. Exclusion was based on timing overlap, not measured performance.
- [independent-numeric-check.json](provenance/independent-numeric-check.json): verification of all accepted raw records, 55 configuration summaries, and 44 speedup comparisons.
- [source-snapshot.zip](provenance/source-snapshot.zip): source code, CMake configuration, source-file hashes, and Git state recorded during collection.
- [environment.json](provenance/environment.json) and [compiler-versions.json](provenance/compiler-versions.json): recorded hardware and toolchain information.
- [driver-settings-readonly.json](provenance/driver-settings-readonly.json): the original read-only driver inspection performed during collection. It did not return an independently verifiable VSync value; the application explicitly requested swap interval 0.

Build logs, one-time collection/packaging/capture tools, driver SDK headers, and duplicate documents are no longer stored as loose files in the report directory. The complete package from before cleanup is retained locally at `build/results-cleanup-backup/boids-experiments-20260905-120048-readme-materials.zip`. Report links and statistical verification do not depend on this local backup.
