# Shared-Memory experiment materials

This collection supports README section 6. It contains actual GPU measurements from September 5, 2026; the earlier required-project and Grid-Looping measurements are unchanged.

## Experiment

All configurations use Coherent, fixed 27-cell search (width 5), block size 128, seed 1, and `dt = 0.2`. Each fresh process performs 100 warmup steps and 500 measured steps. Five rounds independently shuffle all 30 configuration/population combinations using shuffle seed 20260906: **150 samples** in total. Populations are 1k, 5k, 10k, 20k, 50k, and 100k. The full step includes sorting, grid setup, reordering, task construction where applicable, and velocity/position updates.

| Configuration | `BOIDS_COHERENT_KERNEL` | `BOIDS_SHARED_TILE_SIZE` | Purpose |
| --- | --- | --- | --- |
| `global` | 0 | 32 (unused) | Original Coherent baseline |
| `grouped_global` | 1 | 32 | Same query/task mapping with global loads |
| `shared32` | 2 | 32 | Shared-memory tiles of 32 neighbors |
| `shared64` | 2 | 64 | Shared-memory tiles of 64 neighbors |
| `shared128` | 2 | 128 | Shared-memory tiles of 128 neighbors |

The grouped kernels use at most 32 queries per task and a GPU-built task list. Worker blocks are `min(ceil(N / (blockSize / 32)), SM_count * 4)`; each warp iterates through tasks. The task count remains on the GPU. Only `shared32` exactly matches the grouped-global control's batching; `shared64` and `shared128` also change the neighbor batch size. No isolated per-kernel timing or hardware-counter profiling was performed.

Medians and observed min–max ranges summarize five independent samples; they are not confidence intervals. Speedup is baseline median wall time divided by candidate median wall time. Bands use baseline min / candidate max through baseline max / candidate min. Native `repeat` is 1 because each process collects one sample; `collection_repeat` identifies rounds 1–5, and `sequence` preserves the actual execution order.

The strongest shared/original median ratio is 1.59× at 20k with tile 32, but grouped-global is equally fast there. Across all populations, shared32/grouped-global is 0.98–1.03×. Shared is slower than the original kernel at the other populations. These are measured limits of this implementation; the data do not establish a universal shared-memory speedup.

## Files

| Path | Contents |
| --- | --- |
| [raw/headless.csv](raw/headless.csv) | 150 observations with native metadata plus configuration, round, and sequence |
| [summary/summary.csv](summary/summary.csv) | 30 groups: median/min/max wall time, CUDA time, and throughput |
| [summary/speedups.csv](summary/speedups.csv) | 18 shared cases, each compared with original and grouped-global baselines |
| [summary/validation.json](summary/validation.json) | Matrix, metadata, and provenance checks; observed speedup ranges |
| [figures/shared-memory.png](figures/shared-memory.png) · [SVG](figures/shared-memory.svg) | Report figure, including slower cases and grouped-global control |
| [collection.json](collection.json) | Collection order/timestamps, settings, source/sample/binary hashes |
| [source-snapshot.zip](source-snapshot.zip) | Simulation, benchmark, viewer, and numerical-test sources used for this collection |
| [validation/summary.json](validation/summary.json) | Numerical validation overview; individual configuration JSONs are alongside it |
| [validation/sanitizer-summary.json](validation/sanitizer-summary.json) | Broad shared32 checks on the initial validated build |
| [validation/sanitizer-targeted-summary.json](validation/sanitizer-targeted-summary.json) | All three tools on each final shared tile binary, filtered to `kernUpdateVelCoherentGrouped` |
| [validation/sanitizer-details.zip](validation/sanitizer-details.zip) | Exact raw tool logs and quick numerical reports referenced by both sanitizer indexes |
| [validation/reproduction.json](validation/reproduction.json) | Final source hash and portable summary reproduction checks |
| [validation/tooling-checks.zip](validation/tooling-checks.zip) | 396 CPU CSV/configuration checks, six expected CMake rejections, and two resource-limit build/launch checks, with test sources |
| `validation/*-smoke.csv` | Successful viewer/benchmark integration checks; excluded from performance analysis |
| [scripts](scripts) | Collection, independent analysis, and plotting dependency requirements |

The five performance configurations each passed 155 fixtures and 120 continuation steps (775 fixtures and 2,925 numerical steps in total). Maximum position/velocity errors were 8.45e-7 / 4.23e-6, below the absolute tolerance of 2e-5. Tests inspect actual query task coverage and compare produced positions/velocities with Naive. Exact pair masks audit the production grid-range helper; they do not independently instrument every shared-memory load. Final shared32/64/128 memcheck, racecheck, and synccheck runs reported zero errors/hazards; each retained 39 quick fixtures and 12 continuation steps. Broad shared32 checks are separately preserved. Default fixed-8 regression, the headless benchmark, and the viewer benchmark mode also passed.

The core analysis verifies the raw CSV, full sample matrix, compiled/effective metadata, collection manifest, and source-snapshot hashes. At collection time, optional local verification additionally checked all 150 native sample CSVs and five executable hashes. Original per-process outputs and binaries remain in ignored `build/shared-memory-work`; reproducing the published plots does not require that temporary directory.

## Reproduce

From the repository root, with Python and the dependencies in `scripts/requirements.txt`:

```powershell
python results/shared-memory-20260905/scripts/analyze.py
```

To repeat GPU collection, first configure the project using [BENCHMARK.md](../../BENCHMARK.md#first-time-setup), then use a **new** output directory:

```powershell
python results/shared-memory-20260905/scripts/collect.py prepare --output results/shared-memory-rerun
python results/shared-memory-20260905/scripts/collect.py validate --output results/shared-memory-rerun
python results/shared-memory-20260905/scripts/collect.py measure --output results/shared-memory-rerun
python results/shared-memory-20260905/scripts/analyze.py --input results/shared-memory-rerun --verify-local --work-dir build/shared-memory-rerun-work
```

Check each command's exit code before continuing. `prepare` builds all five variants and changes the root build cache; `measure` refuses to overwrite an existing raw collection. Restore the defaults using [BENCHMARK.md](../../BENCHMARK.md#shared-memory-comparison) after experimenting. GPU collection should run sequentially without other GPU tests or programs; sanitizer runs are separate and are described in [tests/README.md](../../tests/README.md#shared-memory-configuration-and-sanitizer-checks).
