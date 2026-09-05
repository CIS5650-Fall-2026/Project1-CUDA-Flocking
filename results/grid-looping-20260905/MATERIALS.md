# Grid-Looping experiment materials

This directory contains the Grid-Looping extra-credit measurements collected on September 5, 2026. The original fixed-grid course experiments remain in the separate `boids-experiments-20260905-120048` directory.

## Implementation and validation

Dynamic search calculates inclusive min/max cell coordinates from the maximum rule radius. Both Scattered and Coherent use the same range helper, retain exact per-rule particle distance checks, and clip cell indices at the grid boundary. Search uses a conservative bounding range; no sphere–cell rejection or shared-memory optimization is included.

The optional [numerical validation target](../../tests/README.md) compiles the actual [simulation source](../../src/kernel.cu). Six configurations passed 810 fixture cases and 720 continuation steps. The independent GPU neighbor audit checked 43,799,472 particle pairs in fixtures of at most 257 particles; larger 5,000-particle fixtures still compare every position and velocity output. The maximum component errors were `9.54e-7` for position and `4.04e-6` for velocity, below the fixed absolute tolerance `2e-5`. Coherent outputs are aligned through their permutation before comparison. Continuation checks compute a fresh Naive oracle from each step's actual input.

The tests also check cell ranges, empty-cell transitions, old-velocity gathering, pointer swaps, scene wrapping, and radius/cell-boundary cases. Dynamic width 2.5 exercised up to 125 candidate cells. See [combined validation](validation/summary.json) and the six per-configuration JSON files in [validation](validation/). The combined record also includes seven CMake parameter cases, a runtime grid-overflow rejection, 99 CPU checks of visualized CSV metadata, and a completed 100-warmup/500-measured-frame dynamic viewer smoke test. The viewer smoke test is a functional check and is excluded from the performance plots.

## Performance protocol

| Factor | Values |
| --- | --- |
| Algorithms | Scattered, Coherent |
| Search configurations | Fixed 8 cells / width 10; fixed 27 cells / width 5; dynamic widths 10, 5, 7.5, 2.5 |
| Boid counts | 1,000; 5,000; 10,000; 20,000 |
| Threads per block | 128 |
| Initialization | Seed 1, zero velocity, `dt = 0.2` |
| Timing | Release; 100 warmup steps; 500 measured complete simulation steps |
| Repeats | Five independent processes for each of 48 configurations: 240 samples |
| Ordering | Each round contains all 48 configurations in shuffled order; shuffle seed 20260905 |

The collector launches one sample with `--repeats 1` each time. The native `repeat` field therefore remains 1; the added `collection_repeat` field identifies rounds 1–5, and `sequence` records execution order. The remaining native CSV fields are preserved from each executable's output. Initialization is outside timing. Comparisons use the newly collected fixed baselines from the same session.

Summaries report the median and observed min/max across five run-level means. Speedup is fixed median wall time divided by dynamic median wall time **at the same cell width**; values above 1 favor dynamic search. The left plot shows these ratios. The right plot shows median simulation throughput at 10,000 boids with min–max bars, not confidence intervals. This extra-credit experiment measures headless simulation only; the base report's visualized comparisons are unchanged.

## Files

| File | Contents |
| --- | --- |
| [raw/headless.csv](raw/headless.csv) | All 240 accepted observations, with collection labels |
| [summary/summary.csv](summary/summary.csv) | 48 configuration summaries |
| [summary/speedups.csv](summary/speedups.csv) | 16 comparisons at matched cell widths |
| [summary/validation.json](summary/validation.json) | Dataset/metadata checks and raw-data hash |
| [summary/independent-check.json](summary/independent-check.json) | Independent statistics, sample, sequence, and source-hash audit |
| [figures/grid-looping.png](figures/grid-looping.png) / [SVG](figures/grid-looping.svg) | README performance figure |
| [collection.json](collection.json) | Execution sequence, timestamps, and source/binary/sample hashes |
| [source-snapshot.zip](source-snapshot.zip) | Simulation, build, and numerical-test sources used for this run |
| [scripts/collect.py](scripts/collect.py) | Serial build/validation and randomized collection commands |
| [scripts/analyze.py](scripts/analyze.py) | Input checks, summary calculations, and plotting |

Build logs, per-process temporary CSVs, and configuration binaries remain under the ignored `build/grid-looping-work` directory. The submitted raw CSV retains each native data row plus its collection labels.

## Reproduce

From the repository root, regenerate summaries and figures:

```powershell
python -m pip install -r results/grid-looping-20260905/scripts/requirements.txt
python results/grid-looping-20260905/scripts/analyze.py
```

Numerical checks can be repeated with the commands in [tests/README.md](../../tests/README.md). For a fresh Windows performance collection, first configure `build` using [BENCHMARK.md](../../BENCHMARK.md#first-time-setup), then use a new output directory:

```powershell
python results/grid-looping-20260905/scripts/collect.py all --output results/grid-looping-new
python results/grid-looping-new/scripts/analyze.py
```

The collector refuses to overwrite an existing measured dataset. It configures and validates each variant before measuring, then leaves the build cache on dynamic width 2.5. Restore the default viewer and benchmark with the reset command in [BENCHMARK.md](../../BENCHMARK.md#grid-search-block-size-and-coherent-kernel). The validation target is optional and can be disabled with `-DBOIDS_BUILD_VALIDATION=OFF`.
