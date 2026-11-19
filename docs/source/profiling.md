# Computational Profile

To establish an overview of the computational profile of ACES, a collection of various common tasks was queried on the MIMIC-IV dataset in MEDS format.

The MIMIC-IV MEDS schema has approximately 50,000 patients per shard with an average of approximately 80,500,000 total event rows per shard over five shards.

All tests were executed on a Linux server with 36 cores and 340 GBs of RAM available. A single MEDS shard was used, which provides a bounded computational overview of ACES. For instance, if one shard costs $M$ memory and $T$ time, then $N$ shards may be executed in parallel with $N*M$ memory and $T$ time, or in series with $M$ memory and $T*N$ time.

| Task                                                                                                                                                                                  | # Patients | # Samples | Total Time (secs) | Max Memory (MiBs) |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- | --------- | ----------------- | ----------------- |
| [First 24h in-hospital mortality](https://github.com/mmcdermott/PIE_MD/blob/e94189864080f957fcf2b7416c1dde401dfe4c15/tasks/MIMIC-IV/mortality/in_hospital/first_24h.yaml)             | 20,971     | 58,823    | 363.09            | 106,367.14        |
| [First 48h in-hospital mortality](https://github.com/mmcdermott/PIE_MD/blob/e94189864080f957fcf2b7416c1dde401dfe4c15/tasks/MIMIC-IV/mortality/in_hospital/first_48h.yaml)             | 18,847     | 60,471    | 364.62            | 108,913.95        |
| [First 24h in-ICU mortality](https://github.com/mmcdermott/PIE_MD/blob/e94189864080f957fcf2b7416c1dde401dfe4c15/tasks/MIMIC-IV/mortality/in_icu/first_24h.yaml)                       | 4,768      | 7,156     | 216.81            | 39,594.37         |
| [First 48h in-ICU mortality](https://github.com/mmcdermott/PIE_MD/blob/e94189864080f957fcf2b7416c1dde401dfe4c15/tasks/MIMIC-IV/mortality/in_icu/first_48h.yaml)                       | 4,093      | 7,112     | 217.98            | 39,451.86         |
| [30d post-hospital-discharge mortality](https://github.com/mmcdermott/PIE_MD/blob/e94189864080f957fcf2b7416c1dde401dfe4c15/tasks/MIMIC-IV/mortality/post_hospital_discharge/30d.yaml) | 28,416     | 68,547    | 182.91            | 30,434.86         |
| [30d re-admission](https://github.com/mmcdermott/PIE_MD/blob/e94189864080f957fcf2b7416c1dde401dfe4c15/tasks/MIMIC-IV/readmission/30d.yaml)                                            | 18,908     | 464,821   | 367.41            | 106,064.04        |

## Relational and MEDS loader optimizations (2026-11-19)

The Polars benchmark used allocation `23247` on `emimbmgpu40-01`, four CPUs, no GPUs,
Python 3.12, and Polars 2.1.0. The sample contains 1,866,500 rows and 2,048 subjects
from MGB training shard 0. Subjects were selected in source order from the first
8,000,000 rows, then all their rows within that shard were retained. This is a
bounded engineering benchmark, not a representative clinical evaluation or a
full-dataset scalability measurement.

The baseline includes the existing temporal as-of path and query-state lifetime
fixes. Each row below isolates one additional optimization against the preceding
implementation. Three fresh worker processes per version were measured, alternating
execution order. The table reports medians. Runtime excludes imports, sample
preparation, output writes, and equivalence checks. Peak RSS includes imports and
extraction allocations. Filesystem caches were not flushed; runs shared an existing
allocation, so small timing differences should be interpreted cautiously.

| Optimization                                      | Before (s) | After (s) | Speedup | Before peak RSS (MiB) | After peak RSS (MiB) |
| ------------------------------------------------- | ---------: | --------: | ------: | --------------------: | -------------------: |
| Candidate filters before temporal matching        |      3.391 |     0.148 |  22.86x |                  3182 |                  402 |
| Prune events unused by reachable queries          |      0.060 |     0.051 |   1.18x |                   301 |                  261 |
| Apply eligibility conjunctions early              |      0.658 |     0.484 |   1.36x |                   795 |                  628 |
| Lazy MEDS scan and batched predicate evaluation   |      1.124 |     0.409 |   2.75x |                  2752 |                  800 |
| Project label-only results before materialization |      0.523 |     0.168 |   3.11x |                  1388 |                  448 |

Workloads respectively select outpatient-to-lab links with numeric candidate filters,
outpatient boundaries, eligible lab anchors across three temporal links, thirty plain
predicates, and labels from a task with wide audit outputs. These configurations are
performance probes, not production cohort definitions. Speedups must not be multiplied
across rows because the workloads differ.

Every measured output matched in schema, values, and row order. The label-only case
compared canonical label columns. A separate three-repeat comparison of the combined
implementation against the original baseline also passed every equivalence check;
its speedups ranged from 1.11x to 22.60x. Validation also passed 88 focused tests and
36 differential configurations in both audit and label-only modes.

These measurements precede the subsequent physical-column precedence fix for
label-only projection. That fix has separate regression coverage and was not
rebenchmarked; the recorded implementation hashes identify the measured versions.

[Detailed measurements and implementation hashes](../../benchmarks/results/2026-11-19-mgb.json)
include all repetitions for both comparisons. The benchmark driver is
[`benchmarks/polars_performance.py`](../../benchmarks/polars_performance.py).
Its `prepare` command writes a private complete-subject sample; `compare --final`
compares source snapshots named `00-baseline` and `final`, each containing
`relational.py` and `predicates.py`. Omit `--final` to compare the five intermediate
snapshots named in the driver. Sample preparation and measurement must run on an
allocated compute node with access to the input data. Use the same Python environment
and thread count for both implementations.

```bash
POLARS_MAX_THREADS=4 python benchmarks/polars_performance.py prepare \
  --source /path/to/meds/train/0.parquet \
  --output /private/benchmark/sample.parquet \
  --subjects 2048 --prefix-rows 8000000
POLARS_MAX_THREADS=4 python benchmarks/polars_performance.py compare \
  --sample /private/benchmark/sample.parquet \
  --versions /path/to/source-snapshots \
  --work-dir /private/benchmark/outputs \
  --report /private/benchmark/report.json --repeats 3 --final
```

The benchmark keeps patient-level samples and comparison outputs in the supplied
private directory. Only aggregate measurements and code hashes belong in published
reports. The original MGB files are read-only inputs. General relational fallback
joins can still expand substantially; intermediate materialization and the final
DataFrame also mean that extraction is not guaranteed to fit arbitrarily large
histories in bounded memory.
