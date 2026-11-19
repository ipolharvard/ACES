"""Compare isolated Polars implementations on an explicitly supplied MEDS sample.

Run on a compute node. Each version directory contains relational.py and predicates.py. Patient-level outputs
stay in the supplied private work directory; the JSON report contains only timings, memory, row counts, and
output-equivalence results.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import resource
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

import polars as pl


def prepare(args):
    """Select bounded subjects, then retain their complete histories in one shard."""
    source = pl.scan_parquet(args.source)
    subjects = (
        source.select("subject_id")
        .head(args.prefix_rows)
        .unique(maintain_order=True)
        .head(args.subjects)
        .collect()
    )
    args.output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    source.join(subjects.lazy(), on="subject_id", how="semi", maintain_order="left").sink_parquet(args.output)
    summary = (
        pl.scan_parquet(args.output)
        .select(pl.len().alias("rows"), pl.col("subject_id").n_unique().alias("subjects"))
        .collect()
        .to_dicts()[0]
    )
    summary.update(source=str(args.source), prefix_rows=args.prefix_rows, polars=pl.__version__)
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(f"aces.{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def task_for(case, columns):
    task = {
        "engine": "relational",
        "schema_version": 1,
        "predicates": {
            "visit": {"code": {"regex": "^OUTPATIENT//"}},
            "lab": {"code": {"regex": "^LAB//"}},
            "vital": {"code": {"regex": "^VITAL//"}},
        },
        "trigger": "visit",
        "index_timestamp": "trigger.time",
        "label": "is_not_null(next.time)",
        "relations": {"next": {"predicate": "lab", "where": "event.time > trigger.time"}},
    }
    if case == "candidate_filter":
        task["relations"]["next"]["where"] += " and event.numeric_value > 0"
    elif case == "event_filter":
        task["relations"] = {"next": {"predicate": "visit", "select": "last"}}
    elif case == "eligibility":
        task["trigger"] = "lab"
        task["include"] = "trigger.numeric_value > 100"
        task["relations"] = {
            "next": {"predicate": "vital", "where": "event.time > trigger.time"},
            "later": {"predicate": "vital", "where": "event.time > next.time"},
            "last": {"predicate": "lab", "where": "event.time > later.time"},
        }
    elif case == "label_projection":
        task["output"] = {f"audit_{name}": f"trigger.{name}" for name in columns}
    return task


def worker(args):
    # Imports and process startup are excluded from wall time, but included in peak RSS.
    import aces.config

    module = load_module(args.version / "relational.py", "benchmark_relational")
    if args.case == "lazy_loader":
        predicates = load_module(args.version / "predicates.py", "benchmark_predicates")
        definitions = {
            f"predicate_{i}": aces.config.PlainPredicateConfig(
                code={"regex": f"^{prefix}//"}, value_min=i if i % 2 else None
            )
            for i, prefix in enumerate(["LAB", "VITAL", "OUTPATIENT", "DIAGNOSIS", "MEDICATION"] * 6)
        }
        start = time.perf_counter()
        result = predicates.generate_plain_predicates_from_meds(args.sample, definitions)
    else:
        source = pl.scan_parquet(args.sample)
        cfg = module.RelationalTaskConfig.from_dict(task_for(args.case, source.collect_schema().names()))
        kwargs = {"include_audit": False} if args.labels_only else {}
        start = time.perf_counter()
        result = module.extract(cfg, source, **kwargs)
        if args.case == "label_projection":
            result = result.select("subject_id", "index_timestamp", "label")
    elapsed = time.perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    result.write_parquet(args.output)
    print(json.dumps({"seconds": elapsed, "peak_rss_mib": peak, "output_rows": result.height}))


def compare(args):
    args.work_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    versions = [
        ("candidate_filter", "00-baseline", "01-candidate-filter"),
        ("event_filter", "01-candidate-filter", "02-event-filter"),
        ("eligibility", "02-event-filter", "03-eligibility"),
        ("lazy_loader", "03-eligibility", "04-lazy-loader"),
        ("label_projection", "04-lazy-loader", "05-label-projection"),
    ]
    if args.final:
        versions = [(case, "00-baseline", "final") for case, _, _ in versions]
    report = {
        "polars": pl.__version__,
        "threads": pl.thread_pool_size(),
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "sample": str(args.sample),
        "repeats": args.repeats,
        "rows": pl.scan_parquet(args.sample).select(pl.len()).collect().item(),
        "cases": {},
    }
    for case, before, after in versions:
        measurements = {"before": [], "after": []}
        reference = None
        for repeat in range(args.repeats):
            # Alternate execution order to reduce warm-cache/order bias.
            order = [("before", before), ("after", after)]
            if repeat % 2:
                order.reverse()
            for label, version in order:
                output = args.work_dir / f"{case}-{label}-{repeat}.parquet"
                command = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "worker",
                    "--sample",
                    str(args.sample),
                    "--version",
                    str(args.versions / version),
                    "--case",
                    case,
                    "--output",
                    str(output),
                ]
                if case == "label_projection" and label == "after":
                    command.append("--labels-only")
                completed = subprocess.run(
                    command, check=True, text=True, capture_output=True, timeout=args.timeout
                )
                if completed.stderr:
                    print(completed.stderr, file=sys.stderr, end="", flush=True)
                measurements[label].append(json.loads(completed.stdout))
                actual = pl.read_parquet(output)
                if reference is None:
                    reference = actual
                elif actual.schema != reference.schema or not actual.equals(reference):
                    raise AssertionError(f"Output mismatch: {case}, {label}, repeat {repeat}")
        entry = {
            "equivalent": True,
            "versions": [before, after],
            "runs": measurements,
            "source_sha256": {
                version: {
                    name: hashlib.sha256((args.versions / version / name).read_bytes()).hexdigest()
                    for name in ["relational.py", "predicates.py"]
                }
                for version in [before, after]
            },
        }
        for label, runs in measurements.items():
            entry[label] = {
                "median_seconds": statistics.median(run["seconds"] for run in runs),
                "median_peak_rss_mib": statistics.median(run["peak_rss_mib"] for run in runs),
                "output_rows": runs[0]["output_rows"],
            }
        report["cases"][case] = entry
        args.report.write_text(json.dumps(report, indent=2) + "\n")
        print(
            json.dumps({case: {k: v for k, v in entry.items() if k not in {"runs", "source_sha256"}}}),
            flush=True,
        )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--subjects", type=int, default=256)
    prep.add_argument("--prefix-rows", type=int, default=1_000_000)
    run = sub.add_parser("worker")
    run.add_argument("--sample", type=Path, required=True)
    run.add_argument("--version", type=Path, required=True)
    run.add_argument("--case", required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--labels-only", action="store_true")
    compare_parser = sub.add_parser("compare")
    compare_parser.add_argument("--sample", type=Path, required=True)
    compare_parser.add_argument("--versions", type=Path, required=True)
    compare_parser.add_argument("--work-dir", type=Path, required=True)
    compare_parser.add_argument("--report", type=Path, required=True)
    compare_parser.add_argument("--repeats", type=int, default=3)
    compare_parser.add_argument("--timeout", type=int, default=300)
    compare_parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    if args.mode == "worker":
        worker(args)
    elif args.mode == "prepare":
        prepare(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
