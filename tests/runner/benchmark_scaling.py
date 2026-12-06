# SPDX-License-Identifier: GPL-3.0-or-later
"""Matched, non-certifying reference workload and independent-process scaling."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from schedule import resource_sample

HERE = Path(__file__).resolve().parent
SEEDS = tuple(range(22601, 22609))


def run_one(seed):
    raw = subprocess.check_output(
        [sys.executable, str(HERE / "benchmark_workload.py"), "--seed", str(seed)],
        text=True, timeout=120)
    item = json.loads(raw)
    if item["seed"] != seed or not math.isfinite(item["seconds"]) or item["seconds"] <= 0:
        raise ValueError("Invalid workload result")
    if len(item["sha256"]) != 64 or item["points"] <= 0:
        raise ValueError("Invalid workload output")
    if not item["threadpools"] or any(p["num_threads"] != 1 for p in item["threadpools"]):
        raise ValueError("Numerical libraries must remain single-threaded")
    return item


def signature(item):
    return {k: item[k] for k in ("seed", "sha256", "points", "python", "numpy", "pymoo")} | {
        "pools": sorted(tuple(str(p.get(k)) for k in
                     ("internal_api", "version", "architecture", "num_threads"))
                        for p in item["threadpools"])}


def batch(workers, measure=run_one):
    before = resource_sample()
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(measure, SEEDS))
    wall = time.perf_counter() - start
    after = resource_sample()
    return {"workers": workers, "wall_seconds": wall,
            "sum_algorithm_seconds": sum(i["seconds"] for i in results),
            "resources_before": before, "resources_after": after,
            "results": results}


def worker_counts(maximum, resources):
    count = min(maximum, len(SEEDS), len(os.sched_getaffinity(0)))
    quota = resources["cpu_quota"]
    if quota:
        amount, period = quota.split()
        if amount != "max":
            count = min(count, max(1, int(amount)//int(period)))
    limit = resources["memory_limit_bytes"]
    if limit is not None:
        count = min(count, max(1, (limit-(resources["memory_bytes"] or 0))//(2*1024**3)))
    return sorted({1, *(n for n in (2,4,8,count) if n <= count)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-workers", type=int, default=8)
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--revision", required=True)
    args = p.parse_args()
    if args.max_workers < 1 or not 1 <= args.repetitions <= 5:
        p.error("positive workers; 1..5 repetitions")
    resources = resource_sample()
    counts = worker_counts(args.max_workers, resources)
    evidence = {"schema": "moeabench-runner-scaling-v1", "revision": args.revision,
                "workload_sha256": hashlib.sha256((HERE/"benchmark_workload.py").read_bytes()).hexdigest(),
                "lock_sha256": hashlib.sha256((HERE/"requirements-hashed.lock").read_bytes()).hexdigest(),
                "seeds": SEEDS, "worker_counts": counts, "resources": resources,
                "affinity_count": len(os.sched_getaffinity(0)), "batches": [],
                "status": "INCOMPLETE"}
    def save():
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(evidence, indent=2, sort_keys=True)+"\n")
        tmp.replace(args.output)
    save()
    # Warm imports/cache; not counted in scaling measurements.
    run_one(SEEDS[0])
    expected = None
    for rep in range(args.repetitions):
        order = counts if rep % 2 == 0 else counts[::-1]
        for workers in order:
            result = batch(workers)
            current = [signature(i) for i in result["results"]]
            if expected is None:
                expected = current
            result["equivalent"] = current == expected
            result["repetition"] = rep
            evidence["batches"].append(result)
            save()
            print(f"rep={rep+1} workers={workers} wall={result['wall_seconds']:.3f}s equivalent={result['equivalent']}", flush=True)
            if not result["equivalent"]:
                evidence["status"] = "MISMATCH"
                save()
                raise RuntimeError("Worker count changed workload output/profile")
    medians = {str(n): statistics.median(b["wall_seconds"] for b in evidence["batches"] if b["workers"]==n)
               for n in counts}
    evidence["median_seconds"] = medians
    evidence["speedup"] = {n: medians["1"]/v for n,v in medians.items()}
    evidence["status"] = "MATCHED"
    save()
    print(json.dumps(evidence["speedup"], sort_keys=True))


if __name__ == "__main__":
    main()
