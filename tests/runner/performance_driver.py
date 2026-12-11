# SPDX-License-Identifier: GPL-3.0-or-later
"""Explicit runner entry point, preserving numerical certificate gates."""
import argparse
from pathlib import Path
import sys
from schedule import resource_sample
from worker_budget import effective_workers
from memory_guard import effective_available_bytes, floor_bytes
from performance_memory import verify_cgroup, worker_request
import os
# Direct invocation must resolve the development checkout, not site-packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.certification import certify_performance, performance_stability, MAX_SEEDS, PILOT_SEEDS

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stability", action="store_true")
    p.add_argument("--jobs", required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    expected = os.environ.get("PERFORMANCE_MEMORY_LIMIT")
    if not expected:
        raise RuntimeError("Performance memory limit missing; use the bounded local runner")
    verify_cgroup(int(expected))
    floor = floor_bytes(os.environ.get("MEM_FLOOR", "2G"))
    request = worker_request(args.jobs, effective_available_bytes(), floor)
    # Preserve auto CPU policy as well as the additional memory cap.
    if args.jobs == "auto":
        request = str(min(int(request), effective_workers("auto", MAX_SEEDS-PILOT_SEEDS, resource_sample())))
    workers = effective_workers(request, MAX_SEEDS-PILOT_SEEDS, resource_sample())
    print(f"Performance certification: {workers} processes", flush=True)
    if args.stability:
        path, result = performance_stability(args.reference, args.output, workers=workers)
        print("Performance stability report:", path, result["status"], flush=True)
        return 0 if result["status"] == "PASSED" else 1
    path, result = certify_performance(args.reference, args.output, workers=workers)
    print("Performance certificate:", path, result["status"], flush=True)
    return 0 if result["status"] == "CERTIFIED" else 1

if __name__ == "__main__":
    raise SystemExit(main())
