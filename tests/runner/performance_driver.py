# SPDX-License-Identifier: GPL-3.0-or-later
"""Explicit runner entry point, preserving numerical certificate gates."""
import argparse
from pathlib import Path
import sys
from schedule import resource_sample
from worker_budget import effective_workers
# Direct invocation must resolve the development checkout, not site-packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.certification import certify_performance, MAX_SEEDS, PILOT_SEEDS

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    workers = effective_workers(args.jobs, MAX_SEEDS-PILOT_SEEDS, resource_sample())
    print(f"Performance certification: {workers} processes", flush=True)
    path, result = certify_performance(args.reference, args.output, workers=workers)
    print("Performance certificate:", path, result["status"], flush=True)
    return 0 if result["status"] == "CERTIFIED" else 1

if __name__ == "__main__":
    raise SystemExit(main())
