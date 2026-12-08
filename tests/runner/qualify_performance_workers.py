# SPDX-License-Identifier: GPL-3.0-or-later
"""Non-certifying exact serial/parallel qualification on all six protocol cases."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import subprocess
import sys
from multiprocessing import get_context
from pathlib import Path
import time
import numpy as np
# Direct invocation must resolve the development checkout, not site-packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.certification import (
    _measure_batch, _performance_reports, load_performance_reference,
    _canonical, _revision, _hash_file, MAX_SEEDS,
)
from schedule import resource_sample
from worker_budget import effective_workers

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--jobs", default="auto")
    args = p.parse_args()
    path = Path("moeabench/resources/certifications/0.18.0/performance-reference.json")
    reference = load_performance_reference(path)
    # This is not certification: the candidate version is deliberately newer
    # than the certified historical package. Verify every other dependency
    # and the effective numerical kernels; never rewrite the manifest.
    from moeabench.environment_verification import snapshot, certified_manifest
    actual = snapshot()
    expected = certified_manifest()["versions"]
    if {k:v for k,v in actual.items() if k!="moeabench"} != {k:v for k,v in expected.items() if k!="moeabench"}:
        raise RuntimeError("Reference dependency mismatch")
    subprocess.run([sys.executable, "scripts/check_numerical_reference_runtime.py"], check=True)
    workers = effective_workers(args.jobs, MAX_SEEDS, resource_sample())
    if workers < 2:
        raise RuntimeError("Parallel qualification requires at least two workers")
    evidence = {"schema":"moeabench-performance-worker-qualification-v1",
                "revision":_revision(), "baseline_sha256":_hash_file(path),
                "workers":workers, "candidate_environment":actual, "certified_environment":expected,
                "cases":[], "status":"INCOMPLETE"}
    def save():
        args.output.write_text(json.dumps(evidence, indent=2, sort_keys=True)+"\n")
    save()
    # Compare every planned observation, including those not selected by the
    # prospective sample-size decision. Diagnostic only, never a certificate.
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for case in reference["cases"]:
            front = np.asarray(reference["reference_fronts"][case["reference_id"]]["points"], dtype=float)
            start = time.perf_counter()
            serial = _measure_batch(case, case["seeds"], front)
            serial_time = time.perf_counter()-start
            start = time.perf_counter()
            parallel = _measure_batch(case, case["seeds"], front, pool)
            parallel_time = time.perf_counter()-start
            matched = _canonical(serial) == _canonical(parallel)
            evidence["cases"].append({"id":case["id"],"matched":matched,"serial":serial,
                "parallel":parallel,"serial_seconds":serial_time,"parallel_seconds":parallel_time})
            save()
            print(f"QUALIFICATION {case['id']} {len(serial)} observations matched={matched} serial={serial_time:.3f}s parallel={parallel_time:.3f}s",flush=True)
            if not matched:
                evidence["status"]="MISMATCH"
                save()
                raise RuntimeError("Parallel observation mismatch")
        # Exercise the actual adaptive pilot/confirmatory control path as well.
        serial_reports = _performance_reports(reference)
        parallel_reports = _performance_reports(reference, pool)
        evidence["serial_reports"] = serial_reports
        evidence["parallel_reports"] = parallel_reports
        evidence["status"] = "MATCHED" if _canonical(serial_reports)==_canonical(parallel_reports) else "MISMATCH"
        save()
        if evidence["status"]!="MATCHED":
            raise RuntimeError("Parallel certification report mismatch")
    print("QUALIFICATION MATCHED: 384 observations and six adaptive reports",flush=True)

if __name__ == "__main__":
    main()
