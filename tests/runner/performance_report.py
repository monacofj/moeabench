# SPDX-License-Identifier: GPL-3.0-or-later
"""Advisory host telemetry summary. Never a scientific acceptance gate."""
import json
from pathlib import Path
import sys

def recommend(t, b):
    if not b or t.get("samples", 0) < 5:
        return "Insufficient scheduling or telemetry evidence; no worker adjustment suggested."
    workers, capacity = b["workers"], b["capacity"]
    seconds = t.get("elapsed_seconds", 0)
    pressure = t.get("pressure_stall_us", {})
    if not seconds or "memory_some" not in pressure or "io_some" not in pressure:
        return "Pressure telemetry unavailable; no worker adjustment suggested."
    memory = pressure["memory_some"] / (seconds * 1e6)
    io = pressure["io_some"] / (seconds * 1e6)
    cpu = t.get("utilization_pct", {}).get("cpu", {}).get("max")
    free = t.get("memory_available_min_bytes")
    if memory >= .05 and workers > 1:
        return f"Host memory stalls exceeded 5% of elapsed time; investigate contention or try JOBS={max(1, workers*3//4)}."
    if io >= .05:
        return "Host I/O stalls exceeded 5%; investigate storage or paging before increasing workers."
    if cpu is not None and cpu < 80 and memory < .01 and io < .01 and free is not None:
        # Conservative advisory only; headroom is measured, not a hard cap.
        extra = min(capacity-workers, workers//2 or 1, free//(2*1024**3))
        if extra > 0:
            return f"Observed host headroom suggests trying JOBS={workers+extra} next time; speedup is not guaranteed."
    return "Keep current worker count unless further measurements justify a change."

def main():
    attempt = Path(sys.argv[1])
    t = json.loads((attempt/"telemetry.json").read_text())
    budgets = [json.loads(line.removeprefix("WORKER_BUDGET ")) for line in
               (attempt/"test.log").read_text().splitlines() if line.startswith("WORKER_BUDGET ")]
    b = budgets[-1] if budgets else None
    result = dict(schema=1, worker_budget=b, telemetry=t, recommendation=recommend(t,b))
    (attempt/"performance-report.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    print("\nExecution performance report (host-wide observations)")
    print("Elapsed seconds:", t.get("elapsed_seconds"))
    if b:
        print("Workers:", b["workers"], "/ effective task/resource capacity:", b["capacity"])
    for key in ("utilization_pct", "memory_available_min_bytes", "swap_used_peak_bytes",
                "swap_pages", "pressure_stall_us", "temperature_c"):
        value = t.get(key)
        if key == "utilization_pct":
            value = (value or {}).get("cpu")
        print(key+":", value)
    print("Thermal throttling not measured; temperature alone is not proof of throttling.")
    print(result["recommendation"])

if __name__ == "__main__":
    main()
