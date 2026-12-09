# SPDX-License-Identifier: GPL-3.0-or-later
"""Fail-closed resource policy for local performance certification."""
import os
from pathlib import Path
import sys
from memory_guard import floor_bytes, available_bytes, effective_available_bytes

GIB = 1024**3
MIN_BUDGET = 3 * GIB

def host_budget(available, floor, *, minimum=MIN_BUDGET):
    # Reserve headroom even when the user disables the advisory floor.
    reserve = max(2 * GIB, floor)
    budget = (available - reserve) // (1024**2) * (1024**2)
    if budget < minimum:
        raise ValueError("Insufficient host memory for bounded execution")
    return budget

def worker_request(request, available, floor):
    # Account for the parent and imported numerical runtime before launching workers.
    capacity = (available - max(GIB, floor // 2)) // (2 * GIB)
    if capacity < 1:
        raise ValueError("Insufficient container headroom for a performance worker")
    return str(capacity if request == "auto" else min(int(request), capacity))

def verify_cgroup(expected):
    base = Path("/sys/fs/cgroup")
    limit = (base / "memory.max").read_text().strip()
    swap = (base / "memory.swap.max").read_text().strip()
    if limit == "max" or int(limit) > expected or swap != "0":
        raise RuntimeError("Performance container memory/swap limit not enforced")

if __name__ == "__main__":
    if sys.argv[1:] not in (["budget"], ["release-budget"]):
        raise SystemExit("Expected budget or release-budget")
    minimum = GIB if sys.argv[1] == "release-budget" else MIN_BUDGET
    try:
        print(host_budget(available_bytes(), floor_bytes(os.environ.get("MEM_FLOOR", "2G")), minimum=minimum))
    except ValueError as exc:
        raise SystemExit(str(exc))
