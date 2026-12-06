# SPDX-License-Identifier: GPL-3.0-or-later
"""Conservative worker allocation for independent reference tasks."""
import os
import json

GIB = 1024**3

def worker_budget(request, tasks, *, affinity, quota=None, available=None):
    """Pure policy: auto reserves half of effective logical CPU capacity."""
    if tasks < 1 or affinity < 1:
        raise ValueError("Positive task count and CPU affinity required")
    capacity = affinity
    if quota:
        amount, period = quota.split()
        if amount != "max":
            capacity = min(capacity, max(1, int(amount) // int(period)))
    requested = max(1, capacity // 2) if request == "auto" else int(request)
    if requested < 1:
        raise ValueError("JOBS must be positive or auto")
    memory = max(1, available // (2 * GIB)) if available is not None else capacity
    return max(1, min(requested, capacity, memory, tasks))

def effective_workers(request, tasks, resources):
    available = []
    limit = resources["memory_limit_bytes"]
    if limit is not None:
        available.append(max(0, limit - (resources["memory_bytes"] or 0)))
    affinity = len(os.sched_getaffinity(0))
    capacity = worker_budget(str(affinity), tasks, affinity=affinity,
                             quota=resources["cpu_quota"],
                             available=min(available) if available else None)
    selected = worker_budget(request, tasks, affinity=affinity,
                              quota=resources["cpu_quota"],
                              available=min(available) if available else None)
    print("WORKER_BUDGET " + json.dumps(dict(request=request, workers=selected,
          capacity=capacity, affinity=affinity, cpu_quota=resources["cpu_quota"],
          container_memory_limit_bytes=limit, tasks=tasks)), flush=True)
    return selected
