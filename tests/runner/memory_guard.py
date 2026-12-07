# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared memory admission policy for independent runner tasks."""
import os
from pathlib import Path
import re
import time
from concurrent.futures import wait, FIRST_COMPLETED

def floor_bytes(value):
    match = re.fullmatch(r"([0-9]+)([KMG]?)", value.upper())
    if not match:
        raise ValueError("MEM_FLOOR must be an integer optionally suffixed K, M or G")
    return int(match[1]) * 1024 ** (" KMG".index(match[2] or " "))

def available_bytes():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable unavailable")

def admission_batches(pool, items, submit, workers, *, floor=None, sample=available_bytes):
    """Bound outstanding futures and stagger launches so allocation is observable."""
    floor = floor_bytes(os.environ.get("MEM_FLOOR", "2G")) if floor is None else floor
    queue = iter(items)
    remaining = next(queue, None)
    active = {}
    blocked_since = None
    next_launch = 0.0
    while remaining is not None or active:
        now = time.monotonic()
        allowed = not floor or sample() >= floor
        if remaining is not None and len(active) < workers and allowed and now >= next_launch:
            active[submit(pool, remaining)] = remaining
            remaining = next(queue, None)
            blocked_since = None
            next_launch = now + (0.5 if floor else 0)
        elif remaining is not None and not allowed:
            if blocked_since is None:
                print("MEMORY_GUARD: pausing new tasks below MEM_FLOOR", flush=True)
                blocked_since = now
            if not active and now - blocked_since >= 60:
                raise RuntimeError("MEMORY_GUARD: insufficient available memory for 60 seconds")
        if active:
            finished, _ = wait(active, timeout=0.5, return_when=FIRST_COMPLETED)
            if finished:
                yield [(future, active.pop(future)) for future in finished]
        elif remaining is not None:
            time.sleep(0.5)
