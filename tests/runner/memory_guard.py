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

def effective_available_bytes():
    """Host headroom constrained by the visible container cgroup."""
    host = available_bytes()
    base = Path("/sys/fs/cgroup")
    try:
        limit = (base / "memory.max").read_text().strip()
        current = int((base / "memory.current").read_text())
        if limit != "max":
            return min(host, max(0, int(limit) - current))
    except (OSError, ValueError):
        pass
    return host


def admission_batches(pool, items, submit, workers, *, floor=None, sample=effective_available_bytes):
    """Bound outstanding futures and stagger launches so allocation is observable."""
    floor = floor_bytes(os.environ.get("MEM_FLOOR", "2G")) if floor is None else floor
    queue = iter(items)
    remaining = next(queue, None)
    active = {}
    blocked_since = None
    next_launch = 0.0
    last_progress = time.monotonic()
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
                last_progress = time.monotonic()
                yield [(future, active.pop(future)) for future in finished]
            elif time.monotonic() - last_progress >= 15:
                last_progress = time.monotonic()
                yield []
        elif remaining is not None:
            time.sleep(0.5)


def supervise(floor, command):
    """Abort only this execution's process group on sustained critical pressure."""
    import signal
    import subprocess
    if not floor:
        os.execvp(command[0], command)
    # The admission floor is advisory; the emergency threshold is half of it.
    critical = floor // 2
    proc = subprocess.Popen(command, start_new_session=True)
    low_since = None
    def terminate():
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
    try:
        while proc.poll() is None:
            # Release qualification has a separately enforced hard cgroup cap.
            # Its smaller budget must not be mistaken for host memory pressure.
            headroom = (available_bytes() if os.environ.get("MEMORY_GUARD_HOST_ONLY") == "1"
                        else effective_available_bytes())
            now = time.monotonic()
            if headroom < critical:
                if low_since is None:
                    low_since = now
                if now - low_since >= 1:
                    print(f"MEMORY_GUARD: emergency abort; available={headroom}, threshold={critical}", flush=True)
                    terminate()
                    return 75
            else:
                low_since = None
            time.sleep(0.25)
        return proc.returncode if proc.returncode >= 0 else 128 - proc.returncode
    finally:
        if proc.poll() is None:
            terminate()


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        raise SystemExit("Expected command to supervise")
    raise SystemExit(supervise(floor_bytes(os.environ.get("MEM_FLOOR", "2G")), sys.argv[1:]))
