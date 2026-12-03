# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent task scheduling; no changes to scientific algorithms or seeds."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def files(directory):
    return {str(p.relative_to(directory)): digest(p)
            for p in sorted(directory.rglob("*"))
            if p.is_file() and not p.is_symlink() and p.name != "complete.json"}

def run_task(task, output, identity):
    name, argv = task
    directory = output / name
    directory.mkdir(exist_ok=True)
    marker = directory / "complete.json"
    expected = {"identity": identity, "argv": argv}
    if marker.exists():
        previous = json.loads(marker.read_text())
        if previous == {**expected, "files": files(directory)}:
            print(f"{name}: verified checkpoint reused", flush=True)
            return name, 0
        raise RuntimeError(f"{name}: checkpoint mismatch; preserve evidence and use a new run")
    if any(directory.iterdir()):
        # Interrupted/failed attempts are preserved, not reused as complete.
        archive = output / "attempts"
        archive.mkdir(exist_ok=True)
        directory.rename(archive / f"{name}-{uuid.uuid4().hex}")
        directory.mkdir()
        print(f"{name}: previous incomplete attempt archived", flush=True)
    started = time.monotonic()
    print(f"{name}: started", flush=True)
    with (directory / "task.log").open("w") as log:
        proc = subprocess.Popen(argv, cwd=directory, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                print(f"[{name}] {line.rstrip()}", flush=True)
            rc = proc.wait()
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
    print(f"{name}: exit={rc}, elapsed={time.monotonic()-started:.1f}s", flush=True)
    if rc == 0:
        pending = directory / "complete.pending"
        record = {**expected, "files": files(directory)}
        pending.write_text(json.dumps(record, sort_keys=True) + "\n")
        pending.replace(marker)
    return name, rc

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--identity", required=True, help="Source and image identity")
    parser.add_argument("--jobs", type=int, required=True)
    parser.add_argument("--plan", choices=("pilot", "gt"), required=True)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.plan == "gt":
        if not Path("/workspace/scripts/audit/dtlz56_dimensional_full.py").is_file():
            parser.error("GT audit implementation is absent on this source revision")
        tasks = [(f"{p}-M{m}", [sys.executable, "-m", "scripts.audit.dtlz56_dimensional_full",
                                "--problem", p, "--m", str(m)])
                 for p in ("DTLZ5", "DTLZ6") for m in (10, 20, 40)]
    else:
        tasks = [(f"pilot-{i}", [sys.executable, "-c",
                 f"from pathlib import Path; Path('result.txt').write_text(str({i}**2))"])
                 for i in range(4)]
    # Thread workers supervise independent Python processes, not numerical threads.
    workers = min(args.jobs, len(tasks), len(os.sched_getaffinity(0)))
    os.environ["PYTHONPATH"] = "/workspace"
    print(f"Scheduling {len(tasks)} tasks with {workers} workers", flush=True)
    started = time.monotonic()
    failures = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_task, task, output, args.identity) for task in tasks]
        for done, future in enumerate(as_completed(futures), 1):
            try:
                _, rc = future.result()
                failures += bool(rc)
            except Exception as exc:
                failures += 1
                print(f"Task error: {exc}", flush=True)
            print(f"Progress: {done}/{len(tasks)} finished, {failures} failed, "
                  f"elapsed={time.monotonic()-started:.1f}s", flush=True)
    return int(bool(failures))

if __name__ == "__main__":
    sys.exit(main())
