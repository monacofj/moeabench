# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent task scheduling; no changes to scientific algorithms or seeds."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
from worker_budget import effective_workers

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

def resource_sample():
    """Container cgroup v2 metrics; absent metrics remain explicitly unknown."""
    base = Path("/sys/fs/cgroup")
    def read(name):
        try:
            return (base / name).read_text().strip()
        except OSError:
            return None
    cpu = read("cpu.stat")
    usage = dict(line.split() for line in cpu.splitlines()).get("usage_usec") if cpu else None
    memory = read("memory.current")
    limit = read("memory.max")
    quota = read("cpu.max")
    return {"cpu_usage_usec": int(usage) if usage else None,
            "memory_bytes": int(memory) if memory and memory.isdigit() else None,
            "memory_limit_bytes": int(limit) if limit and limit.isdigit() else None,
            "cpu_quota": quota}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--identity", required=True, help="Source and image identity")
    parser.add_argument("--jobs", required=True)
    parser.add_argument("--plan", choices=("pilot", "gt"), required=True)
    parser.add_argument("--gt-plan", choices=("dimensional", "diversification", "selection", "qualification"), default="dimensional")
    args = parser.parse_args()
    if args.plan != "gt" and args.gt_plan != "dimensional":
        parser.error("GT plan requires --plan gt")
    if args.jobs != "auto" and (not args.jobs.isdecimal() or int(args.jobs) < 1):
        parser.error("jobs must be positive or auto")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.plan == "gt":
        module = {"dimensional": "dtlz56_dimensional_full", "diversification": "dtlz56_diversification", "selection": "dtlz56_selection", "qualification": "dtlz56_qualification"}[args.gt_plan]
        prefix = "" if args.gt_plan == "dimensional" else args.gt_plan + "-"
        if not Path(f"/workspace/scripts/audit/{module}.py").is_file():
            parser.error("GT audit implementation is absent on this source revision")
        tasks = [(f"{prefix}{p}-M{m}", [sys.executable, "-m", f"scripts.audit.{module}",
                                "--problem", p, "--m", str(m)])
                 for p in ("DTLZ5", "DTLZ6") for m in ((5, 6, 10, 20, 40) if args.gt_plan == "qualification" else (10, 20, 40))]
    else:
        tasks = [(f"pilot-{i}", [sys.executable, "-c",
                 f"from pathlib import Path; Path('result.txt').write_text(str({i}**2))"])
                 for i in range(4)]
    # Thread workers supervise independent Python processes, not numerical threads.
    workers = effective_workers(args.jobs, len(tasks), resource_sample())
    os.environ["PYTHONPATH"] = "/workspace"
    print(f"Scheduling {len(tasks)} tasks with {workers} workers", flush=True)
    started = time.monotonic()
    failures = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_task, task, output, args.identity) for task in tasks]
        pending = set(futures)
        done = 0
        previous = resource_sample()
        sampled = time.monotonic()
        while pending:
            finished, pending = wait(pending, timeout=15, return_when=FIRST_COMPLETED)
            for future in finished:
                done += 1
                try:
                    _, rc = future.result()
                    failures += bool(rc)
                except Exception as exc:
                    failures += 1
                    print(f"Task error: {exc}", flush=True)
            current = resource_sample()
            now = time.monotonic()
            cpu = None
            if previous["cpu_usage_usec"] is not None and current["cpu_usage_usec"] is not None and now > sampled:
                cpu = round((current["cpu_usage_usec"]-previous["cpu_usage_usec"])/((now-sampled)*1e6), 2)
            print(f"Progress: {done}/{len(tasks)} finished, {failures} failed, "
                  f"elapsed={now-started:.1f}s, cpu_cores={cpu}, "
                  f"memory_bytes={current['memory_bytes']}, memory_limit={current['memory_limit_bytes']}", flush=True)
            previous, sampled = current, now
    return int(bool(failures))

if __name__ == "__main__":
    sys.exit(main())
