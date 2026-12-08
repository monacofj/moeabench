# SPDX-License-Identifier: GPL-3.0-or-later
"""On-demand smoke execution of distributed scripts and notebook code cells.

Each example receives a private working directory and process.
Package source and read-only inputs are shared through the installed candidate.
Notebook cells run in order in IPython, not a browser or Jupyter frontend.
The exact upstream installation bootstrap is replaced by the installed
candidate; no other cell is skipped.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from schedule import resource_sample
from worker_budget import effective_workers
from memory_guard import admission_batches
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

BOOTSTRAP = "!pip install --quiet git+https://github.com/monacofj/moeabench.git"


def notebook(path):
    from IPython.core.interactiveshell import InteractiveShell

    shell = InteractiveShell.instance()
    shell.user_ns["__file__"] = str(path)
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    for i, cell in enumerate(cells, 1):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if [line.strip() for line in source.splitlines()
            if line.strip() and not line.lstrip().startswith("#")] == [BOOTSTRAP]:
            print(f"Cell {i}: using installed candidate instead of upstream bootstrap", flush=True)
            continue
        print(f"Cell {i}", flush=True)
        result = shell.run_cell(source, store_history=False)
        result.raise_error()


def example_paths(directory):
    """Require one notebook per distributed script, and vice versa."""
    paths = sorted(p for p in directory.glob("example*")
                   if p.is_file() and p.suffix in (".py", ".ipynb"))
    scripts = {p.stem for p in paths if p.suffix == ".py"}
    notebooks = {p.stem for p in paths if p.suffix == ".ipynb"}
    if not paths:
        raise RuntimeError("No distributed examples found")
    missing_notebooks = sorted(scripts - notebooks)
    missing_scripts = sorted(notebooks - scripts)
    if missing_notebooks or missing_scripts:
        raise RuntimeError(
            f"Example mirror parity failed: missing notebooks={missing_notebooks}; "
            f"missing scripts={missing_scripts}"
        )
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path)
    parser.add_argument("--jobs", default=os.environ.get("JOBS", "auto"))
    parser.add_argument("--output", type=Path, default=Path("/evidence/examples"))
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()
    if args.notebook:
        notebook(args.notebook)
        return 0
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    root = Path(__file__).resolve().parents[2]
    examples = root / "examples"
    paths = example_paths(examples)
    print(f"EXAMPLE MIRROR PARITY: {len(paths) // 2} pairs PASS", flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    workers = effective_workers(args.jobs, len(paths), resource_sample())
    print(f"Scheduling {len(paths)} examples with {workers} workers", flush=True)

    def run_example(path):
        start = time.monotonic()
        print(f"START {path.name}", flush=True)
        with tempfile.TemporaryDirectory(prefix="moeabench-example-") as tmp:
            workspace = Path(tmp)
            target = workspace / path.name
            shutil.copyfile(path, target)
            helper = examples / "mb_path.py"
            if helper.is_file():
                shutil.copyfile(helper, workspace / helper.name)
            command = [sys.executable, str(target)] if path.suffix == ".py" else [
                sys.executable, str(root / "tests/runner/examples.py"), "--notebook", str(target)]
            env = dict(os.environ, PYTHONPATH=str(root), MPLBACKEND="Agg",
                       IPYTHONDIR=str(workspace / ".ipython"),
                       MPLCONFIGDIR=str(workspace / ".matplotlib"))
            with (args.output / (path.name + ".log")).open("w", encoding="utf-8") as log:
                try:
                    rc = subprocess.run(command, cwd=target.parent, env=env, stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout).returncode
                    status = "PASS" if rc == 0 else "FAIL"
                except subprocess.TimeoutExpired:
                    rc, status = None, "TIMEOUT"
        return dict(name=path.name, status=status, exit_code=rc,
                    seconds=round(time.monotonic() - start, 3))

    rows = []
    started = time.monotonic()
    previous = resource_sample()
    sampled = started
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for finished in admission_batches(pool, paths, lambda p, item: p.submit(run_example, item), workers):
            for future, path in finished:
                try:
                    row = future.result()
                except Exception as exc:
                    with (args.output / (path.name + ".log")).open("a", encoding="utf-8") as log:
                        print(repr(exc), file=log)
                    row = dict(name=path.name, status="ERROR", exit_code=None, seconds=None)
                rows.append(row)
                print(f"EXAMPLE {row['status']} {row['name']}", flush=True)
            if finished:
                rows.sort(key=lambda row: row["name"])
                target = args.output / "examples-results.json"
                temporary = target.with_suffix(".tmp")
                temporary.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
                temporary.replace(target)
            current = resource_sample()
            now = time.monotonic()
            cpu = None
            if previous["cpu_usage_usec"] is not None and current["cpu_usage_usec"] is not None and now > sampled:
                cpu = round((current["cpu_usage_usec"] - previous["cpu_usage_usec"]) / ((now-sampled)*1e6), 2)
            failures = sum(row["status"] != "PASS" for row in rows)
            print(f"Progress: {len(rows)}/{len(paths)} finished, {failures} failed, "
                  f"elapsed={now-started:.1f}s, cpu_cores={cpu}, "
                  f"memory_bytes={current['memory_bytes']}, memory_limit={current['memory_limit_bytes']}", flush=True)
            previous, sampled = current, now
    passed = sum(r["status"] == "PASS" for r in rows)
    print(f"EXAMPLES: {passed}/{len(rows)} PASS", flush=True)
    return int(passed != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
