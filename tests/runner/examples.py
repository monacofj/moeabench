# SPDX-License-Identifier: GPL-3.0-or-later
"""On-demand smoke execution of distributed scripts and notebook code cells.

Each example receives a fresh disposable repository copy and process.
Notebook cells run in order in IPython, not a browser or Jupyter frontend.
The exact upstream installation bootstrap is replaced by the installed
candidate; no other cell is skipped.
"""
import argparse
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
        if source.strip() == BOOTSTRAP:
            print(f"Cell {i}: using installed candidate instead of upstream bootstrap", flush=True)
            continue
        print(f"Cell {i}", flush=True)
        result = shell.run_cell(source, store_history=False)
        result.raise_error()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path)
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
    paths = sorted(p for p in examples.glob("example*") if p.is_file() and p.suffix in (".py", ".ipynb"))
    if not paths or not {p.suffix for p in paths} == {".py", ".ipynb"}:
        raise RuntimeError("Expected both scripts and notebooks")
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, path in enumerate(paths, 1):
        start = time.monotonic()
        print(f"[{index}/{len(paths)}] {path.name}", flush=True)
        with tempfile.TemporaryDirectory(prefix="moeabench-example-") as tmp:
            workspace = Path(tmp) / "workspace"
            shutil.copytree(root, workspace, ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache"))
            target = workspace / "examples" / path.name
            command = [sys.executable, str(target)] if path.suffix == ".py" else [
                sys.executable, str(workspace / "tests/runner/examples.py"), "--notebook", str(target)]
            env = dict(os.environ, PYTHONPATH=str(workspace), MPLBACKEND="Agg")
            with (args.output / (path.name + ".log")).open("w", encoding="utf-8") as log:
                try:
                    rc = subprocess.run(command, cwd=target.parent, env=env, stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout).returncode
                    status = "PASS" if rc == 0 else "FAIL"
                except subprocess.TimeoutExpired:
                    rc, status = None, "TIMEOUT"
            rows.append(dict(name=path.name, status=status, exit_code=rc,
                             seconds=round(time.monotonic() - start, 3)))
        print(f"EXAMPLE {status} {path.name}", flush=True)
        (args.output / "examples-results.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    passed = sum(r["status"] == "PASS" for r in rows)
    print(f"EXAMPLES: {passed}/{len(rows)} PASS", flush=True)
    return int(passed != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
