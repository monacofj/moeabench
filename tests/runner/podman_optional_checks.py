# SPDX-License-Identifier: GPL-3.0-or-later
"""Select expensive stages within an already-triggered Podman workflow."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


WORKFLOW = ".github/workflows/podman-reference-candidate.yml"
CLASSIFIER = "tests/runner/podman_optional_checks.py"
IMAGE_RECIPE = "tests/runner/Containerfile"
SHARED = {WORKFLOW, CLASSIFIER, IMAGE_RECIPE}
BENCHMARK_INPUTS = SHARED | {
    ".containerignore", ".dockerignore", ".gitattributes",
    "README.md", "pyproject.toml", "tests/runner/requirements-hashed.lock",
    "tests/runner/run.sh", "tests/runner/benchmark_pair.py",
    "tests/runner/benchmark_workload.py",
}
LOCK_INPUTS = SHARED | {"tests/runner/collect-lock.sh", "tests/runner/requirements.lock"}
# Only in-place edits to these verified, separate entry points and inputs can
# omit live qualification. Shared, structural and unclassified changes cannot.
OPTIONAL_ONLY = {
    "tests/runner/benchmark_pair.py", "tests/runner/benchmark_workload.py",
    "tests/runner/collect-lock.sh", "tests/runner/requirements.lock",
}
FULL = {"benchmark": True, "lock": True, "qualify": True}


def changed_inputs(root, base, candidate):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args],
                                       stderr=subprocess.PIPE)

    base, candidate = (git("rev-parse", "--verify", "--end-of-options",
                           f"{ref}^{{commit}}").decode("ascii").strip()
                       for ref in (base, candidate))
    raw = git("diff", "--raw", "--no-renames", "--no-ext-diff",
              "--ignore-submodules=none", "-z", base, candidate, "--")
    entries = raw.split(b"\0")
    if entries.pop() != b"" or len(entries) % 2:
        raise ValueError("Malformed Git diff")
    paths, edits = set(), set()
    for meta, name in zip(entries[::2], entries[1::2]):
        old, new, _, _, status = meta.decode("ascii").split()
        if not old.startswith(":") or not name or status not in ("A", "D", "M", "T"):
            raise ValueError("Unexpected Git diff entry")
        path = name.decode("utf-8", errors="surrogateescape")
        paths.add(path)
        if status == "M" and old[1:] == new and new in ("100644", "100755"):
            edits.add(path)
    return paths, edits


def select(paths, edits):
    return {
        "benchmark": bool(paths & BENCHMARK_INPUTS),
        "lock": bool(paths & LOCK_INPUTS),
        "qualify": not (paths and paths <= OPTIONAL_ONLY and paths <= edits),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--base", required=True)
    parser.add_argument("--candidate", required=True)
    args = parser.parse_args()
    try:
        paths, edits = changed_inputs(args.root, args.base, args.candidate)
        result = select(paths, edits)
    except (ValueError, OSError, subprocess.SubprocessError):
        print("Could not classify the Git diff; running all Podman stages.",
              file=sys.stderr)
        result = FULL
    else:
        other = sorted(path for path in paths - (BENCHMARK_INPUTS | LOCK_INPUTS)
                       if path.startswith("tests/runner/") and not path.endswith(".md"))
        if other:
            print("Review runner paths with no optional-stage trigger: " + json.dumps(other),
                  file=sys.stderr)
    for name, required in result.items():
        print(f"{name}={str(required).lower()}")


if __name__ == "__main__":
    main()
