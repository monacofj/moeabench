# SPDX-License-Identifier: GPL-3.0-or-later
"""Local numerical reference objects. No solver, Git or package import."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.source_identity import source_identity

SCHEMA = "moeabench-numeric-baseline-v1"
FRONTS = "tests/stability_reference_fronts.json"
DISTANCES = "tests/stability_reference_gt.json"
GEOMETRY = "tests/stability_gt_geometry_reference.json"
METRICS = "tests/conventional_metric_reference_v1.json"
FILES = (FRONTS, DISTANCES, GEOMETRY, METRICS)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def identifier(value):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value),
            "Expected a full numerical baseline SHA-256")
    return value


def read(path):
    require(path.is_file() and not path.is_symlink(), f"Missing or unsafe file: {path}")
    return path.read_bytes()


def save(path, data, replace=False):
    """Publish a complete object, never overwrite immutable data."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(data)
    try:
        if replace:
            temp.replace(path)
        else:
            os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate JSON key")
    return result


def parse(data):
    value = json.loads(data, object_pairs_hook=unique)
    encode(value)  # Reject non-finite numbers, including exponent overflow.
    require(isinstance(value, dict), "Expected a JSON object")
    return value


def matrix(rows):
    return (isinstance(rows, list) and rows and isinstance(rows[0], list) and rows[0]
            and all(isinstance(row, list) and len(row) == len(rows[0])
                    and all(type(x) in (int, float) for x in row) for row in rows))


def validate(data):
    geometry = parse(data[GEOMETRY])
    problems = geometry["problems"]
    require(geometry["schema"] == 1 and isinstance(problems, dict) and problems,
            "Invalid geometry schema")
    for name, record in problems.items():
        require(record["n_points"] > 0, "Invalid point count")
        if name in {"DPF5", "DTLZ8", "DTLZ9"} or "gt_points" in record:
            require(matrix(record["gt_points"]), "Invalid geometry")
    fronts, distances = parse(data[FRONTS]), parse(data[DISTANCES])
    for level in ("smoke", "basic"):
        cases = fronts[level]
        require(isinstance(cases, list) and cases, "Empty front suite")
        for case in cases:
            require(case["mop"] and case["algorithm"] and case["population"] > 0
                    and case["generations"] > 0 and type(case["seed"]) is int
                    and matrix(case["front"]), "Invalid seeded front")
        bounds = distances[level]
        require(isinstance(bounds, dict) and bounds and bounds.keys() <= problems.keys(),
                "Missing geometry for distance reference")
        for entry in bounds.values():
            for key in ("forward_max", "backward_max"):
                require(type(entry[key]) in (float, int) and entry[key] >= 0, "Invalid bound")
    require(distances["smoke"].keys() <= distances["basic"].keys()
            and distances["basic"].keys() == problems.keys(), "Incomplete geometry coverage")
    metrics = parse(data[METRICS])
    require(metrics["schema"] == "moeabench_conventional_metric_reference_v1",
            "Unsupported metric schema")
    for key in ("cases", "zero_cases"):
        require(isinstance(metrics[key], list) and metrics[key], "Empty metric suite")
        for case in metrics[key]:
            require(case["id"] and case["expected"] and matrix(case["front"])
                    and matrix(case["reference"]), "Invalid metric reference")


def hashes(data):
    return {name: digest(data[name]) for name in FILES}


def now():
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, path):
        self.path = path

    def file(self, kind, key):
        return self.path / kind / (identifier(key) + ".json")

    def current(self):
        return identifier(parse(read(self.path / "current.json"))["baseline_id"])

    def load(self, key, approved=False):
        manifest = parse(read(self.file("manifests", key)))
        components = manifest["components"]
        require(manifest["schema"] == SCHEMA and manifest["baseline_id"] == key
                and set(components) == set(FILES) and digest(encode(components)) == key,
                "Invalid numerical manifest")
        data = {name: read(self.file("components", components[name])) for name in FILES}
        require(hashes(data) == components, "Component hash mismatch")
        validate(data)
        if approved:
            review = parse(read(self.file("approvals", key)))
            require(review["baseline_id"] == key and review["review"].strip()
                    and review["manifest_sha256"] == digest(encode(manifest)),
                    "Invalid approval")
        return data

    def create(self, root, parent=None, inputs=None):
        previous = self.load(parent) if parent else {}
        if inputs:
            names = {p.name for p in inputs.iterdir()}
            require(names and names <= {Path(p).name for p in FILES},
                    "Provide only known reference JSON files in INPUT")
            data = previous.copy() if parent else {p: read(root / p) for p in FILES}
            for name in FILES:
                if Path(name).name in names:
                    data[name] = read(inputs / Path(name).name)
        else:
            data = {p: read(root / p) for p in FILES}
        validate(data)
        components = hashes(data)
        key = digest(encode(components))
        changed = [p for p in FILES if previous.get(p) != data[p]]
        print("Parent:", parent or "none", "Changed:", ", ".join(changed) or "none")
        path = self.file("manifests", key)
        if path.exists():
            self.load(key)
            print("UNCHANGED", key, path)
            return key
        manifest = dict(schema=SCHEMA, baseline_id=key, parent=parent, components=components,
                        created_at_utc=now(), provenance=source_identity(root))
        for name, value in components.items():
            target = self.file("components", value)
            try:
                save(target, data[name])
            except FileExistsError:
                require(read(target) == data[name], "Corrupted stored component")
        save(path, encode(manifest))
        print("CANDIDATE_REQUIRES_REVIEW", key, path)
        return key

    def approve(self, key, review):
        require(review.strip(), "Specify REVIEW identifying the independent review")
        manifest = parse(read(self.file("manifests", key)))
        self.load(key)
        save(self.file("approvals", key), encode(dict(baseline_id=key, review=review,
             approved_at_utc=now(), manifest_sha256=digest(encode(manifest)))))

    def select(self, key):
        self.load(key, approved=True)
        save(self.path / "current.json", encode(dict(baseline_id=key)), replace=True)


def check_official(store, key, root):
    data = store.load(key, approved=True)
    require(all(read(root / name) == data[name] for name in FILES),
            "Approved baseline differs from certification inputs")


def diagnostic(root, data):
    # Keep exploratory runs outside the signed receipt and certificate paths.
    with tempfile.TemporaryDirectory(prefix="moeabench-numeric-") as temp:
        work = Path(temp)
        for name in ("tests", "scripts", "moeabench"):
            shutil.copytree(root / name, work / name, symlinks=True,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for name in ("test.py", "pyproject.toml", "pytest.ini", "conftest.py", "tox.ini"):
            if (root / name).is_file():
                shutil.copyfile(root / name, work / name)
        for name, content in data.items():
            target = work / name
            require(not target.is_symlink(), "Unsafe diagnostic destination")
            target.write_bytes(content)
        subprocess.run([sys.executable, "test.py", "--numeric-stability", "--basic"],
                       cwd=work, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("new", "approve", "select", "test", "check"))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    state = Path(os.getenv("XDG_STATE_HOME") or Path.home() / ".local/state")
    store = Store(state / "moeabench/baselines/numeric")
    key = os.getenv("BASELINE") or None
    try:
        selected = store.path / "current.json"
        if key == "current" or (key is None and args.action in ("new", "check", "test")
                                and (selected.exists() or selected.is_symlink())):
            key = store.current()
            store.load(key, approved=True)
        if args.action == "new":
            inputs = os.getenv("INPUT")
            store.create(ROOT, key, Path(inputs) if inputs else None)
        elif args.action == "approve":
            store.approve(identifier(key), os.getenv("REVIEW", ""))
            print("Approved", key)
        elif args.action == "select":
            store.select(identifier(key))
            print("Selected", key)
        elif args.action == "check":
            if key:
                check_official(store, key, args.root)
                print("Approved numerical inputs verified", key)
        else:
            print("Local diagnostic only", identifier(key), flush=True)
            diagnostic(ROOT, store.load(key))
    except (OSError, ValueError, TypeError, KeyError, AttributeError,
            subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
