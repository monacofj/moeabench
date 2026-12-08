# SPDX-License-Identifier: GPL-3.0-or-later
"""Export reviewed formal certification artifacts locally; no remote operations."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import tempfile
import tarfile

def require(ok, message):
    if not ok:
        raise ValueError(message)

def read(path):
    require(path.is_file() and not path.is_symlink(), "Missing or unsafe file: " + str(path))
    require(path.stat().st_size <= 2 * 1024**2, "Oversized file: " + str(path))
    return path.read_bytes()

def digest(data):
    return hashlib.sha256(data).hexdigest()

def load(path):
    return json.loads(read(path))

def export(root, attempt):
    root, attempt = root.resolve(), attempt.resolve()
    require(not subprocess.check_output(["git", "-C", str(root), "status",
            "--porcelain", "--untracked-files=no"], text=True).strip(),
            "Commit tracked changes before exporting")
    require(read(attempt / "exit-code.txt").strip() == b"0", "Attempt did not pass")
    sha = read(attempt / "source-sha.txt").decode().strip()
    require(re.fullmatch(r"[a-f0-9]{40}", sha), "Invalid source revision")
    require(re.fullmatch(r"(sha256:)?[a-f0-9]{64}",
                         read(attempt / "image-id.txt").decode().strip()), "Invalid image")
    artifacts = attempt / "artifacts"
    manifest = load(artifacts / "manifest.json")
    def artifact(name):
        data = read(artifacts / name)
        require(manifest.get(name) == {"bytes": len(data), "sha256": digest(data)},
                "Artifact mismatch: " + name)
        return data
    report = json.loads(artifact("results.json"))
    require(report.get("source") == sha and report.get("exit_code") == 0,
            "Report provenance mismatch")
    spec = importlib.util.spec_from_file_location("_identity", root / "scripts/source_identity.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Match the runner's exact Git archive, not generated or ignored host files.
    def committed_identity(revision):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            archive = directory / "source.tar"
            with archive.open("wb") as stream:
                subprocess.run(["git", "-C", str(root), "archive", revision],
                               stdout=stream, check=True)
            with tarfile.open(archive) as tar:
                tar.extractall(directory / "tree", filter="data")
            return module.source_identity(directory / "tree")
    identity = committed_identity("HEAD")
    require(committed_identity(sha) == identity, "Tested revision differs from candidate identity")
    import tomllib
    version = tomllib.loads(read(root / "pyproject.toml").decode())["project"]["version"]
    require(re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version), "Unsupported version")
    registry = root / "moeabench/certifications"
    slot = registry / version
    for directory in (registry, slot):
        require(not directory.is_symlink(), "Unsafe registry directory")
    environment_path = root / "moeabench/resources/certified_environment.json"
    numeric_path = slot / "numeric-certificate.json"
    baseline_path = registry / "0.18.0/performance-reference.json"
    fixtures = ("tests/stability_reference_fronts.json", "tests/stability_reference_gt.json",
                "tests/stability_gt_geometry_reference.json", "tests/conventional_metric_reference_v1.json")
    def check_numeric(record, environment):
        require(record.get("source_identity") == identity,
                "Numeric certificate identity mismatch: recorded=" +
                str(record.get("source_identity")) + "; committed=" + str(identity))
        require(record.get("schema") == "moeabench-numeric-certificate" and
                record.get("version") == version and record.get("source_identity") == identity and
                record.get("counts") == {"status": "PASSED", "suite": "basic"},
                "Numeric certificate does not match candidate")
        require(record.get("environment") == environment.get("versions") and
                record["environment"].get("moeabench") == version, "Environment mismatch")
        require(record.get("numerical_fixtures_sha256") ==
                {p: digest(read(root / p)) for p in fixtures}, "Fixture mismatch")
        require(record.get("numerical_profile") == {
                "NPY_DISABLE_CPU_FEATURES": "X86_V4", "OPENBLAS_CORETYPE": "HASWELL",
                "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1"}, "Numerical profile mismatch")
    if "performance-vs-0.18.0.json" in manifest:
        data = artifact("performance-vs-0.18.0.json")
        record = json.loads(data)
        numeric = load(numeric_path)
        check_numeric(numeric, load(environment_path))
        baseline = load(baseline_path)
        require(record.get("schema") == "moeabench-performance-certificate" and
                record.get("source_identity") == identity and record.get("status") == "CERTIFIED" and
                record.get("candidate_environment") == numeric["environment"] and
                record.get("baseline_sha256") == digest(read(baseline_path)) and
                record.get("baseline_source_revision") == baseline.get("source_revision") and
                baseline.get("status") == "APPROVED", "Performance certificate mismatch")
        cases = record.get("cases", [])
        require(len(cases) == 6 and {c["id"] for c in cases} ==
                {c["id"] for c in baseline["cases"]} and
                all(c.get("decision") == "CERTIFIED" for c in cases), "Incomplete performance verdict")
        outputs = [(slot / "performance-vs-0.18.0.json", data, False)]
    else:
        data = artifact("numeric-certificate.json")
        env = artifact("certified_environment.json")
        check_numeric(json.loads(data), json.loads(env))
        batches = report.get("batches", [])
        require([b.get("suite") for b in batches] ==
                ["UNIT", "INTEGRATION (BASIC)", "STABILITY (BASIC)", "TOTAL"] and
                all(b.get("status") == "PASS" and b.get("passed", 0) > 0 and
                    b.get("passed") == b.get("total") and
                    all(b.get(k) == 0 for k in ("failed", "errors", "skipped"))
                    for b in batches) and
                sum(b["passed"] for b in batches[:-1]) == batches[-1]["passed"],
                "Incomplete BASIC result")
        outputs = [(numeric_path, data, False), (environment_path, env, True)]
    require(version != "0.18.0", "Historical registry is immutable")
    for path, data, replace in outputs:
        require(not path.is_symlink(), "Unsafe destination")
        if path.exists() and not replace:
            require(read(path) == data, "Conflicting certificate: " + str(path))
    slot.mkdir(parents=True, exist_ok=True)
    for path, data, replace in outputs:
        if path.exists() and read(path) == data:
            continue
        if replace:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                stream.write(data)
                pending = Path(stream.name)
            pending.chmod(0o644)
            pending.replace(path)
        else:
            with path.open("xb") as stream:
                stream.write(data)
        print("Exported:", path.relative_to(root))
    print("Review and commit exported files; no push or release performed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--attempt", type=Path, required=True)
    args = parser.parse_args()
    export(args.root, args.attempt)
