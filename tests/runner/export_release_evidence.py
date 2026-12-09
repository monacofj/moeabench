# SPDX-License-Identifier: GPL-3.0-or-later
"""Export existing successful release attempts, without running or publishing anything."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import tomllib

from export_certification import read, digest, require

SCOPES = ("certify-numeric", "certify-performance", "qualify-release")
COMMON = {"report.md", "results.json", "execution.log", "telemetry.json"}
EXTRA = {"certify-numeric": {"numeric-certificate.json", "certified_environment.json"},
         "certify-performance": {"performance-vs-0.18.0.json", "numeric-certificate.json", "certified_environment.json"},
         "qualify-release": set()}
META = ("source-sha.txt", "image-id.txt", "exit-code.txt")

def snapshot(attempt, scope):
    require(attempt.is_dir() and not attempt.is_symlink(), "Unsafe attempt")
    require(re.fullmatch(r"attempt-[A-Za-z0-9]+", attempt.name), "Invalid attempt name")
    require(attempt.parent.name.startswith(scope + "-"), "Incorrect attempt scope")
    a = attempt / "artifacts"
    require(a.is_dir() and not a.is_symlink(), "Unsafe artifacts directory")
    files = {name: read(attempt / name) for name in META}
    sha = files["source-sha.txt"].decode().strip()
    image = files["image-id.txt"].decode().strip()
    require(re.fullmatch(r"[a-f0-9]{40}", sha), "Invalid revision")
    require(attempt.parent.name.startswith(scope + "-" + sha[:12] + "-"), "Run revision mismatch")
    require(re.fullmatch(r"(sha256:)?[a-f0-9]{64}", image), "Invalid image")
    require(files["exit-code.txt"].strip() == b"0", "Attempt failed")
    manifest_bytes = read(a / "manifest.json")
    manifest = json.loads(manifest_bytes)
    require(isinstance(manifest, dict) and {"report.md", "results.json", "execution.log"} <= manifest.keys()
            and manifest.keys() <= COMMON | EXTRA[scope], "Unexpected or missing artifact")
    require({p.name for p in a.iterdir()} == set(manifest) | {"manifest.json"}, "Unlisted artifact")
    files["artifacts/manifest.json"] = manifest_bytes
    for name, record in manifest.items():
        data = read(a / name)
        require(record == {"bytes": len(data), "sha256": digest(data)}, "Artifact mismatch: " + name)
        files["artifacts/" + name] = data
    result = json.loads(files["artifacts/results.json"])
    require(result.get("source") == sha and result.get("image") == image and result.get("exit_code") == 0,
            "Report provenance mismatch")
    return sha, files, result

def validate(scope, files, result, root, version, identity):
    registry = root / "moeabench/certifications" / version
    numeric = read(registry / "numeric-certificate.json")
    performance = read(registry / "performance-vs-0.18.0.json")
    n, p = json.loads(numeric), json.loads(performance)
    require(n["source_identity"] == p["source_identity"] == identity, "Certificate identity mismatch")
    require(n["version"] == version and n["counts"] == {"status": "PASSED", "suite": "basic"}
            and p["status"] == "CERTIFIED", "Certificate verdict mismatch")
    def same(name, expected):
        require(files.get("artifacts/" + name) == expected, "Registered artifact mismatch: " + name)
    if scope == "certify-numeric":
        same("numeric-certificate.json", numeric)
        same("certified_environment.json", read(root / "moeabench/resources/certified_environment.json"))
        batches = result.get("batches", [])
        require([b.get("suite") for b in batches] == ["UNIT", "INTEGRATION (BASIC)", "STABILITY (BASIC)", "TOTAL"]
                and all(b.get("status") == "PASS" and b.get("passed", 0) > 0 and b["passed"] == b.get("total")
                        and all(b.get(k) == 0 for k in ("failed", "errors", "skipped")) for b in batches)
                and sum(b["passed"] for b in batches[:-1]) == batches[-1]["passed"], "Incomplete BASIC report")
    elif scope == "certify-performance":
        same("performance-vs-0.18.0.json", performance)
        for name, expected in (("numeric-certificate.json", numeric),
                ("certified_environment.json", read(root / "moeabench/resources/certified_environment.json"))):
            if "artifacts/" + name in files:
                same(name, expected)
        expected = {c["id"]: c["decision"] for c in p["cases"]}
        cases = result.get("performance_cases", [])
        require(len(cases) == len(expected) == 6 and
                {c["case"]: c["verdict"] for c in cases} == expected and set(expected.values()) == {"CERTIFIED"},
                "Incomplete performance report")
    else:
        distribution = result.get("distribution", {})
        require(distribution.get("status") == "PASS" and set(distribution.get("checks", [])) ==
                {"twine", "wheel-contents", "sdist-contents", "isolated-wheel"}, "Incomplete distribution report")
        items = distribution.get("artifacts", [])
        require(len(items) == 2 and {x["name"] for x in items} ==
                {f"moeabench-{version}-py3-none-any.whl", f"moeabench-{version}.tar.gz"}
                and all(re.fullmatch(r"[a-f0-9]{64}", x["sha256"]) for x in items), "Invalid distribution hashes")

def committed_identity(root, revision, module):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        archive = tmp / "source.tar"
        with archive.open("wb") as stream:
            subprocess.run(["git", "-C", str(root), "archive", revision], stdout=stream, check=True)
        with tarfile.open(archive) as tar:
            tar.extractall(tmp / "tree", filter="data")
        return module.source_identity(tmp / "tree")

def git_tree(root, revision):
    # Bind package bytes and distribution metadata, including identity-excluded
    # certificates, to the revision actually checked by the distribution runner.
    return subprocess.check_output(["git", "-C", str(root), "ls-tree", "-r", revision, "--",
            "moeabench", "pyproject.toml", "MANIFEST.in", "README.md", "COPYING", "CITATION.cff"])

def check_target(target, files):
    require(not target.is_symlink(), "Unsafe target")
    if not target.exists():
        return False
    require(target.is_dir(), "Invalid target")
    found = {}
    for p in target.rglob("*"):
        require(not p.is_symlink(), "Unsafe destination entry")
        if p.is_file():
            found[p.relative_to(target).as_posix()] = read(p)
    require(found == files, "Conflicting existing evidence: " + str(target))
    return True

def install(parent, slots):
    # Validate all destinations before writing any; never replace existing evidence.
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".export-", dir=parent) as tmp:
        tmp = Path(tmp)
        pending = []
        for name, files in slots:
            target = parent / name
            if check_target(target, files):
                continue
            stage = tmp / name
            for path, data in files.items():
                output = stage / path
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(data)
            pending.append((stage, target, files))
        for stage, target, files in pending:
            if not check_target(target, files):
                stage.rename(target)

def export(root, attempts):
    root = root.resolve()
    require(not subprocess.check_output(["git", "-C", str(root), "status", "--porcelain",
            "--untracked-files=no"], text=True).strip(), "Commit tracked changes before export")
    version = tomllib.loads(read(root / "pyproject.toml").decode())["project"]["version"]
    require(re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version) and version != "0.18.0", "Invalid release version")
    spec = importlib.util.spec_from_file_location("_identity", root / "scripts/source_identity.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    identity = committed_identity(root, "HEAD", module)
    parent = root / "evidence" / "release" / version
    for directory in (root / "evidence", parent.parent, parent):
        require(not directory.is_symlink(), "Unsafe evidence directory")
    slots = []
    for scope, attempt in zip(SCOPES, attempts, strict=True):
        sha, files, result = snapshot(attempt, scope)
        require(committed_identity(root, sha, module) == identity, "Attempt identity differs from candidate")
        if scope == "qualify-release":
            require(git_tree(root, sha) == git_tree(root, "HEAD"), "Distribution inputs differ from candidate")
        validate(scope, files, result, root, version, identity)
        # Preserve the original numeric slot as historical evidence.
        name = "certify-numeric-current" if scope == "certify-numeric" else scope
        slots.append((name, files))
    install(parent, slots)
    for name, _ in slots:
        print("EXPORTED:", (parent / name).relative_to(root))
    print("RELEASE EVIDENCE EXPORT: PASS")
    print("Review and commit exported evidence; no Git staging, push or release performed.")

def locate(state, scope, identifier):
    require(re.fullmatch(r"[A-Za-z0-9]+", identifier), "Specify an exact attempt identifier")
    matches = list(state.glob(scope + "-*/attempt-" + identifier))
    require(len(matches) == 1, "Expected exactly one attempt: " + scope + "/" + identifier)
    return matches[0]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--numeric", required=True)
    parser.add_argument("--performance", required=True)
    parser.add_argument("--distribution", required=True)
    args = parser.parse_args()
    state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "moeabench/testing"
    try:
        export(args.root, [locate(state, scope, identifier) for scope, identifier in
               zip(SCOPES, (args.numeric, args.performance, args.distribution), strict=True)])
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        raise SystemExit("Release evidence export refused: " + str(exc))
