# SPDX-License-Identifier: GPL-3.0-or-later
"""Local distribution qualification; consumes existing archives, never builds or publishes."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from email.parser import BytesParser

from performance_memory import verify_cgroup

ROOT = Path("/workspace")
DIST = Path("/distribution")
VERSION = "1.0.0"
WHEEL = f"moeabench-{VERSION}-py3-none-any.whl"
SDIST = f"moeabench-{VERSION}.tar.gz"
PREFIX = f"moeabench-{VERSION}/"

def outcome(name):
    print(f"RELEASE_CHECK {name} PASS", flush=True)

def require(condition, message):
    if not condition:
        raise ValueError(message)

def verify_metadata(data):
    metadata = BytesParser().parsebytes(data)
    require(metadata["Name"].lower() == "moeabench", "Incorrect package name")
    require(metadata["Version"] == VERSION, "Incorrect package version")

def expected_files(root):
    package = root / "moeabench"
    return sorted(p.relative_to(root).as_posix() for p in package.rglob("*")
                  if p.is_file() and p.suffix in (".py", ".json"))

def verify_archives(root, dist):
    required = expected_files(root)
    require(bool(required), "Missing candidate package files")
    for name in ("moeabench/certifications/0.18.0/numeric-certificate.json",
                 "moeabench/certifications/0.18.0/performance-reference.json",
                 "moeabench/certifications/1.0.0/numeric-certificate.json",
                 "moeabench/certifications/1.0.0/performance-vs-0.18.0.json",
                 "moeabench/resources/certified_environment.json"):
        require(name in required, f"Missing candidate resource: {name}")
    with zipfile.ZipFile(dist / WHEEL) as w:
        names = w.namelist()
        require(len(names) == len(set(names)), "Duplicate wheel entries")
        for name in required:
            require(w.read(name) == (root / name).read_bytes(), f"Wheel mismatch: {name}")
        actual = {n for n in names if n.startswith("moeabench/") and n.endswith((".py", ".json"))}
        require(actual == set(required), "Unexpected wheel package files")
        verify_metadata(w.read(f"moeabench-{VERSION}.dist-info/METADATA"))
        licenses = [n for n in names if n.startswith(f"moeabench-{VERSION}.dist-info/") and n.endswith("/COPYING")]
        require(len(licenses) == 1 and w.read(licenses[0]) == (root / "COPYING").read_bytes(), "Wheel license mismatch")
    outcome("wheel-contents")
    with tarfile.open(dist / SDIST, "r:gz") as s:
        names = s.getnames()
        require(len(names) == len(set(names)), "Duplicate sdist entries")
        for name in required + ["COPYING", "pyproject.toml", "MANIFEST.in", "README.md", "CITATION.cff"]:
            member = s.getmember(PREFIX + name)
            require(member.isfile(), f"Invalid sdist member: {name}")
            require(s.extractfile(member).read() == (root / name).read_bytes(), f"Sdist mismatch: {name}")
        actual = {n[len(PREFIX):] for n in names if n.startswith(PREFIX + "moeabench/") and n.endswith((".py", ".json"))}
        require(actual == set(required), "Unexpected sdist package files")
        verify_metadata(s.extractfile(PREFIX + "PKG-INFO").read())
    outcome("sdist-contents")

SMOKE = """
import importlib.metadata as im
from pathlib import Path
import sys
import moeabench as mb
from moeabench.certification import certification_history
assert Path(mb.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
assert mb.__version__ == im.version("moeabench") == "1.0.0"
history = {r["version"]: r for r in certification_history()}
assert "0.18.0" in history
current = history["1.0.0"]
assert current["numeric_certified"]
assert any(p["status"] == "CERTIFIED" and p["source_identity"] == current["source_identity"]
           for p in current["performance_certifications"])
"""

def main():
    verify_cgroup(int(os.environ["PERFORMANCE_MEMORY_LIMIT"]))
    for name in (WHEEL, SDIST):
        with (DIST / name).open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        print(f"RELEASE_ARTIFACT {name} {sha}", flush=True)
    subprocess.run([sys.executable, "-m", "twine", "check", str(DIST / WHEEL),
                    str(DIST / SDIST)], check=True)
    outcome("twine")
    verify_archives(ROOT, DIST)
    # Use the reference image's hash-locked dependencies; never rebuild the wheel.
    with tempfile.TemporaryDirectory() as temp:
        venv = Path(temp) / "venv"
        subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(venv)], check=True)
        python = str(venv / "bin/python")
        env = dict(os.environ, PYTHONPATH="", PYTHONNOUSERSITE="1")
        subprocess.run([python, "-m", "pip", "install", "--no-deps", "--no-index",
                        str(DIST / WHEEL)], cwd=temp, env=env, check=True)
        subprocess.run([python, "-m", "pip", "check"], cwd=temp, env=env, check=True)
        subprocess.run([python, "-I", "-c", SMOKE], cwd=temp, env=env, check=True)
    outcome("isolated-wheel")
    print("DISTRIBUTION QUALIFICATION: PASS", flush=True)

if __name__ == "__main__":
    main()
