# SPDX-License-Identifier: GPL-3.0-or-later
"""Versioned identity of certification inputs, independent of Git."""
import hashlib
from pathlib import Path
import json

SCHEME = "moeabench-source-v1"
ROOT = Path(__file__).resolve().parents[1]
# Cover executable package, tests, scripts and build configuration. Historical
# certificates and the generated current environment manifest are separately
# validated by the certification protocol, not part of the source identity.
TREES = ("moeabench", "tests", "scripts")
REQUIRED = ("pyproject.toml", "test.py")
OPTIONAL = ("pytest.ini", "setup.cfg", "setup.py", "conftest.py", "Makefile")
SUFFIXES = {".py", ".json", ".toml", ".cfg", ".ini", ".txt", ".npz", ".npy",
            ".csv", ".yaml", ".yml", ".sh", ".lock", ".dat", ".pkl", ".pickle"}

def source_identity(root=None):
    root = Path(root).resolve() if root is not None else ROOT
    entries = {}
    def add(path):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink() or any(p.is_symlink() for p in path.parents if p != root and root in p.parents):
            raise ValueError("Symlink in certification inputs: " + relative)
        if not path.is_file():
            raise ValueError("Missing certification input: " + relative)
        entries[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    for name in REQUIRED:
        add(root / name)
    for name in OPTIONAL:
        path = root / name
        if path.exists() or path.is_symlink():
            add(path)
    for name in TREES:
        directory = root / name
        if not directory.is_dir() or directory.is_symlink():
            raise ValueError("Missing or linked certification input directory: " + name)
        for path in directory.rglob("*"):
            relative = path.relative_to(root)
            parts = relative.parts
            if any(p.startswith(".") or p == "__pycache__" for p in parts):
                continue
            if parts[:3] == ("moeabench", "resources", "certifications"):
                continue
            if relative.as_posix() == "moeabench/resources/certified_environment.json":
                continue
            if path.is_symlink():
                raise ValueError("Symlink in certification inputs: " + relative.as_posix())
            if path.is_file() and (path.suffix in SUFFIXES or path.name == "Containerfile"):
                add(path)
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return {"scheme": SCHEME, "sha256": hashlib.sha256(payload.encode("ascii")).hexdigest()}
