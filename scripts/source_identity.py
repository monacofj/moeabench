# SPDX-License-Identifier: GPL-3.0-or-later
"""Versioned identities of software and verification inputs, independent of Git."""
import hashlib
import json
from pathlib import Path

SCHEME = "moeabench-content-v1"
ROOT = Path(__file__).resolve().parents[1]
# Documentation and operational runner are outside the scientific identity.
# The mutable environment manifest and historical registry are independently
# verified by certification. Their contents must not cause a circular digest.
SOURCE_EXCLUDE = {"moeabench/resources/certified_environment.json",
                  "moeabench/resources/certifications"}
VERIFY_EXCLUDE = {"tests/runner"}
CACHE_DIRS = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
REQUIRED_VERIFICATION = ("test.py", "scripts/check_numerical_reference_runtime.py")
OPTIONAL_VERIFICATION = ("pytest.ini", "conftest.py", "tox.ini")

def _digest(root, trees, required, optional=(), exclude=()):
    entries = {}
    def visit(path):
        relative = path.relative_to(root).as_posix()
        if relative in exclude or path.name in CACHE_DIRS:
            return
        if path.is_symlink():
            raise ValueError("Symlink in certification inputs: " + relative)
        if path.is_dir():
            for child in sorted(path.iterdir()):
                visit(child)
        elif path.is_file():
            if path.suffix not in {".pyc", ".pyo"}:
                with path.open("rb") as stream:
                    entries[relative] = hashlib.file_digest(stream, "sha256").hexdigest()
        else:
            raise ValueError("Missing or special certification input: " + relative)
    for name in (*trees, *required):
        visit(root / name)
    for name in optional:
        path = root / name
        if path.exists() or path.is_symlink():
            visit(path)
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()

def source_identity(root=None):
    """Return both mandatory content identities from a complete source tree."""
    root = Path(root).resolve() if root is not None else ROOT
    return {
        "scheme": SCHEME,
        "source_sha256": _digest(root, ("moeabench",), ("pyproject.toml",),
                                 ("setup.py", "setup.cfg"), SOURCE_EXCLUDE),
        # Include the scripts tree conservatively: existing verification tests
        # import several independent audit oracles from scripts/audit.
        "verification_sha256": _digest(root, ("tests", "scripts"),
                                       REQUIRED_VERIFICATION,
                                       OPTIONAL_VERIFICATION, VERIFY_EXCLUDE),
    }
