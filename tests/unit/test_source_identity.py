# SPDX-License-Identifier: GPL-3.0-or-later
"""Content identity contracts; no Git repository or numerical reference changes."""
import shutil

import pytest

from moeabench.source_identity import source_identity


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "source"
    for name in ("moeabench/resources/certifications", "tests/runner",
                 "scripts", "examples", "docs"):
        (root / name).mkdir(parents=True)
    for name in ("pyproject.toml", "test.py", "moeabench/core.py",
                 "tests/test_case.py", "tests/reference.binary",
                 "scripts/check_numerical_reference_runtime.py"):
        (root / name).write_text("initial")
    return root


def test_relocation_and_documentation_do_not_change_identity(tree, tmp_path):
    original = source_identity(tree)
    for name in ("examples/example.py", "docs/manual.md",
                 "tests/runner/run.sh", "moeabench/resources/certified_environment.json",
                 "moeabench/resources/certifications/history.json"):
        (tree / name).write_text("changed")
    (tree / "tests/__pycache__").mkdir()
    (tree / "tests/__pycache__/test_case.pyc").write_bytes(b"generated")
    copy = tmp_path / "relocated"
    shutil.copytree(tree, copy)
    assert source_identity(tree) == original == source_identity(copy)


@pytest.mark.parametrize("name,changed,unchanged", [
    ("moeabench/core.py", "source_sha256", "verification_sha256"),
    ("pyproject.toml", "source_sha256", "verification_sha256"),
    ("tests/test_case.py", "verification_sha256", "source_sha256"),
    ("tests/reference.binary", "verification_sha256", "source_sha256"),
    ("scripts/check_numerical_reference_runtime.py", "verification_sha256", "source_sha256"),
])
def test_change_in_inputs_is_detected(tree, name, changed, unchanged):
    before = source_identity(tree)
    (tree / name).write_text("modified")
    after = source_identity(tree)
    assert before[changed] != after[changed]
    assert before[unchanged] == after[unchanged]


def test_missing_required_input_and_symlink_rejected(tree):
    (tree / "test.py").unlink()
    with pytest.raises(ValueError):
        source_identity(tree)
    (tree / "test.py").write_text("restored")
    (tree / "tests/link").symlink_to(tree / "test.py")
    with pytest.raises(ValueError):
        source_identity(tree)


def test_certificate_content_identity_precedes_git(monkeypatch):
    from moeabench import certification as cert
    identity = {"scheme": "moeabench-content-v1",
                "source_sha256": "a" * 64, "verification_sha256": "b" * 64}
    monkeypatch.setattr(cert, "source_identity", lambda: identity.copy())
    monkeypatch.setattr(cert, "_revision", lambda: "unavailable")
    assert cert._matches_source({"source_identity": identity, "source_revision": "old"})
    assert not cert._matches_source({"source_identity": dict(identity, verification_sha256="c"*64)})
    assert not cert._matches_source({"source_identity": None, "source_revision": "unavailable"})
    assert not cert._matches_source({"source_revision": "unavailable"})
    monkeypatch.setattr(cert, "_revision", lambda: "historical")
    assert cert._matches_source({"source_revision": "historical"})
    assert not cert._matches_source({"source_identity": {}, "source_revision": "historical"})
