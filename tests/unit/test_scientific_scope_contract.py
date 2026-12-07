# SPDX-License-Identifier: GPL-3.0-or-later
"""Guard the ordinary/scientific/research separation and executable paths."""
from pathlib import Path
import re
import runpy

ROOT = Path(__file__).resolve().parents[2]


def test_scientific_scope_is_explicit_and_excluded_from_basic():
    runner = runpy.run_path(str(ROOT / "test.py"))
    scope = runpy.run_path(str(ROOT / "tests/conftest.py"))
    assert runner["_scope_batches"](None) == ["unit", "integration", "stability"]
    assert runner["_scope_batches"]("scientific") == ["scientific"]
    assert runner["_marker_expr"]("scientific", "basic") == "scope_scientific"
    assert runner["_marker_expr"]("unit", "basic") == "scope_unit"
    assert scope["_resolve_scope"]("tests/scientific/test_example.py") == "scientific"
    assert scope["_resolve_scope"]("tests/unit/test_example.py") == "unit"


def test_explicit_workflow_test_paths_resolve():
    pattern = re.compile(
        r"(?:tests/(?:unit|scientific)|docs/research/replay)/test_[A-Za-z0-9_]+\\.py"
    )
    missing = []
    for workflow in (ROOT / ".github/workflows").glob("*.yml"):
        for path in pattern.findall(workflow.read_text(encoding="utf-8")):
            if not (ROOT / path).is_file():
                missing.append((workflow.name, path))
    assert not missing, missing


def test_scientific_and_unit_module_names_do_not_collide():
    unit = {p.name for p in (ROOT / "tests/unit").glob("test_*.py")}
    scientific = {p.name for p in (ROOT / "tests/scientific").glob("test_*.py")}
    research = {p.name for p in (ROOT / "docs/research/replay").glob("test_*.py")}
    assert scientific and research
    assert not unit & scientific
    assert not unit & research
    assert not scientific & research
