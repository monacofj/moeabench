# SPDX-License-Identifier: GPL-3.0-or-later
"""Focused runner parity checks; synthetic files only, no examples executed."""
import ast
from pathlib import Path

import pytest


def load_example_paths():
    # Isolate the pure discovery function from runner-only dependencies.
    source = Path(__file__).resolve().parents[1] / "runner" / "examples.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == "example_paths")
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["example_paths"]


@pytest.mark.parametrize("names, expected", [
    (["example_01.py", "example_01.ipynb", "mb_path.py"], 2),
    (["example_01.py", "example_01.ipynb", "example_full.py", "example_full.ipynb"], 4),
])
def test_matching_pairs(tmp_path, names, expected):
    for name in names:
        (tmp_path / name).touch()
    assert len(load_example_paths()(tmp_path)) == expected


@pytest.mark.parametrize("names, message", [
    (["example_01.py", "example_02.ipynb"], "missing notebooks=.*example_01.*missing scripts=.*example_02"),
    (["example_01.py"], "missing notebooks=.*example_01"),
    (["example_01.ipynb"], "missing scripts=.*example_01"),
    (["mb_path.py"], "No distributed examples"),
])
def test_missing_counterpart(tmp_path, names, message):
    for name in names:
        (tmp_path / name).touch()
    with pytest.raises(RuntimeError, match=message):
        load_example_paths()(tmp_path)
