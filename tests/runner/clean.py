# SPDX-License-Identifier: GPL-3.0-or-later
"""Remove regenerable checkout artifacts; never clean scientific or runner state."""
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
CACHES = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
ROOT_DIRS = CACHES | {"build", "moeabench.egg-info", "htmlcov"}
SOURCE_DIRS = ("moeabench", "tests", "scripts", "examples")
PRESERVE = {"evidence", "certifications", "resources", "baselines",
            "data", "results", "artifacts", "dist", "build", "venv", "env", "ENV"}


def remove(path, root):
    if path.is_symlink() or path.is_mount():
        return
    if path.is_dir():
        shutil.rmtree(path)
    elif path.is_file():
        path.unlink()
    else:
        return
    print(f"Removed {path.relative_to(root)}")


def safe_directory(path):
    return path.is_dir() and not path.is_symlink() and not path.is_mount()


def clean(root):
    for name in sorted(ROOT_DIRS):
        path = root / name
        if safe_directory(path):
            remove(path, root)
    for path in sorted(root.glob(".coverage*")):
        if (path.name == ".coverage" or path.name.startswith(".coverage.")) and path.is_file():
            remove(path, root)
    for name in ("coverage.xml", "nosetests.xml"):
        path = root / name
        if path.is_file():
            remove(path, root)
    docs = root / "docs"
    if safe_directory(docs) and safe_directory(docs / "_build"):
        remove(docs / "_build", root)
    for path in sorted(root.iterdir()):
        if path.suffix in {".pyc", ".pyo"} and path.is_file():
            remove(path, root)

    for name in SOURCE_DIRS:
        start = root / name
        if not safe_directory(start):
            continue
        for directory, dirs, files in os.walk(start, topdown=True):
            parent = Path(directory)
            keep = []
            for child in sorted(dirs):
                path = parent / child
                if not safe_directory(path):
                    continue
                if child in CACHES:
                    remove(path, root)
                elif (not child.startswith(".") and child not in PRESERVE
                      and not (path / "pyvenv.cfg").exists()):
                    keep.append(child)
            dirs[:] = keep
            for child in sorted(files):
                path = parent / child
                if path.suffix in {".pyc", ".pyo"} and path.is_file():
                    remove(path, root)


if __name__ == "__main__":
    clean(ROOT)
