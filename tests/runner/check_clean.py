# SPDX-License-Identifier: GPL-3.0-or-later
"""Operational cleanup checks in disposable directories; no solver or Podman."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class Clean(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.repo = self.work / "checkout"
        self.runner = self.repo / "tests/runner"
        self.runner.mkdir(parents=True)
        shutil.copyfile(ROOT / "Makefile", self.repo / "Makefile")
        shutil.copyfile(ROOT / "tests/runner/clean.py", self.runner / "clean.py")

    def file(self, relative):
        path = self.repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
        return path

    def clean(self):
        env = dict(os.environ, XDG_STATE_HOME=str(self.work / "state"))
        result = subprocess.run(["make", "clean"], cwd=self.repo, env=env,
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def test_generated_artifacts_and_idempotence(self):
        paths = [self.file(name) for name in (
            "build/lib/generated.py", "moeabench.egg-info/PKG-INFO",
            ".pytest_cache/cache", ".mypy_cache/cache", ".ruff_cache/cache",
            "moeabench/__pycache__/module.pyc", "tests/nested/__pycache__/x.pyc",
            "scripts/old.pyc", "docs/_build/index.html", "htmlcov/index.html",
            ".coverage", ".coverage.host", "coverage.xml", "nosetests.xml",
            "version.pyc")]
        self.file("clean")  # A file named clean must not suppress the recipe.
        self.clean()
        self.assertTrue(all(not path.exists() for path in paths))
        self.assertTrue((self.repo / "clean").is_file())
        self.assertNotIn("Removed ", self.clean())

    def test_preserved_inputs_and_external_state(self):
        paths = [self.file(name) for name in (
            "moeabench/module.py", "tests/stability_reference_fronts.json",
            "moeabench/certifications/1.0.0/certificate.json",
            "moeabench/resources/certified_environment.json",
            "evidence/receipts/basic/artifacts/execution.log",
            "dist/moeabench.whl", "examples/study_full.zip",
            "examples/results/experiment.pyc", ".venv/lib/module.pyc",
            "tests/venv/lib/module.pyc", "tests/custom-env/pyvenv.cfg",
            "tests/custom-env/lib/module.pyc", "user-data/sample.json",
            "tests/notes.log")]
        state = self.work / "state/moeabench/testing/latest-numeric-certification"
        state.parent.mkdir(parents=True)
        state.write_text("fixture")
        paths.append(state)
        self.clean()
        for path in paths:
            self.assertEqual(path.read_text(), "fixture", str(path))

    def test_symlinks_are_not_followed(self):
        outside = self.work / "outside"
        outside.mkdir()
        payload = outside / "keep.pyc"
        payload.write_text("fixture")
        for name in ("build", "docs", "tests/__pycache__", "examples"):
            (self.repo / name).symlink_to(outside, target_is_directory=True)
        (self.runner / "external.pyc").symlink_to(payload)
        self.clean()
        self.assertEqual(payload.read_text(), "fixture")
        for name in ("build", "docs", "tests/__pycache__", "examples",
                     "tests/runner/external.pyc"):
            self.assertTrue((self.repo / name).is_symlink())


if __name__ == "__main__":
    unittest.main()
