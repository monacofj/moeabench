# SPDX-License-Identifier: GPL-3.0-or-later
import subprocess
import tempfile
import unittest
from pathlib import Path

from documentation_only import documentation_only, editorial_only


class EditorialPolicy(unittest.TestCase):
    def git(self, *args):
        return subprocess.check_output(
            ["git", "-C", str(self.root), *args], stderr=subprocess.DEVNULL
        ).decode().strip()

    def commit(self):
        self.git("add", "-A")
        self.git("commit", "-m", "fixture")
        return self.git("rev-parse", "HEAD")

    def write(self, name):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture\n", encoding="utf-8")
        return path

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.git("init")
        self.git("config", "user.name", "Fixture")
        self.git("config", "user.email", "fixture@example.invalid")
        self.write("paper/paper.bib")
        self.base = self.commit()

    def test_manuscript_move_does_not_change_markdown_policy(self):
        self.write("joss/paper.md")
        self.git("mv", "paper/paper.bib", "joss/paper.bib")
        candidate = self.commit()
        self.assertTrue(editorial_only(self.root, self.base, candidate))
        self.assertFalse(documentation_only(self.root, self.base, candidate))

    def test_mixed_changes_always_require_reference_checks(self):
        for name in ("joss/Makefile", ".github/workflows/joss-manuscript.yml",
                     "REUSE.toml", "moeabench/model.py", "tests/runner/inside.sh"):
            with self.subTest(name=name):
                self.git("checkout", "--detach", self.base)
                self.write("joss/paper.md")
                self.write(name)
                self.assertFalse(editorial_only(self.root, self.base, self.commit()))

    def test_unsafe_or_unavailable_diff_is_not_editorial(self):
        self.write("joss/paper.md").chmod(0o755)
        self.assertFalse(editorial_only(self.root, self.base, self.commit()))
        self.assertFalse(editorial_only(self.root, self.base, self.base))
        self.assertFalse(editorial_only(self.root, "missing", "HEAD"))


if __name__ == "__main__":
    unittest.main()