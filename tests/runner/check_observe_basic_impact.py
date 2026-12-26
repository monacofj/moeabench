# SPDX-License-Identifier: GPL-3.0-or-later
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from observe_basic_impact import observe


class BasicImpactObservation(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.git("init", "--quiet")
        self.git("config", "user.name", "Fixture")
        self.git("config", "user.email", "fixture@example.invalid")
        self.write("CHANGELOG.md")
        self.write("docs/test.md")
        self.write("tests/unit/test_example.py")
        self.base = self.commit()

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.root), *args],
                                       stderr=subprocess.PIPE).decode().strip()

    def write(self, name, text="original\n"):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def commit(self):
        self.git("add", "-A")
        self.git("commit", "--quiet", "-m", "fixture")
        return self.git("rev-parse", "HEAD")

    def observe(self):
        return observe(self.root, self.base, self.commit())

    def cli(self, *args, candidate="HEAD"):
        result = subprocess.run(
            [sys.executable, str(Path(__file__).with_name("observe_basic_impact.py")),
             "--root", str(self.root), "--base", self.base, "--candidate", candidate, *args],
            capture_output=True, text=True, check=False,
        )
        return result.returncode, json.loads(result.stdout)

    def test_exact_document_edits_only(self):
        self.write("CHANGELOG.md", "edited\n")
        self.write("docs/test.md", "edited\n")
        result = self.observe()
        self.assertEqual(result["no_path_blocker"], ["unit", "integration", "numeric"])
        self.assertTrue(all(not change["not_exempt"] for change in result["changes"]))

    def test_mixed_diff_with_unclassified_file(self):
        self.write("docs/test.md", "edited\n")
        self.write("docs/new\tfile.md")
        result = self.observe()
        self.assertEqual(result["no_path_blocker"], [])
        self.assertEqual(result["changes"][0], {
            "path": "docs/new\tfile.md", "status": "A",
            "not_exempt": ["unit", "integration", "numeric"],
        })

    def test_unit_path_does_not_prove_isolation(self):
        self.write("tests/unit/test_example.py", "edited\n")
        self.assertEqual(self.observe()["no_path_blocker"], [])

    def test_both_sides_of_rename_remain_visible(self):
        self.git("config", "diff.renames", "true")
        self.git("mv", "docs/test.md", "docs/moved.md")
        result = self.observe()
        self.assertEqual(result["no_path_blocker"], [])
        self.assertEqual({(c["path"], c["status"]) for c in result["changes"]}, {
            ("docs/test.md", "D"), ("docs/moved.md", "A"),
        })

    def test_mode_change_and_symlink_are_not_exempt(self):
        self.git("update-index", "--chmod=+x", "CHANGELOG.md")
        self.git("commit", "--quiet", "-m", "mode change")
        result = observe(self.root, self.base, "HEAD")
        self.assertEqual(result["no_path_blocker"], [])
        self.git("reset", "--hard", self.base)
        doc = self.root / "docs/test.md"
        doc.unlink()
        doc.symlink_to("../CHANGELOG.md")
        result = self.observe()
        self.assertEqual(result["no_path_blocker"], [])
        self.assertEqual(result["changes"][0]["status"], "T")

    def test_compare_plan_without_editing_it(self):
        self.write("docs/test.md", "edited\n")
        self.commit()
        plan = self.root / "plan.json"
        original = '{"execute":["numeric"],"reuse":{"unit":"receipt","integration":"receipt"}}'
        plan.write_text(original, encoding="utf-8")
        code, result = self.cli("--plan", str(plan))
        self.assertEqual(code, 0)
        self.assertEqual(result["scheduled_with_no_path_blocker"], ["numeric"])
        self.assertEqual(plan.read_text(encoding="utf-8"), original)

    def test_empty_diff_and_invalid_inputs(self):
        self.assertEqual(observe(self.root, self.base, self.base)["changes"], [])
        plan = self.root / "plan.json"
        plan.write_text('{"execute":["unit","unit","numeric"],"reuse":{}}', encoding="utf-8")
        for args, ref in (((), "missing"), (("--plan", str(plan)), "HEAD")):
            with self.subTest(ref=ref):
                code, result = self.cli(*args, candidate=ref)
                self.assertEqual(code, 2)
                self.assertEqual(result["no_path_blocker"], [])
                self.assertIn("error", result)


if __name__ == "__main__":
    unittest.main()
