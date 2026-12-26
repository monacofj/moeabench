# SPDX-License-Identifier: GPL-3.0-or-later
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from podman_optional_checks import changed_inputs, select


class OptionalPodmanChecks(unittest.TestCase):
    def test_input_matrix(self):
        cases = (
            ({"tests/runner/benchmark_workload.py"}, True, False),
            ({"tests/runner/benchmark_pair.py"}, True, False),
            ({"tests/runner/run.sh"}, True, False),
            ({"tests/runner/requirements-hashed.lock"}, True, False),
            ({"README.md", "tests/runner/check_report.py"}, True, False),
            ({"tests/runner/collect-lock.sh"}, False, True),
            ({"tests/runner/requirements.lock"}, False, True),
            ({"tests/runner/Containerfile"}, True, True),
            ({".github/workflows/podman-reference-candidate.yml"}, True, True),
            ({"tests/runner/podman_optional_checks.py"}, True, True),
            ({"tests/runner/benchmark_pair.py", "tests/runner/collect-lock.sh"}, True, True),
            ({"tests/runner/check_report.py", "tests/runner/new.py"}, False, False),
            (set(), False, False),
        )
        for paths, benchmark, lock in cases:
            with self.subTest(paths=paths):
                result = select(paths, paths)
                self.assertEqual((result["benchmark"], result["lock"]), (benchmark, lock))

    def test_full_qualification_only_omitted_for_isolated_edits(self):
        optional = {"tests/runner/benchmark_workload.py", "tests/runner/collect-lock.sh"}
        self.assertFalse(select(optional, optional)["qualify"])
        for extra in ("tests/runner/new.py", "README.md", "Makefile", "tests/runner/run.sh",
                      "tests/runner/schedule.py", "tests/runner/attestation.py"):
            with self.subTest(extra=extra):
                paths = optional | {extra}
                self.assertTrue(select(paths, paths)["qualify"])
        self.assertTrue(select(optional, set())["qualify"])

    def test_rename_unknown_path_and_invalid_ref(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def git(*args):
                return subprocess.check_output(["git", "-C", tmp, *args], text=True).strip()

            git("init", "--quiet")
            git("config", "user.name", "Fixture")
            git("config", "user.email", "fixture@example.invalid")
            git("config", "diff.renames", "true")
            runner = root / "tests/runner"
            runner.mkdir(parents=True)
            (runner / "collect-lock.sh").write_text("original\n")
            git("add", ".")
            git("commit", "--quiet", "-m", "base")
            base = git("rev-parse", "HEAD")
            git("mv", "tests/runner/collect-lock.sh", "tests/runner/renamed\tfile.sh")
            git("commit", "--quiet", "-m", "rename")
            self.assertEqual(changed_inputs(root, base, "HEAD"),
                             ({"tests/runner/collect-lock.sh", "tests/runner/renamed\tfile.sh"}, set()))

            def cli(ref):
                return subprocess.run(
                    [sys.executable, str(Path(__file__).with_name("podman_optional_checks.py")),
                     "--root", tmp, "--base", ref, "--candidate", "HEAD"],
                    text=True, capture_output=True, check=True,
                )

            result = cli(base)
            self.assertEqual(result.stdout.splitlines(), ["benchmark=false", "lock=true", "qualify=true"])
            self.assertIn(r"renamed\tfile.sh", result.stderr)
            result = cli("missing")
            self.assertEqual(result.stdout.splitlines(), ["benchmark=true", "lock=true", "qualify=true"])
            self.assertIn("Could not classify", result.stderr)

            git("reset", "--hard", base)
            lock_script = runner / "collect-lock.sh"
            lock_script.write_text("edited\n")
            git("commit", "--quiet", "-am", "edit")
            self.assertEqual(cli(base).stdout.splitlines(),
                             ["benchmark=false", "lock=true", "qualify=false"])

            git("update-index", "--chmod=+x", "tests/runner/collect-lock.sh")
            git("commit", "--quiet", "-m", "mode change")
            self.assertEqual(cli(base).stdout.splitlines(),
                             ["benchmark=false", "lock=true", "qualify=true"])


if __name__ == "__main__":
    unittest.main()
