# SPDX-License-Identifier: GPL-3.0-or-later
"""Operational regression checks for #288; never run a solver or certification."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class Defaults(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.state = self.work / "state"
        self.root = self.state / "moeabench/testing"
        self.root.mkdir(parents=True)
        self.pointer = self.root / "latest-numeric-certification"
        self.repo = self.work / "repo"
        runner = self.repo / "tests/runner"
        runner.mkdir(parents=True)
        for name in ("run.sh", "stage_numeric.py"):
            shutil.copyfile(ROOT / "tests/runner" / name, runner / name)
        shutil.copyfile(ROOT / "Makefile", self.repo / "Makefile")
        # Exercise real shell control flow and real digest staging. Stub only
        # container execution and unrelated operational helpers.
        for name in ("numeric_baseline", "telemetry", "performance_report"):
            (runner / (name + ".py")).write_text("pass\n")
        (runner / "performance_memory.py").write_text("print(1073741824)\n")
        (runner / "snapshot.py").write_text(
            "import os, sys, shutil\nfrom pathlib import Path\n"
            "if os.getenv('FAIL_SNAPSHOT'): sys.exit(3)\n"
            "shutil.copytree(Path(sys.argv[1])/'evidence', Path(sys.argv[2])/'artifacts')\n"
        )
        bin_dir = self.work / "bin"
        bin_dir.mkdir()
        podman = bin_dir / "podman"
        podman.write_text("""#!/bin/bash
set -eu
if [[ "$1" == build ]]; then
  while [[ "$1" != --iidfile ]]; do shift; done
  printf 'sha256:%064d\\n' 0 > "$2"
  exit 0
fi
for arg in "$@"; do
  case "$arg" in
    *:/evidence:Z) evidence="${arg%:/evidence:Z}";;
    TEST_SCOPE=*) scope="${arg#TEST_SCOPE=}";;
  esac
done
if [[ "$scope" == certify-numeric ]]; then
  cp "$FIXTURE/"* "$evidence/"
elif [[ "$scope" == certify-performance || "$scope" == new-performance-baseline ]]; then
  if [[ "$(cat "$evidence/numeric-certificate.json")" == incompatible ]]; then
    echo 'Numeric evidence does not match both content identities' >&2
    exit 9
  fi
fi
exit "${FAKE_RC:-0}"
""")
        podman.chmod(0o755)
        self.env = dict(os.environ, XDG_STATE_HOME=str(self.state),
                        PATH=str(bin_dir) + os.pathsep + os.environ["PATH"],
                        ATTESTATION_KEY="", PUBLISH="0", JOBS="1", MEM_FLOOR="2G",
                        GT_PLAN="dimensional")
        for name in ("NUMERIC_RUN", "BASELINE", "FAKE_RC", "FAIL_SNAPSHOT"):
            self.env.pop(name, None)
        self.git("init", "-q")
        self.git("add", ".")
        self.git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                 "commit", "-qm", "fixture")
        self.valid = self.evidence("valid")
        self.env["FIXTURE"] = str(self.valid)

    def git(self, *args):
        subprocess.run(["git", *args], cwd=self.repo, check=True, capture_output=True)

    def evidence(self, name, value=b"compatible"):
        path = self.root / ("certify-numeric-" + name) / "attempt-fixture/artifacts"
        path.mkdir(parents=True)
        (path.parent / "exit-code.txt").write_text("0\n")
        manifest = {}
        for filename, data in (("numeric-certificate.json", value),
                               ("certified_environment.json", b"{}")):
            (path / filename).write_bytes(data)
            manifest[filename] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        (path / "manifest.json").write_text(json.dumps(manifest))
        return path

    def run_target(self, target, **overrides):
        return subprocess.run(["make", target], cwd=self.repo,
                              env=dict(self.env, **overrides), text=True,
                              capture_output=True, timeout=20)

    @staticmethod
    def diagnostics(result):
        return (f"Command: {result.args!r}\nReturn code: {result.returncode}\n"
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}")

    def assert_failure(self, result, message):
        self.assertNotEqual(result.returncode, 0, self.diagnostics(result))
        self.assertIn(message, result.stderr, self.diagnostics(result))

    def test_default_and_override(self):
        self.pointer.write_text(str(self.valid) + "\n")
        for target in ("certify-performance", "new-performance-baseline"):
            result = self.run_target(target)
            self.assertEqual(result.returncode, 0, self.diagnostics(result))
            self.assertIn(str(self.valid), result.stdout, self.diagnostics(result))
        self.pointer.write_text("invalid\n")
        result = self.run_target("certify-performance", NUMERIC_RUN=str(self.valid))
        self.assertEqual(result.returncode, 0, self.diagnostics(result))

    def test_missing_empty_and_malformed(self):
        self.assert_failure(self.run_target("certify-performance"), "No recorded successful")
        for data in ("", "\n", str(self.valid), "relative/artifacts\n",
                     str(self.valid) + "\nextra\n"):
            with self.subTest(data=data):
                self.pointer.write_text(data)
                self.assert_failure(self.run_target("certify-performance"),
                                    "numerical certification pointer")

    def test_integrity_and_compatibility(self):
        bad = self.evidence("incompatible", b"incompatible")
        self.pointer.write_text(str(bad) + "\n")
        result = self.run_target("certify-performance")
        self.assertNotEqual(result.returncode, 0, self.diagnostics(result))
        self.assertIn("Numeric evidence does not match both content identities",
                      result.stdout, self.diagnostics(result))
        (bad / "numeric-certificate.json").write_text("tampered")
        self.assert_failure(self.run_target("certify-performance"), "Numeric evidence digest mismatch")

    def test_last_success(self):
        self.pointer.write_text(str(self.valid) + "\n")
        for env in ({"FAKE_RC": "1"}, {"FAIL_SNAPSHOT": "1"}):
            result = self.run_target("certify-numeric", **env)
            self.assertNotEqual(result.returncode, 0, self.diagnostics(result))
            self.assertEqual(self.pointer.read_text(), str(self.valid) + "\n", self.diagnostics(result))
        result = self.run_target("certify-numeric")
        self.assertEqual(result.returncode, 0, self.diagnostics(result))
        new = Path(self.pointer.read_text().strip())
        self.assertNotEqual(new, self.valid, self.diagnostics(result))
        self.assertTrue((new / "numeric-certificate.json").is_file(), self.diagnostics(result))

    def test_canonical_targets_and_phony(self):
        expected = (
            ("test-numeric", "", "bash tests/runner/run.sh numeric"),
            ("test-numeric", "fixture", "python3 tests/runner/numeric_baseline.py test"),
            ("test-performance", "", "bash tests/runner/run.sh performance-stability"),
            ("test-performance", "fixture", "bash tests/runner/run.sh performance-stability"),
        )
        for target, baseline, command in expected:
            with self.subTest(target=target, baseline=baseline):
                (self.repo / target).touch()
                output = subprocess.check_output(
                    ["make", "-n", target, "BASELINE=" + baseline],
                    cwd=self.repo, env=self.env, text=True
                )
                self.assertEqual(output.strip(), command)
        for obsolete in ("numeric-stability", "performance-stability"):
            with self.subTest(obsolete=obsolete):
                result = subprocess.run(
                    ["make", "-n", obsolete], cwd=self.repo, env=self.env,
                    text=True, capture_output=True, timeout=20
                )
                self.assertNotEqual(result.returncode, 0, self.diagnostics(result))
                self.assertIn("No rule to make target", result.stderr,
                              self.diagnostics(result))


if __name__ == "__main__":
    unittest.main()
