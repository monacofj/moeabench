# SPDX-License-Identifier: GPL-3.0-or-later
"""New infrastructure checks; existing regression tests remain unchanged."""
import shutil
import subprocess
import unittest
from unittest.mock import patch

import attestation as a
import check_attestation
import routine_ci as c


class RoutineChecks(unittest.TestCase):
    def setUp(self):
        self.fixture = check_attestation.AttestationChecks()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.root = self.fixture.root
        self.folder = self.fixture.base
        (self.root / "tests/runner/trust-policy.candidate.json").write_bytes(
            a.canonical(self.fixture.policy_data))

    def test_signed_and_complete(self):
        self.assertEqual(c.signed(self.root, self.root, self.folder)["scope"], "basic")
        self.fixture.sign(self.fixture.other)
        with self.assertRaises(subprocess.CalledProcessError):
            c.signed(self.root, self.root, self.folder)

    def test_tamper_and_changed_inputs(self):
        (self.root/"moeabench/core.py").write_text("different source")
        with self.assertRaises(ValueError):
            c.record(self.root, self.root, self.folder)
        (self.root/"moeabench/core.py").write_text("synthetic input\n")
        (self.folder/"artifacts/results.json").write_text("{}")
        with self.assertRaises(ValueError):
            c.record(self.root, self.root, self.folder)

    def test_fallback_and_explicit(self):
        with patch.object(c,"hosted",return_value=iter(())), patch.object(c.transport,"discover",side_effect=OSError("offline")):
            self.assertEqual(c.plan(self.root,self.root,self.fixture.source,True),
                             {"execute":list(c.SCOPES),"reuse":{}})
        with patch.object(c,"hosted",side_effect=AssertionError("forced mode must not search")):
            self.assertEqual(c.plan(self.root,self.root,self.fixture.source,False),
                             {"execute":list(c.SCOPES),"reuse":{}})

    def test_partial_scope_cover(self):
        pending, reuse = list(c.SCOPES), {}
        c.cover({"scope":"unit"},pending,reuse,"example")
        self.assertEqual(pending,["integration","numeric"])
        self.assertEqual(reuse,{"unit":"example"})

    def test_hosted_provenance_and_rejection(self):
        workflow = self.root/".github/workflows/reference-execution.yml"
        workflow.parent.mkdir(parents=True)
        workflow.write_text("trusted workflow\n")
        run = dict(conclusion="success", head_repository={"full_name":c.transport.REPO},
                   path=".github/workflows/reference-execution.yml", event="workflow_dispatch",
                   id=42, head_sha=self.fixture.source)
        artifact = dict(name="routine-executed", expired=False, size_in_bytes=100)
        def api(path):
            return {"artifacts":[artifact]} if path.endswith("/artifacts") else {"workflow_runs":[run]}
        def download(args, **kwargs):
            from pathlib import Path
            target=Path(args[args.index("--dir")+1])/"basic"
            target.mkdir()
            shutil.copytree(self.folder/"artifacts",target/"artifacts")
            shutil.copyfile(self.folder/"attestation.json",target/"attestation.json")
        for i, payload in enumerate((workflow.read_bytes(), b"changed workflow")):
            output=self.folder/f"hosted-{i}"
            output.mkdir()
            with patch.object(c,"api",side_effect=api), patch.object(c.subprocess,"run",side_effect=download), patch.object(c.transport,"read_file",return_value=payload):
                result=list(c.hosted(self.root,self.root,output,list(c.SCOPES)))
            self.assertEqual(len(result),1 if i==0 else 0)

    def test_review_signals(self):
        base=self.folder/"base-copy"
        shutil.copytree(self.root,base,ignore=shutil.ignore_patterns(".git"))
        self.assertIn("NO NEW TRIGGER",c.scientific_signal(self.root,base))
        (self.root/"moeabench/core.py").write_text("changed")
        self.assertIn("REVIEW:",c.scientific_signal(self.root,base))
        self.assertIn("source_sha256",c.scientific_signal(self.root,base))


if __name__ == "__main__":
    unittest.main(verbosity=2)
