# SPDX-License-Identifier: GPL-3.0-or-later
"""Synthetic independent acceptance-policy diagnostics."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import merge_gate as gate
import attestation as a


class MergeGateChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.policy = self.root / "policy.json"
        self.identity = {"scheme":"synthetic","source_sha256":"a"*64,"verification_sha256":"b"*64}
        self.key = a.digest(a.canonical(self.identity))
        for name, value in (("identity",self.identity),("reference_environment","c"*64),("execution_contract","d"*64)):
            p = patch.object(a,name,return_value=value)
            p.start()
            self.addCleanup(p.stop)
        self.decision = dict(identity=self.identity,reference_environment_sha256="c"*64,
                             execution_contract="d"*64,requirements={
                                 "numeric":{"status":"ACCEPTED","rationale":"Reviewed","evidence_sha256":["e"*64]},
                                 "performance":{"status":"NOT_APPLICABLE","rationale":"Synthetic fixture"},
                                 "gt":{"status":"NOT_APPLICABLE","rationale":"Synthetic fixture"}})
        self.data = {"schema":gate.SCHEMA,"candidates":{self.key:self.decision}}

    def evaluate(self):
        self.policy.write_bytes(a.canonical(self.data))
        return gate.evaluate(self.root,self.policy)

    def rejected(self):
        with self.assertRaises((ValueError,KeyError,TypeError)):
            self.evaluate()

    def test_valid(self):
        self.assertTrue(self.evaluate()["fresh_basic_required"])

    def test_missing_candidate(self):
        self.data["candidates"]={}
        self.rejected()

    def test_unknown_applicability(self):
        del self.decision["requirements"]["gt"]
        self.rejected()

    def test_failed_certification(self):
        self.decision["requirements"]["numeric"]["status"]="FAILED"
        self.rejected()

    def test_missing_evidence(self):
        self.decision["requirements"]["numeric"]["evidence_sha256"]=[]
        self.rejected()

    def test_missing_rationale(self):
        self.decision["requirements"]["gt"]["rationale"]=""
        self.rejected()

    def test_changed_environment(self):
        self.decision["reference_environment_sha256"]="0"*64
        self.rejected()

    def test_changed_executor(self):
        self.decision["execution_contract"]="0"*64
        self.rejected()


if __name__ == "__main__":
    unittest.main(verbosity=2)
