# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent synthetic protocol checks, with disposable SSH keys."""
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import attestation as a


class AttestationChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.root = self.base / "candidate"
        self.root.mkdir()
        for name in ("moeabench/core.py", "moeabench/resources/certified_environment.json", "tests/test_example.py", "scripts/check_numerical_reference_runtime.py",
                     "pyproject.toml", "test.py", "tests/runner/Containerfile",
                     "tests/runner/requirements-hashed.lock", "tests/runner/inside.sh",
                     "tests/runner/run.sh", "tests/runner/report.py", "tests/runner/snapshot.py", "tests/runner/attestation.py", "tests/runner/reference_receipt.py"):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("synthetic input\n")
        self.git("init", "-q")
        self.git("add", ".")
        self.git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "synthetic")
        self.source = self.git("rev-parse", "HEAD").strip()
        self.artifacts = self.base / "artifacts"
        self.artifacts.mkdir()
        self.image = "a" * 64
        def batch(name, count):
            return dict(suite=name, status="PASS", passed=count, total=count,
                        failed=0, errors=0, skipped=0, warnings=0, duration="1s")
        self.report = dict(kind="operational-test-result", exit_code=0,
                           source=self.source, image="sha256:"+self.image,
                           batches=[batch("UNIT",2), batch("INTEGRATION (BASIC)",1),
                                    batch("STABILITY (BASIC)",1), batch("TOTAL",4)])
        self.write_artifacts()
        self.key = self.base / "key"
        self.other = self.base / "other"
        for key in (self.key, self.other):
            subprocess.run(["ssh-keygen","-q","-t","ed25519","-N","","-f",str(key)],check=True)
        self.policy = self.base / "policy.json"
        self.policy_data = dict(schema=a.NAMESPACE, approved_images=[self.image],
            approved_contracts=[a.execution_contract(self.root)],
            approved_inventory={a.digest(a.canonical(a.identity(self.root))): {b["suite"]: {"count":b["passed"],"sha256":a.digest(b["suite"].encode())} for b in self.report["batches"][:-1]}},
            principal="test-issuer", allowed_signers=["test-issuer "+self.key.with_suffix(".pub").read_text().strip()],
            not_before="2000-01-01T00:00:00+00:00")
        self.write_policy()
        self.evidence = self.base/"attestation.json"
        self.signature = self.base/"attestation.json.sig"
        self.record = a.claim(self.root,self.artifacts,"basic")
        self.sign(self.key)

    def git(self,*args):
        return subprocess.check_output(["git","-C",str(self.root),*args],text=True)

    def write_artifacts(self):
        data = a.canonical(self.report)
        (self.artifacts/"results.json").write_bytes(data)
        entries = {"results.json":dict(bytes=len(data),sha256=a.digest(data))}
        for old in self.artifacts.glob("receipt-*.json"):
            old.unlink()
        for batch in self.report["batches"][:-1]:
            suite = batch["suite"]
            scope = a.RECEIPT_SCOPES[suite]
            receipt = dict(schema="moeabench-pytest-receipt-v1", scope=scope,
                           marker=a.MARKERS[scope], complete=True, exit_code=0,
                           selected=batch["passed"], passed=batch["passed"],
                           inventory_sha256=a.digest(suite.encode()))
            name = f"receipt-{scope}.json"
            raw = a.canonical(receipt)
            (self.artifacts/name).write_bytes(raw)
            entries[name] = dict(bytes=len(raw),sha256=a.digest(raw))
        (self.artifacts/"manifest.json").write_bytes(a.canonical(entries))

    def write_policy(self):
        self.policy.write_bytes(a.canonical(self.policy_data))

    def sign(self,key):
        self.signature.unlink(missing_ok=True)
        self.evidence.write_bytes(a.canonical(self.record))
        subprocess.run(["ssh-keygen","-Y","sign","-f",str(key),"-n",a.NAMESPACE,str(self.evidence)],check=True,capture_output=True)

    def verify(self,scope="basic"):
        return a.verify(self.root,self.artifacts,self.evidence,self.signature,self.policy,scope)

    def reject(self,scope="basic"):
        with self.assertRaises((ValueError,KeyError,TypeError,subprocess.CalledProcessError)):
            self.verify(scope)

    def test_valid_and_relocated(self):
        self.verify()
        copy_root=self.base/"relocated"
        shutil.copytree(self.root,copy_root,ignore=shutil.ignore_patterns(".git"))
        self.root=copy_root
        self.verify()

    def test_documentation_change(self):
        (self.root/"README.md").write_text("documentation only")
        self.verify()

    def test_reference_environment_change(self):
        (self.root/"moeabench/resources/certified_environment.json").write_text("changed")
        self.reject()

    def test_source_change(self):
        (self.root/"moeabench/core.py").write_text("changed")
        self.reject()

    def test_test_change(self):
        (self.root/"tests/test_example.py").write_text("changed")
        self.reject()

    def test_runner_change(self):
        (self.root/"tests/runner/inside.sh").write_text("changed")
        self.reject()

    def test_unapproved_contract(self):
        self.policy_data["approved_contracts"]=[]
        self.write_policy()
        self.reject()

    def test_unknown_inventory(self):
        self.policy_data["approved_inventory"]={}
        self.write_policy()
        self.reject()

    def test_reduced_count(self):
        self.report["batches"][0].update(passed=1,total=1)
        self.report["batches"][-1].update(passed=3,total=3)
        self.write_artifacts()
        self.record["batches"]=self.report["batches"]
        self.record["artifact_manifest_sha256"]=a.manifest(self.artifacts)
        self.sign(self.key)
        self.reject()

    def test_unapproved_image(self):
        self.policy_data["approved_images"]=[]
        self.write_policy()
        self.reject()

    def test_revocation(self):
        self.policy_data["not_before"]="2099-01-01T00:00:00+00:00"
        self.write_policy()
        self.reject()

    def test_untrusted_signer(self):
        self.sign(self.other)
        self.reject()

    def test_tampered_signature_payload(self):
        self.record["issued_at"]="2001-01-01T00:00:00+00:00"
        self.evidence.write_bytes(a.canonical(self.record))
        self.reject()

    def test_tampered_artifact(self):
        (self.artifacts/"results.json").write_bytes(b"{}")
        self.reject()

    def test_scope_mismatch(self):
        self.reject("unit")

    def test_missing_suite_even_with_valid_signature(self):
        self.report["batches"].pop(1)
        self.write_artifacts()
        self.record["batches"]=self.report["batches"]
        self.record["artifact_manifest_sha256"]=a.manifest(self.artifacts)
        self.sign(self.key)
        self.reject()

    def test_skipped_test_even_with_valid_signature(self):
        self.report["batches"][0]["skipped"]=1
        self.write_artifacts()
        self.record["batches"]=self.report["batches"]
        self.record["artifact_manifest_sha256"]=a.manifest(self.artifacts)
        self.sign(self.key)
        self.reject()

    def test_nonzero_exit_even_with_valid_signature(self):
        self.report["exit_code"]=1
        self.write_artifacts()
        self.record["artifact_manifest_sha256"]=a.manifest(self.artifacts)
        self.sign(self.key)
        self.reject()


if __name__ == "__main__":
    unittest.main(verbosity=2)
