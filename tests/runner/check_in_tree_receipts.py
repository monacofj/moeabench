# SPDX-License-Identifier: GPL-3.0-or-later
"""Additive qualification of the new receipt transport."""
import shutil
import unittest
from unittest.mock import patch

import attestation as a
import check_routine_ci
import export_receipt
import routine_ci as c


class InTreeChecks(check_routine_ci.RoutineChecks):
    def setUp(self):
        super().setUp()
        # The inherited fixture installs its trust policy after its initial
        # commit. The real verifier reads only the committed trust policy.
        self.fixture.git("add", "tests/runner/trust-policy.candidate.json")
        self.fixture.git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                         "commit", "-qm", "committed trust policy")

    def test_ignored_local_file_does_not_change_export_identity(self):
        (self.root / ".git/info/exclude").write_text("moeabench/local.json\n")
        (self.root / "moeabench/local.json").write_text("{}")
        self.assertNotEqual(a.identity(self.root), self.fixture.record["identity"])
        self.assertEqual(self.fixture.git("status", "--porcelain"), "")
        slot = export_receipt.export(self.root, self.folder)
        self.assertTrue((slot / "attestation.json.sig").is_file())

    def test_committed_source_change_rejects_old_receipt(self):
        (self.root / "moeabench/core.py").write_text("different committed source")
        self.fixture.git("add", "moeabench/core.py")
        self.fixture.git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                         "commit", "-qm", "changed source")
        with self.assertRaisesRegex(ValueError, "Changed scientific inputs"):
            export_receipt.export(self.root, self.folder)

    def test_local_receipt_precedes_hosted_lookup(self):
        slot = export_receipt.export(self.root, self.folder)
        with patch.object(c, "hosted", side_effect=AssertionError("local coverage is complete")):
            plan = c.plan(self.root, self.root, self.fixture.source, True)
        self.assertEqual(plan["execute"], [])
        self.assertEqual(plan["reuse"], {scope: "evidence/receipts/basic" for scope in c.SCOPES})
        (slot / "artifacts/results.json").write_text("{}")
        with patch.object(c, "hosted", return_value=iter((({"scope": "basic"}, "hosted fallback"),))):
            plan = c.plan(self.root, self.root, self.fixture.source, True)
        self.assertEqual(plan["reuse"], {scope: "hosted fallback" for scope in c.SCOPES})

    def test_export_and_reuse(self):
        before = a.identity(self.root)
        slot = export_receipt.export(self.root, self.folder)
        self.assertEqual(slot, self.root / "evidence/receipts/basic")
        self.assertEqual(a.identity(self.root), before)
        with patch.object(c, "hosted", return_value=iter(())):
            plan = c.plan(self.root, self.root, self.fixture.source, True)
            self.assertEqual(plan["execute"], [])
            self.assertEqual(set(plan["reuse"]), set(c.SCOPES))
            self.assertEqual(c.plan(self.root, self.root, self.fixture.source, False)["execute"], list(c.SCOPES))
            (slot / "artifacts/results.json").write_text("{}")
            self.assertEqual(c.plan(self.root, self.root, self.fixture.source, True)["execute"], list(c.SCOPES))
            export_receipt.export(self.root, self.folder)
            self.assertEqual(c.plan(self.root, self.root, self.fixture.source, True)["execute"], [])
            (self.root / "moeabench/core.py").write_text("changed")
            self.assertEqual(c.plan(self.root, self.root, self.fixture.source, True)["execute"], list(c.SCOPES))

    def test_wrong_slot_and_symlink(self):
        slot = export_receipt.export(self.root, self.folder)
        slot.rename(slot.parent / "unit")
        with patch.object(c, "hosted", return_value=iter(())):
            self.assertEqual(c.plan(self.root, self.root, self.fixture.source, True)["execute"], list(c.SCOPES))
            slot.symlink_to(slot.parent / "unit", target_is_directory=True)
            self.assertEqual(c.plan(self.root, self.root, self.fixture.source, True)["execute"], list(c.SCOPES))


if __name__ == "__main__":
    unittest.main(verbosity=2)
