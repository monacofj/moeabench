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
