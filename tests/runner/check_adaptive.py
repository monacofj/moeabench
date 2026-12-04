# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent scheduler diagnostics; signature verification tested separately."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import adaptive


class PlannerChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.evidence = self.root / "evidence"
        self.evidence.mkdir()
        self.policy = self.root / "policy.json"

    def plan(self, mode, accepted=()):
        def verify(root, artifacts, record, signature, policy, scope):
            if (artifacts.parent.name, scope) not in accepted:
                raise ValueError("Synthetic rejection")
        with patch("adaptive.attestation.verify", side_effect=verify):
            return adaptive.plan(self.root, self.evidence, self.policy, mode)

    def test_empty(self):
        self.assertEqual(self.plan("adaptive")["execute"], list(adaptive.ORDINARY))

    def test_partial(self):
        (self.evidence / "one").mkdir()
        result = self.plan("adaptive", [("one", "unit")])
        self.assertEqual(result["execute"], ["integration", "numeric"])
        self.assertEqual(result["reuse"], ["unit"])

    def test_basic_covers_all(self):
        (self.evidence / "one").mkdir()
        result = self.plan("adaptive", [("one", "basic")])
        self.assertEqual(result["execute"], [])
        self.assertEqual(result["reuse"], list(adaptive.ORDINARY))

    def test_rejected_evidence(self):
        (self.evidence / "one").mkdir()
        self.assertEqual(self.plan("adaptive")["execute"], list(adaptive.ORDINARY))

    def test_full_and_merge_never_reuse(self):
        (self.evidence / "one").mkdir()
        for mode in ("full", "merge"):
            result = self.plan(mode, [("one", "basic")])
            self.assertEqual(result["execute"], ["basic"])
            self.assertEqual(result["reuse"], [])
            self.assertEqual(result["certification_gate_required"], mode == "merge")

    def test_symlink_not_considered(self):
        (self.evidence / "one").symlink_to(self.root, target_is_directory=True)
        self.assertEqual(self.plan("adaptive", [("one", "basic")])["execute"], list(adaptive.ORDINARY))


if __name__ == "__main__":
    unittest.main(verbosity=2)
