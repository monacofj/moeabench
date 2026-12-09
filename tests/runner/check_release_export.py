# SPDX-License-Identifier: GPL-3.0-or-later
"""Synthetic transport checks; no scientific or distribution workload."""
import json
from pathlib import Path
import tempfile
import unittest

from export_release_evidence import snapshot, install, locate
from export_certification import digest

class ExportChecks(unittest.TestCase):
    def test_snapshot_and_conflicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sha, image = "a"*40, "b"*64
            run = root / ("qualify-release-" + sha[:12] + "-fixture")
            attempt = run / "attempt-test"
            a = attempt / "artifacts"
            a.mkdir(parents=True)
            for name, data in {"source-sha.txt": sha, "image-id.txt": image, "exit-code.txt": "0"}.items():
                (attempt / name).write_text(data)
            records = {"report.md": b"report", "execution.log": b"log",
                       "results.json": json.dumps({"source": sha, "image": image, "exit_code": 0}).encode()}
            for name, data in records.items():
                (a / name).write_bytes(data)
            (a / "manifest.json").write_text(json.dumps({name: {"bytes": len(data), "sha256": digest(data)}
                                                         for name, data in records.items()}))
            self.assertEqual(locate(root, "qualify-release", "test"), attempt)
            _, files, _ = snapshot(attempt, "qualify-release")
            dest = root / "evidence"
            install(dest, [("qualify-release", files)])
            install(dest, [("qualify-release", files)])
            with self.assertRaises(ValueError):
                install(dest, [("new", files), ("qualify-release", dict(files, **{"exit-code.txt": b"1"}))])
            self.assertFalse((dest / "new").exists())
            (a / "execution.log").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                snapshot(attempt, "qualify-release")
            (a / "execution.log").write_bytes(b"log")
            (attempt / "exit-code.txt").write_text("1")
            with self.assertRaises(ValueError):
                snapshot(attempt, "qualify-release")

if __name__ == "__main__":
    unittest.main()
