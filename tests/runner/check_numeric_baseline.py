# SPDX-License-Identifier: GPL-3.0-or-later
"""Run directly with Python. No scientific execution or live state."""
import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numeric_baseline as nb


class Lifecycle(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = nb.Store(self.root / "store")
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()
        with redirect_stdout(io.StringIO()):
            self.key = self.store.create(nb.ROOT)

    def test_certificate(self):
        tree = ast.parse((nb.ROOT / "scripts/certification.py").read_text())
        names = next(ast.literal_eval(node.value) for node in tree.body
                     if isinstance(node, ast.Assign)
                     and getattr(node.targets[0], "id", "") == "_NUMERICAL_FILES")
        self.assertEqual(names, nb.FILES)
        cert = nb.ROOT / "evidence/release/1.0.0/certify-numeric-current/artifacts/numeric-certificate.json"
        expected = json.loads(cert.read_bytes())["numerical_fixtures_sha256"]
        self.assertEqual(nb.hashes(self.store.load(self.key)), expected)
        self.assertEqual(self.key, nb.digest(nb.encode(expected)))
        self.assertEqual(self.key, self.store.create(nb.ROOT, self.key))
        self.assertFalse((self.store.path / "current.json").exists())

    def test_review_and_selection(self):
        with self.assertRaises(ValueError):
            self.store.select(self.key)
        with self.assertRaises(ValueError):
            nb.check_official(self.store, self.key, nb.ROOT)
        self.store.approve(self.key, "independent review fixture")
        with self.assertRaises(FileExistsError):
            self.store.approve(self.key, "other")
        self.assertFalse((self.store.path / "current.json").exists())
        self.store.select(self.key)
        nb.check_official(self.store, self.store.current(), nb.ROOT)

    def test_incremental(self):
        original = self.store.load(self.key)
        # Whitespace alone changes the recorded byte digest.
        change = original[nb.METRICS] + b" "
        (self.inputs / Path(nb.METRICS).name).write_bytes(change)
        child = self.store.create(nb.ROOT, self.key, self.inputs)
        self.assertNotEqual(child, self.key)
        self.assertEqual(len(list((self.store.path / "components").iterdir())), 5)
        self.assertEqual(self.store.load(self.key), original)
        self.store.file("manifests", self.key).unlink()
        self.assertEqual(self.store.load(child)[nb.METRICS], change)
        self.store.approve(child, "test only")
        with self.assertRaises(ValueError):
            nb.check_official(self.store, child, nb.ROOT)

    def test_manifest_tampering(self):
        self.store.approve(self.key, "review fixture")
        path = self.store.file("manifests", self.key)
        manifest = nb.parse(path.read_bytes())
        manifest["parent"] = self.key
        path.write_bytes(nb.encode(manifest))
        with self.assertRaises(ValueError):
            self.store.select(self.key)
        manifest["components"].pop(nb.FRONTS)
        path.write_bytes(nb.encode(manifest))
        with self.assertRaises(ValueError):
            self.store.load(self.key)

    def test_corruption(self):
        data = self.store.load(self.key)
        path = self.store.file("components", nb.digest(data[nb.FRONTS]))
        path.write_bytes(b"{}")
        with self.assertRaises(ValueError):
            self.store.load(self.key)
        path.unlink()
        with self.assertRaises(ValueError):
            self.store.load(self.key)

    def test_invalid_input(self):
        for value in (b"{}", b'{"a":1,"a":2}', b'{"a":NaN}'):
            (self.inputs / Path(nb.FRONTS).name).write_bytes(value)
            with self.assertRaises((KeyError, ValueError)):
                self.store.create(nb.ROOT, self.key, self.inputs)
        with self.assertRaises(ValueError):
            self.store.load("../invalid")

    def test_diagnostic(self):
        data = self.store.load(self.key)
        data[nb.FRONTS] += b" "
        def inspect(command, cwd, check):
            self.assertEqual(command[1:], ["test.py", "--numeric-stability", "--basic"])
            self.assertEqual((cwd / nb.FRONTS).read_bytes(), data[nb.FRONTS])
            self.assertNotEqual((nb.ROOT / nb.FRONTS).read_bytes(), data[nb.FRONTS])
            self.assertFalse((cwd / ".git").exists())
            self.assertTrue(check)
        with patch.object(nb.subprocess, "run", side_effect=inspect) as run:
            nb.diagnostic(nb.ROOT, data)
            run.assert_called_once()


if __name__ == "__main__":
    unittest.main()
