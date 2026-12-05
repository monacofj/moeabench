# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent smoke check of operational diagnostic collection."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

snapshot = Path(__file__).with_name("snapshot.py")
with tempfile.TemporaryDirectory() as tmp:
    run = Path(tmp)
    for code in (0, 1, 125):
        attempt = run / str(code)
        attempt.mkdir()
        (attempt / "source-sha.txt").write_text("a" * 40)
        (attempt / "exit-code.txt").write_text(str(code))
        if code != 125:
            (attempt / "image-id.txt").write_text("sha256:" + "b" * 64)
            status = "PASSED" if code == 0 else "FAILED"
            (attempt / "test.log").write_text(
                f"tests/unit/test_example.py::test_case[PRIVATE] \x1b[31m{status}\x1b[0m [100%]\n"
                "unrecognized private diagnostic PRIVATE\n"
                + ("UNIT PASS 1/1 0 0 0 1 0.25s\n" if code == 0 else
                   "UNIT FAIL 0/1 1 0 0 1 0.25s\n"))
        subprocess.run([sys.executable, str(snapshot), str(run), str(attempt)], check=True)
        out = attempt / "artifacts"
        manifest = json.loads((out / "manifest.json").read_text())
        assert set(manifest) == {"report.md", "results.json", "execution.log"}
        for name, entry in manifest.items():
            raw = (out / name).read_bytes()
            assert b"PRIVATE" not in raw
            assert entry == {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        result = json.loads((out / "results.json").read_text())
        assert result["exit_code"] == code and result["certification"] is False
        if code == 125:
            assert result["image"] is None and result["cases"] == []
        else:
            assert result["cases"] == [{"test": "tests/unit/test_example.py::test_case", "status": status}]
            assert result["batches"][0]["warnings"] == 1
            assert result["batches"][0]["failed"] == code
print("Operational reports: success, failure, build failure, filtering and hashes passed.")
