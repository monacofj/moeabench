# SPDX-License-Identifier: GPL-3.0-or-later
"""Infrastructure smoke checks, independent of historical regression tests."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

scheduler = Path(__file__).with_name("schedule.py").resolve()
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    def run(out, jobs, ok=True):
        p = subprocess.run([sys.executable, str(scheduler), "--plan", "pilot",
                            "--output", str(out), "--identity", "pilot-test",
                            "--jobs", str(jobs)], text=True, capture_output=True)
        print(p.stdout, p.stderr, flush=True)
        assert (p.returncode == 0) == ok, p.returncode
        return p.stdout
    a, b = root / "serial", root / "parallel"
    run(a, 1)
    run(b, 4)
    for i in range(4):
        name = f"pilot-{i}"
        assert (a/name/"result.txt").read_bytes() == (b/name/"result.txt").read_bytes() == str(i*i).encode()
        assert json.loads((a/name/"complete.json").read_text()) == json.loads((b/name/"complete.json").read_text())
    assert run(b, 2).count("verified checkpoint reused") == 4
    (b/"pilot-1"/"complete.json").unlink()
    assert run(b, 2).count("verified checkpoint reused") == 3
    assert len(list((b/"attempts").glob("pilot-1-*"))) == 1
    (b/"pilot-0"/"result.txt").write_text("corrupted")
    assert "checkpoint mismatch" in run(b, 2, ok=False)
print("Scheduler smoke checks passed")
