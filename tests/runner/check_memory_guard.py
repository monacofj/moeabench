# SPDX-License-Identifier: GPL-3.0-or-later
"""Synthetic qualification without allocating memory or inducing host pressure."""
from concurrent.futures import ThreadPoolExecutor
import sys
import time
from unittest.mock import patch
import memory_guard as guard

def main():
    assert guard.floor_bytes("2G") == 2 * 1024**3
    assert guard.floor_bytes("0") == 0
    for invalid in ("-1", "2GB", "auto"):
        try:
            guard.floor_bytes(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(invalid)
    readings = iter([1, 1, 4, 4, 4, 4, 4, 4])
    calls = []
    def sample():
        value = next(readings, 4)
        calls.append(value)
        return value
    with ThreadPoolExecutor(max_workers=2) as pool:
        def submit(p, item):
            assert calls[-1] >= 2
            return p.submit(lambda: item)
        results = [f.result() for batch in guard.admission_batches(
            pool, [1, 2, 3], submit, 2, floor=2, sample=sample)
            for f, item in batch]
    assert sorted(results) == [1, 2, 3]
    assert calls[:2] == [1, 1]
    with patch.object(guard, "effective_available_bytes", return_value=100):
        assert guard.supervise(20, [sys.executable, "-c", "raise SystemExit(7)"]) == 7
    with patch.object(guard, "effective_available_bytes", return_value=0):
        start = time.monotonic()
        assert guard.supervise(20, [sys.executable, "-c", "import time; time.sleep(30)"]) == 75
        assert time.monotonic() - start < 10
    print("Memory admission and emergency abort: PASS")

if __name__ == "__main__":
    main()
