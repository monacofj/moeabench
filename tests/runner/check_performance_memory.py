# SPDX-License-Identifier: GPL-3.0-or-later
"""Standalone deterministic policy checks; no workloads or host memory pressure."""
import unittest
from performance_memory import GIB, host_budget, worker_request

class PerformanceMemoryTests(unittest.TestCase):
    def test_host_budget(self):
        self.assertEqual(host_budget(6*GIB, 2*GIB), 4*GIB)
        self.assertEqual(host_budget(6*GIB, 0), 4*GIB)
        self.assertEqual(host_budget(8*GIB, 3*GIB), 5*GIB)
        with self.assertRaises(ValueError):
            host_budget(4*GIB, 2*GIB)

    def test_worker_budget(self):
        self.assertEqual(worker_request("auto", 4*GIB, 2*GIB), "1")
        self.assertEqual(worker_request("8", 6*GIB, 2*GIB), "2")
        self.assertEqual(worker_request("1", 8*GIB, 2*GIB), "1")
        with self.assertRaises(ValueError):
            worker_request("auto", 2*GIB, 2*GIB)

if __name__ == "__main__":
    unittest.main()
