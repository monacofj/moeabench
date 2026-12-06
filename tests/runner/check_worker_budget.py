# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent qualification of the adaptive worker policy."""
from worker_budget import worker_budget, GIB

for cpu, expected in [(1,1),(2,1),(4,2),(8,4),(12,6),(16,8),(32,16)]:
    assert worker_budget("auto", 100, affinity=cpu) == expected
assert worker_budget("auto", 100, affinity=16, quota="400000 100000") == 2
assert worker_budget("auto", 100, affinity=16, quota="50000 100000") == 1
assert worker_budget("auto", 100, affinity=16, available=5*GIB) == 2
assert worker_budget("auto", 3, affinity=16) == 3
assert worker_budget("8", 100, affinity=4) == 4
assert worker_budget("1", 100, affinity=16) == 1
print("Adaptive worker allocation: all checks passed")
