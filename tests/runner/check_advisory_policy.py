# SPDX-License-Identifier: GPL-3.0-or-later
from unittest.mock import patch
from worker_budget import effective_workers, GIB
from performance_report import recommend
with patch("worker_budget.os.sched_getaffinity", return_value=set(range(16))):
    assert effective_workers("auto", 64, dict(memory_limit_bytes=None,memory_bytes=None,cpu_quota="max 100000")) == 8
    assert effective_workers("12", 64, dict(memory_limit_bytes=None,memory_bytes=None,cpu_quota="max 100000")) == 12
    assert effective_workers("auto", 64, dict(memory_limit_bytes=5*GIB,memory_bytes=0,cpu_quota="max 100000")) == 2
b=dict(workers=8,capacity=16)
t=dict(samples=10,elapsed_seconds=10,pressure_stall_us=dict(memory_some=0,io_some=0),utilization_pct=dict(cpu=dict(max=50)),memory_available_min_bytes=8*GIB)
assert "JOBS=12" in recommend(t,b)
t["pressure_stall_us"]["memory_some"]=600000
assert "JOBS=6" in recommend(t,b)
assert "Insufficient" in recommend(dict(samples=0),b)
print("Advisory worker policy checks passed")
