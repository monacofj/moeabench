# SPDX-License-Identifier: GPL-3.0-or-later
"""Source-bound regression of the research counterexample (not a GT baseline)."""
from fractions import Fraction as F
from scripts.audit.dtlz56_source_local_derivative import source_local_certificate
from scripts.audit.dtlz56_implicit_radial_cover import classify_implicit, replay_implicit

SOURCE_HEX = (
    "0x1.2550cbaa24e52p-1", "0x1.0000000000000p+0",
    "0x1.0000000000000p+0", "0x1.ffffe7a2481dap-1",
    "0x0.0p+0", "0x1.5bf38fbd8499bp-1",
)


def test_archived_m6_counterexample():
    decision = tuple(F.from_float(float.fromhex(v)) for v in SOURCE_HEX)
    kwargs = dict(problem="DTLZ5", m=6, k=1, root_bits=48, pi_terms=12)
    local = source_local_certificate(decision, **kwargs)
    assert local["conclusion"] == "dominated"
    lo, hi = local["derivative_bounds"]
    assert F(76,100) < lo <= hi < F(77,100)
    record = classify_implicit(decision, depth=4, **kwargs)
    assert record["conclusion"] == "dominated"
    assert replay_implicit(decision, record, depth=4, **kwargs)


def test_degree_obstruction_on_noninterior_shapes():
    for problem in ("DTLZ5", "DTLZ6"):
        for inner in ((0,0,0),(0,F(1,2),0),(1,F(1,2),F(1,2))):
            decision = (F(0),*inner,F(1))
            kwargs = dict(problem=problem,m=5,k=1,depth=4,root_bits=32,pi_terms=8)
            record = classify_implicit(decision, **kwargs)
            assert record["conclusion"] == "dominated"
            assert record["basis"] == "active_degree_obstruction"
            assert source_local_certificate(decision,problem=problem,m=5,k=1,
                                            root_bits=32,pi_terms=8)["conclusion"] == "dominated"
