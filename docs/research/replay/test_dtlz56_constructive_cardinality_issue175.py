# SPDX-License-Identifier: GPL-3.0-or-later
from fractions import Fraction as F
from moeabench.mops import DTLZ5
from scripts.audit.dtlz56_constructive_cardinality import compare_cardinalities
from scripts.audit.dtlz56_constructive_pool import constructive_pool
from scripts.audit.dtlz56_constructive_coverage import challenge_set


def test_nested_cardinality_comparison():
    pool=constructive_pool(problem="DTLZ5",m=5,k=1,shape_budget=1)
    challenge=challenge_set(problem="DTLZ5",m=5,k=1,budget=2)
    result=compare_cardinalities(pool,challenge,DTLZ5(M=5,K=1),sizes=(2,4))
    assert result[0]["selected"]==result[1]["selected"][:2]
    assert result[1]["held_out"]["all"]["max"]<=result[0]["held_out"]["all"]["max"]
