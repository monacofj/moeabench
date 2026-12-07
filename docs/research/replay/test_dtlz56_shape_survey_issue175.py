# SPDX-License-Identifier: GPL-3.0-or-later
from fractions import Fraction as F
from scripts.audit.dtlz56_shape_survey import patterns
from scripts.audit.dtlz56_implicit_radial_cover import classify_implicit


def test_terminal_reflection_representatives():
    for m in range(4,8):
        rows=list(patterns(m))
        assert len(rows)==2*3**(m-3)
        assert len(set(rows))==len(rows)


def test_terminal_reflection_membership():
    for problem in ("DTLZ5","DTLZ6"):
        for m in (4,5,6):
            kw=dict(problem=problem,m=m,k=1,depth=4,root_bits=32,pi_terms=8)
            for prefix in ((F(1),)*(m-3),(F(0),)+(F(1),)*(m-4)):
                for outer in (F(0),F(1,2)):
                    a=classify_implicit((outer,*prefix,F(0),F(1)),**kw)
                    b=classify_implicit((outer,*prefix,F(1),F(1)),**kw)
                    assert {a["conclusion"],b["conclusion"]}!={"dominated","globally_pf"}
