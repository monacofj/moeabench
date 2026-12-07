# SPDX-License-Identifier: GPL-3.0-or-later
from fractions import Fraction as F
from random import Random

from scripts.audit.dtlz56_implicit_radial_cover import capacity_path, classify_implicit
from scripts.audit.dtlz56_upper_prefix import classify_upper_prefix


def test_upper_prefix_factorization_against_full_recurrence():
    rng=Random(17502)
    for d in range(1,9):
        for _ in range(25):
            ws=F(rng.randrange(3,12))
            w=F(2)+(ws-2)*F(rng.randrange(11),10)
            h=1/ws+(F(1,2)-1/ws)*F(rng.randrange(11),10)
            caps=[h,1-h]
            for _ in range(d-1):
                caps.append(sum(caps)*(ws-1))
            expected=w**(d-1)*min(F(1),w*h)
            assert capacity_path(caps,w)[0]==expected


def test_upper_prefix_classification_no_contradictions():
    for problem in ("DTLZ5","DTLZ6"):
        for m in (4,5,6):
            kwargs=dict(problem=problem,m=m,k=1,root_bits=32,pi_terms=8)
            for terminal in (F(0),F(1,4),F(1,2),F(1)):
                for outer in (F(0),F(3,4)):
                    x=(outer,)+(F(1),)*(m-3)+(terminal,F(1))
                    direct=classify_upper_prefix(x,switch_steps=12,**kwargs)
                    implicit=classify_implicit(x,depth=4,**kwargs)
                    assert {direct["conclusion"],implicit["conclusion"]}!={"dominated","globally_pf"}
                    if terminal in (0,1) and outer==0:
                        assert direct["conclusion"]=="globally_pf"
                    if outer==F(3,4):
                        assert direct["conclusion"]=="dominated"
