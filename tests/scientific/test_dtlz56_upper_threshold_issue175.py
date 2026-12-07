# SPDX-License-Identifier: GPL-3.0-or-later
from fractions import Fraction as F
from scripts.audit.dtlz56_upper_threshold import (
    upper_prefix_threshold, classify_outer_coordinate,
)
from scripts.audit.dtlz56_upper_prefix import classify_upper_prefix


def test_reusable_threshold_against_direct_classification():
    for problem in ("DTLZ5","DTLZ6"):
        for m in (4,5,6):
            kwargs=dict(problem=problem,m=m,k=1,root_bits=40,pi_terms=12,
                        switch_steps=20)
            for terminal in (F(0),F(1,4),F(1,2),F(1)):
                fixed=(F(1),)*(m-3)+(terminal,F(1))
                threshold=upper_prefix_threshold(fixed,**kwargs)
                for x in (F(0),F(1,4),F(1,2),F(3,4),F(1)):
                    result=classify_outer_coordinate(x,threshold)
                    direct=classify_upper_prefix((x,*fixed),**kwargs)["conclusion"]
                    assert {result,direct}!={"globally_pf","dominated"}
                    if terminal in (0,1) and x==0:
                        assert result=="globally_pf"
                    if x==1 and threshold["status"]!="unverified":
                        assert result=="dominated"


def test_unit_curve():
    result=upper_prefix_threshold((F(1),F(1,2),F(1,2)),
                                  problem="DTLZ5",m=4,k=1)
    assert classify_outer_coordinate(F(1),result)=="globally_pf"
