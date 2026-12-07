# SPDX-License-Identifier: GPL-3.0-or-later
from fractions import Fraction as F
from scripts.audit.dtlz56_outer_scale import OuterScaleVerifier
from scripts.audit.dtlz56_implicit_radial_cover import classify_implicit


def test_general_scale_at_exact_trigonometric_values():
    for problem in ("DTLZ5","DTLZ6"):
        for m in (4,5,6):
            kw=dict(problem=problem,m=m,k=1,root_bits=32,pi_terms=8)
            for inner in ((F(1),)*(m-2),
                          (F(0),)+(F(1),)*(m-3),
                          (F(1,2),)*(m-2)):
                fixed=(*inner,F(1))
                verifier=OuterScaleVerifier(fixed,**kw)
                for x,z in ((F(0),F(1)),(F(1,2),F(1,2)),(F(1),F(0))):
                    c=verifier.classify(z,depth=4)["conclusion"]
                    d=classify_implicit((x,*fixed),depth=4,**kw)["conclusion"]
                    assert {c,d}!={"globally_pf","dominated"}
                    if x==1:
                        assert c=="dominated"
                bracket=verifier.bracket(steps=4,depth=4)
                if bracket["status"]=="bracketed":
                    lo,hi=bracket["threshold"]
                    assert lo<hi
                    assert verifier.classify(lo,depth=4)["conclusion"]=="dominated"
                    assert verifier.classify(hi,depth=4)["conclusion"]=="globally_pf"


def test_unit_scale_all_pf():
    v=OuterScaleVerifier((1,0,F(1,2)),problem="DTLZ5",m=4,k=1)
    assert v.classify(0)["conclusion"]=="globally_pf"
    assert v.bracket()["status"]=="unit_curve"
