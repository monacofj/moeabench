# SPDX-License-Identifier: GPL-3.0-or-later
from fractions import Fraction as F

from scripts.audit.dtlz56_outer_bracket import (
    bracket_outer_angle, certified_outer_decision,
)
from scripts.audit.dtlz56_implicit_radial_cover import classify_implicit


def test_unit_curve_and_empty_inner_shape():
    for problem, zero in (("DTLZ5", F(1,2)), ("DTLZ6", F(0))):
        kwargs = dict(problem=problem,m=5,k=1,depth=4,root_bits=32,pi_terms=8)
        inner = (F(1,2),)*3
        curve = bracket_outer_angle((*inner,zero), steps=3, **kwargs)
        assert curve["status"] == "unit_curve"
        assert certified_outer_decision(curve,F(3,4))[0] == F(3,4)
        empty = bracket_outer_angle((*inner,F(1)), steps=3, **kwargs)
        assert empty["status"] == "empty"


def test_m4_proved_interval_and_dominated_endpoint():
    kwargs = dict(problem="DTLZ5",m=4,k=1,depth=8,root_bits=48,pi_terms=12)
    bracket = bracket_outer_angle((F(1),F(0),F(1)),steps=4,**kwargs)
    assert bracket["status"] == "bracketed"
    assert bracket["pf_lower"] < bracket["dominated_upper"]
    assert classify_implicit(certified_outer_decision(bracket,F(1,2)),**kwargs)["conclusion"] == "globally_pf"
    assert classify_implicit((bracket["dominated_upper"],*bracket["fixed"]),**kwargs)["conclusion"] == "dominated"
