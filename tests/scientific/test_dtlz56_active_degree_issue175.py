# SPDX-License-Identifier: GPL-3.0-or-later
from itertools import product
from fractions import Fraction as F
from scripts.audit.dtlz56_active_degree import max_active_degree
from scripts.audit.dtlz56_general_interval_cover import expanded_constraints


def test_symbolic_degree_against_expanded_active_polynomials():
    beta = F(1,4)
    w = 1/beta
    for q in range(1,6):
        for positions in product((F(0),F(1,2),F(1)), repeat=q):
            residual = F(1)
            caps = []
            for x in positions:
                a = residual*(beta+x*(1-2*beta))
                caps.append(a)
                residual -= a
            inner = (residual,*reversed(caps))
            degrees = []
            for p, terms, b in expanded_constraints((*inner,F(0))):
                coefficients = [(a,p-e) for a,e in terms]+[(b,p)]
                if sum(a*w**e for a,e in coefficients) == 1:
                    degrees.append(max(e for a,e in coefficients if a))
            assert max_active_degree(positions) == max(degrees)
