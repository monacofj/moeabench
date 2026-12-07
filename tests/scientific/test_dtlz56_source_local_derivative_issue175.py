# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent expanded-polynomial oracle for the source-local derivative."""
from fractions import Fraction as F
from random import Random

from scripts.audit.dtlz56_general_interval_cover import expanded_constraints
from scripts.audit.dtlz56_source_local_derivative import (
    active_derivative_bound, source_local_certificate,
)


def test_derivative_against_exact_expanded_polynomials():
    rng = Random(17501)
    for m in range(3, 11):
        for _ in range(24):
            beta = F(1, rng.randrange(3, 10))
            w, dw = 1/beta, F(rng.randrange(1, 20), 7)
            residual = total = F(rng.randrange(1, 100))
            caps, positions = [], []
            for _ in range(m-2):
                x = F(rng.randrange(3), 2)
                s = beta + x*(1-2*beta)
                caps.append(residual*s)
                residual *= 1-s
                positions.append(x)
            inner = (residual, *reversed(caps))
            active = []
            for p, terms, b in expanded_constraints((*inner, F(0))):
                coefficients = [(a,p-e) for a,e in terms]+[(b,p)]
                value = sum(a*w**e for a,e in coefficients)
                if value == total:
                    active.append(sum(a*e*w**(e-1)*dw
                                      for a,e in coefficients if e))
            assert active
            assert active_derivative_bound(inner, positions, w, dw) == max(active)


def test_source_local_known_cases():
    for problem, zero in (("DTLZ5", F(1,2)), ("DTLZ6", F(0))):
        for m in (3,4,5,6):
            kwargs = dict(problem=problem,m=m,k=1,root_bits=48,pi_terms=12)
            inner = (F(1,2),)*(m-2)
            assert source_local_certificate((F(0),*inner,zero), **kwargs)["conclusion"] == "not_applicable"
            result = source_local_certificate((F(0),*inner,F(1)), **kwargs)
            assert result["conclusion"] == "dominated"
            assert result["derivative_bounds"] == (0,0)
            assert source_local_certificate((F(1),*inner,F(1)), **kwargs)["conclusion"] == "dominated"
