# SPDX-FileCopyrightText: 2026 Monaco F. J.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Outward rational scalar dominance oracle for original DTLZ5/6 M4 K1.

Inputs are exact squared objective caps, not a claim of source alignment.
A smaller feasible radius proves strict dominance conditional on candidate
feasibility. A closed interval exclusion never silently covers an open
endpoint. See docs/research/dtlz56_global_scalar_dominance.md.
"""
from fractions import Fraction
from .dtlz56_rational_interval import _pi_rational_bounds, _sine_lower_bound


def _exact(x):
    if type(x) not in (int, Fraction, str):
        raise ValueError("Require exact rational declarations")
    return Fraction(x)


def _capacity(y, q):
    a,b,c,d = y
    return d + min(a+b+c, a/q+c, b/q+c,
                   (a+b)/q, a/q**2, b/q**2, c/q)


def scalar_interval(caps_squared, *, lower, upper, problem,
                    pi_terms=12, sine_pairs=6):
    """Classify a closed competitor radius interval, or abstain.

    Feasibility at the lower endpoint is sufficient for a witness.
    Exclusion uses monotonic capacity in radius and lower radius squared.
    """
    y = tuple(map(_exact, caps_squared))
    lo,hi = _exact(lower),_exact(upper)
    if problem not in ("DTLZ5","DTLZ6"):
        raise ValueError("Unsupported problem")
    limit = Fraction(5,4) if problem=="DTLZ5" else Fraction(2)
    if len(y)!=4 or min(y)<0 or not 1<=lo<=hi<=limit:
        raise ValueError("Invalid caps or radius interval")
    if type(pi_terms) is not int or not 2<=pi_terms<=32 or type(sine_pairs) is not int or not 1<=sine_pairs<=16:
        raise ValueError("Invalid precision")
    p0,p1 = _pi_rational_bounds(pi_terms)
    def bounds(r):
        a,b = p0/(4*r),p1/(4*r)
        s0 = _sine_lower_bound(a,sine_pairs)
        # Alternating Taylor upper: sin(b) <= b-b^3/6+b^5/120.
        s1 = b-b**3/6+b**5/120
        return s0*s0,min(Fraction(1,2),s1*s1)
    qlo,_ = bounds(hi)
    _,qhi = bounds(lo)
    if lo==1:
        qhi=Fraction(1,2)
    upper_capacity = _capacity(y,qlo)
    lower_capacity = _capacity(y,qhi)
    if upper_capacity < lo**2:
        status="excluded"
    elif lower_capacity >= lo**2 and lo**2 < sum(y):
        status="strict_dominator_radius"
    else:
        status="unverified"
    return {"status":status,"lower":str(lo),"upper":str(hi),
            "caps_squared":[str(v) for v in y],"problem":problem,
            "pi_terms":pi_terms,"sine_pairs":sine_pairs,
            "scientific_certification":"unverified"}


def replay(caps_squared, record, **kwargs):
    try:
        expected=scalar_interval(caps_squared,**kwargs)
        return record==expected and expected["status"]!="unverified"
    except (ValueError,TypeError,ZeroDivisionError,ArithmeticError):
        return False
