# SPDX-License-Identifier: GPL-3.0-or-later
"""Research-only exact rational interval-union certificate primitives.

Conditional on outward endpoint bounds for the concave functions
proved in docs/research/dtlz56-general-radial-interval-union.md.
This module does not establish the provenance of those bounds.
"""
from fractions import Fraction


def expanded_constraints(caps_squared):
    """Return (p, terms, b) for q beta^p - sum(a beta^e) <= b."""
    caps = tuple(Fraction(v) for v in caps_squared)
    if len(caps) < 3 or any(v < 0 for v in caps):
        raise ValueError("Expected nonnegative squared caps, M>=3")
    expressions = [(0, ())]
    constraints = []
    for b in reversed(caps[1:-1]):
        constraints.extend((p+1, tuple((a,e+1) for a,e in terms), b)
                           for p,terms in expressions)
        expressions = [(p, terms+((b,0),)) for p,terms in expressions] + [
            (p+1, tuple((a,e+1) for a,e in terms))
            for p,terms in expressions]
    constraints.extend((p,terms,caps[0]) for p,terms in expressions)
    return tuple(constraints)


def certify_cover(source_u, segments):
    """Check a conditional cover of [1,source_u) by concave positivity.

    Each segment is (left,right,left_lower,right_lower).
    A zero right lower bound is allowed: concavity gives strict
    positivity up to but excluding that endpoint. Internal joins
    must be covered by another segment if the preceding right
    endpoint is not strictly positive.
    All endpoint bounds must refer to the SAME concave function
    within each segment; their provenance is external.
    """
    end = Fraction(source_u)
    if end <= 1:
        raise ValueError("Expected positive source g")
    valid = []
    for segment in segments:
        a,b,lo,hi = map(Fraction,segment)
        if not 1 <= a < b <= end or lo < 0 or hi < 0:
            raise ValueError("Invalid segment or nonnegative bounds")
        if lo == hi == 0:
            continue
        valid.append((a,b,lo>0,hi>0))
    valid.sort(key=lambda v:(v[0],not v[2],-v[1]))
    frontier = Fraction(1)
    closed = False
    for a,b,left_closed,right_closed in valid:
        if a > frontier or (a == frontier and not (closed or left_closed)):
            break
        if b > frontier:
            frontier,closed = b,right_closed
        elif b == frontier:
            closed = closed or right_closed
        if frontier == end:
            return True
    return False
