# SPDX-License-Identifier: GPL-3.0-or-later
"""Research-only M4 global PF classifier for exact angular/radial declarations.

See docs/research/dtlz56-m4-exact-pf.md. Radial bounds must be
independently established for the original decision; this module does
not certify that provenance. No production evaluator is used.
"""
from fractions import Fraction
from .dtlz56_rational_interval import _as_exact_fraction, _pi_rational_bounds
from .dtlz5_row10_exact_dominance import _trig_bounds
from .dtlz56_exact_same_ray import _encode


def classify_m4(positions, *, g_lower, g_upper, problem, k, pi_terms=16):
    if problem not in ("DTLZ5", "DTLZ6") or type(k) is not int or k < 1:
        raise ValueError("Expected original DTLZ5/6 and positive integer K")
    if type(pi_terms) is not int or not 4 <= pi_terms <= 32:
        raise ValueError("Invalid pi_terms")
    x = tuple(_as_exact_fraction(v, name="position") for v in positions)
    lo = _as_exact_fraction(g_lower, name="g_lower")
    hi = _as_exact_fraction(g_upper, name="g_upper")
    cap = Fraction(k, 4) if problem == "DTLZ5" else Fraction(k)
    if len(x) != 3 or any(not 0 <= v <= 1 for v in x) or not 0 <= lo <= hi <= cap:
        raise ValueError("Invalid feasible angular/radial declaration")
    margin = None
    status = "unverified"
    basis = "radial_or_scalar_boundary_unresolved"
    if hi == 0:
        status, basis = "globally_pf", "unit_radius"
    elif lo > 0:
        if x[1] != 1 or x[2] not in (0, 1):
            status, basis = "dominated", "exact_angular_exclusion"
        elif x[0] == 1:
            status, basis = "dominated", "last_axis"
        else:
            pi = _pi_rational_bounds(pi_terms)
            s0, s1 = _trig_bounds(x[0]/2, pi, sine=True)
            s0, s1 = max(0,s0), min(1,s1)
            r0, r1 = 1+lo, 1+hi
            c0, c1 = (r0*s0)**2, (r1*s1)**2
            a0 = _trig_bounds(1/(4*r1), pi, sine=True)[0]
            a1 = _trig_bounds(1/(4*r0), pi, sine=True)[1]
            # H = r^2 cos^2(theta1) sin^4(a).
            h0 = r0**2 * (1-s1**2) * max(0,a0)**4
            h1 = r1**2 * (1-s0**2) * min(1,a1)**4
            margin = ((1-c1)/4-h1, (1-c0)/4-h0)
            if margin[0] > 0:
                status, basis = "globally_pf", "strict_scalar_margin"
            elif margin[1] <= 0:
                status, basis = "dominated", "unit_radius_feasible"
    return {"schema":"dtlz56_m4_exact_pf_v1", "problem":problem,
            "K":k, "positions":[_encode(v) for v in x],
            "g_bounds":[_encode(lo),_encode(hi)], "pi_terms":pi_terms,
            "conclusion":status, "basis":basis,
            "margin_bounds":None if margin is None else [_encode(v) for v in margin],
            "radial_provenance":"caller_supplied",
            "scientific_certification":"unverified"}


def replay_m4(positions, record, **kwargs):
    try:
        expected = classify_m4(positions, **kwargs)
        return record == expected and expected["conclusion"] != "unverified"
    except (ValueError, TypeError, ArithmeticError):
        return False
