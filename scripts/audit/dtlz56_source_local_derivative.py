# SPDX-License-Identifier: GPL-3.0-or-later
"""Exact interval bounds for the source-local radial obstruction.

Uses unnormalized squared caps, so the maximal active derivative
already includes the outer-angle factor A. Local exclusion is not
a global membership certificate.
"""
from fractions import Fraction as F

from .dtlz56_general_interval_cover import original_squared_caps
from .dtlz56_rational_interval import _as_exact_fraction, _pi_rational_bounds
from .dtlz5_row10_exact_dominance import _trig_bounds
from .dtlz56_implicit_radial_cover import w_bounds


def active_derivative_bound(caps, positions, w, dw):
    """Maximal derivative over symbolically active paths at the source.

    All inputs are nonnegative. At an exact source the prefix capacity
    equals the sum of its caps. Using simultaneous lower or upper
    bounds preserves the inequalities by monotonicity.
    """
    caps = tuple(map(F, caps))
    positions = tuple(map(F, positions))
    w, dw = F(w), F(dw)
    if (len(caps) < 2 or len(positions) != len(caps)-1
            or min(caps) < 0 or w < 1 or dw < 0
            or any(not 0 <= x <= 1 for x in positions)):
        raise ValueError("Invalid derivative inputs")
    b, e = caps[0], F(0)
    for a, x in zip(caps[1:], reversed(positions)):
        candidates = [e]
        if x == 1:
            candidates.append(e*w+b*dw)
        if x == 0:
            candidates.append(a*dw)
        e = max(candidates)
        b += a
    return e


def source_local_certificate(decision, *, problem, m, k,
                             root_bits=56, pi_terms=16):
    """Classify the local obstruction with rigorous outward bounds."""
    x = tuple(_as_exact_fraction(v, name="decision") for v in decision)
    (rl, rh), caps = original_squared_caps(
        x, problem=problem, m=m, k=k, root_bits=root_bits, pi_terms=pi_terms)
    if rh == 1:
        return {"conclusion": "not_applicable", "basis": "unit_radius"}
    if rl == 1:
        return {"conclusion": "unverified", "basis": "radius_unresolved"}
    if x[0] == 1 or caps[-1][0] >= 1:
        return {"conclusion": "dominated", "basis": "unit_last_axis"}
    pi0, pi1 = _pi_rational_bounds(pi_terms)
    pi = (pi0, pi1)
    t0, t1 = pi0/(4*rh), pi1/(4*rl)
    s0 = _trig_bounds(1/(4*rh), pi, sine=True)[0]
    s1 = _trig_bounds(1/(4*rl), pi, sine=True)[1]
    c0 = max(F(0), _trig_bounds(1/(4*rl), pi, sine=False)[0])
    c1 = min(F(1), _trig_bounds(1/(4*rh), pi, sine=False)[1])
    if not 0 < s0 <= s1 <= 1 or not 0 <= c0 <= c1 <= 1:
        raise ArithmeticError("Invalid trigonometric enclosure")
    w0, w1 = w_bounds(rl, pi_terms)[0], w_bounds(rh, pi_terms)[1]
    dw0 = t0*c0/(rh*rh*s1**3)
    dw1 = t1*c1/(rl*rl*s0**3)
    lo = active_derivative_bound([a for a,b in caps[:-1]], x[1:m-1], w0, dw0)
    hi = active_derivative_bound([b for a,b in caps[:-1]], x[1:m-1], w1, dw1)
    if lo > hi:
        raise ArithmeticError("Inverted derivative bounds")
    conclusion = ("dominated" if hi <= 1 else
                  "local_exclusion" if lo > 1 else "unverified")
    return {"conclusion": conclusion, "basis": "source_active_derivative",
            "derivative_bounds": (lo, hi), "source_radius_bounds": (rl, rh)}
