# SPDX-License-Identifier: GPL-3.0-or-later
"""Research-only certified outer-angle brackets for original DTLZ5/6.

For a fixed exact inner decision and tail, the radius and normalized
inner shape are fixed. Global PF membership is monotone in the outer
decision coordinate, by the outer-angle threshold theorem. Do not
interpret an exhausted bracket search as a proof of an empty stratum.
"""
from fractions import Fraction as F

from .dtlz56_implicit_radial_cover import classify_implicit
from .dtlz56_rational_interval import _as_exact_fraction


def bracket_outer_angle(inner_and_tail, *, problem, m, k,
                        steps=8, depth=8, root_bits=56, pi_terms=16):
    """Return certified lower PF and upper dominated endpoints, if found.

    All returned decisions are exact rational inputs. The complete
    record includes unverified trials and the final unknown interval.
    An unverified midpoint stops subdivision; it is not a bound.
    """
    if type(steps) is not int or not 0 <= steps <= 30:
        raise ValueError("Invalid outer-angle subdivision budget")
    tail = tuple(_as_exact_fraction(v, name="decision") for v in inner_and_tail)
    if len(tail) != m+k-2:
        raise ValueError("Unexpected fixed inner and tail dimensions")
    kwargs = dict(problem=problem, m=m, k=k, depth=depth,
                  root_bits=root_bits, pi_terms=pi_terms)
    trials = []

    def probe(t):
        record = classify_implicit((t, *tail), **kwargs)
        trials.append(dict(outer=t, certificate=record))
        return record["conclusion"], record["basis"]

    at_zero, basis = probe(F(0))
    if at_zero == "dominated":
        return dict(status="empty", pf_lower=None, dominated_upper=F(0),
                    trials=trials, configuration=kwargs, fixed=tail)
    if at_zero == "globally_pf" and basis == "exact_unit_radius":
        return dict(status="unit_curve", pf_lower=F(1), dominated_upper=None,
                    trials=trials, configuration=kwargs, fixed=tail)
    if at_zero != "globally_pf":
        return dict(status="unverified_shape", pf_lower=None,
                    dominated_upper=None, trials=trials,
                    configuration=kwargs, fixed=tail)

    lo, hi = F(0), F(1)
    at_one, _ = probe(hi)
    if at_one != "dominated":
        raise ArithmeticError("Positive-radius last axis must be dominated")
    for _ in range(steps):
        mid = (lo+hi)/2
        result, _ = probe(mid)
        if result == "globally_pf":
            lo = mid
        elif result == "dominated":
            hi = mid
        else:
            break
    return dict(status="bracketed", pf_lower=lo, dominated_upper=hi,
                trials=trials, configuration=kwargs, fixed=tail)


def certified_outer_decision(bracket, fraction):
    """Select a rational point within the proved PF interval.

    The record must originate from bracket_outer_angle; this helper
    does not authenticate externally supplied records.
    """
    t = _as_exact_fraction(fraction, name="fraction")
    if not 0 <= t <= 1 or bracket["status"] not in ("bracketed", "unit_curve"):
        raise ValueError("No certified outer interval or invalid fraction")
    return (t*bracket["pf_lower"], *bracket["fixed"])
