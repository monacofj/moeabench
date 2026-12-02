# SPDX-License-Identifier: GPL-3.0-or-later
"""Research-only implicit radial capacity and concave exclusion certificates.

For fixed squared caps, the squared capacity recurrence is
C_j=min(C_{j-1}+a_j, C_{j-1} W, a_j W).
Every selected path is a polynomial in W with nonnegative coefficients.
A path selected at one radius remains a valid upper bound on capacity
at every radius, so its concave violation can certify whole intervals.
No production sampler or acceptance status is changed.
"""
from fractions import Fraction

from .dtlz56_general_interval_cover import original_squared_caps
from .dtlz56_rational_interval import _pi_rational_bounds, _as_exact_fraction
from .dtlz5_row10_exact_dominance import _trig_bounds


def w_bounds(radius, pi_terms=16):
    r = Fraction(radius)
    if r < 1 or type(pi_terms) is not int or not 4 <= pi_terms <= 32:
        raise ValueError("Invalid radius or precision")
    if r == 1:
        return Fraction(2), Fraction(2)
    lo, hi = _trig_bounds(1 / (4*r), _pi_rational_bounds(pi_terms), sine=True)
    if not 0 < lo <= hi <= 1:
        raise ArithmeticError("Invalid sine bounds")
    return 1/hi**2, 1/lo**2


def capacity_path(caps, w, *, positions=None):
    """Minimum capacity and a deterministic witness path, in O(M) steps.

    With positions in original angular order, restrict to paths that
    are symbolically equal to the source inner squared norm. The sum
    branch is always active; multiply at x=1, reset at x=0.
    """
    caps = tuple(map(Fraction, caps))
    w = Fraction(w)
    if len(caps) < 2 or min(caps) < 0 or w < 1:
        raise ValueError("Invalid inner squared caps or W")
    if positions is not None:
        positions = tuple(map(Fraction, positions))
        if len(positions) != len(caps)-1 or any(not 0 <= v <= 1 for v in positions):
            raise ValueError("Invalid inner positions")
    value = caps[0]
    path = []
    for i, a in enumerate(caps[1:]):
        x = None if positions is None else positions[-1-i]
        candidates = [(value+a, 0)]
        if x is None or x == 1:
            candidates.append((value*w, 1))
        if x is None or x == 0:
            candidates.append((a*w, 2))
        value, op = min(candidates)
        path.append(op)
    return value, tuple(path)


def evaluate_path(caps, w, path):
    """Evaluate one fixed capacity polynomial without expanding it."""
    caps = tuple(caps)
    if len(path) != len(caps)-1:
        raise ValueError("Invalid path length")
    value = caps[0]
    for a, op in zip(caps[1:], path):
        if op == 0:
            value += a
        elif op == 1:
            value *= w
        elif op == 2:
            value = a*w
        else:
            raise ValueError("Invalid capacity operation")
    return value


def classify_implicit(decision, *, problem, m, k, depth=12,
                      root_bits=56, pi_terms=16, dyadic_bits=None):
    """Conservative adaptive certificate, without exponential expansion.

    Positive lower violation at two radii for the same path excludes
    the closed interval by concavity in squared radius. Source-active
    paths permit an exact zero at the open right endpoint.
    """
    if type(depth) is not int or not 0 <= depth <= 20:
        raise ValueError("Invalid subdivision depth")
    x = tuple(_as_exact_fraction(v, name="decision") for v in decision)
    radii, caps = (original_squared_caps(x, problem=problem, m=m, k=k,
                    root_bits=root_bits, pi_terms=pi_terms) if dyadic_bits is None else
                    dyadic_source_caps(x, problem=problem, m=m, k=k,
                    root_bits=root_bits, pi_terms=pi_terms, bits=dyadic_bits))
    rl, rh = radii
    if rh == 1:
        return {"conclusion": "globally_pf", "basis": "exact_unit_radius"}
    if rl == 1:
        return {"conclusion": "unverified", "basis": "source_radius_unresolved"}
    if x[0] == 1 or caps[-1][0] >= 1:
        return {"conclusion": "dominated", "basis": "unit_last_axis"}
    if caps[-1][1] >= 1:
        return {"conclusion": "unverified", "basis": "last_axis_cap_unresolved"}
    # The open-inner-angle theorem also applies to the implicit cover.
    if all(0 < v < 1 for v in x[1:m-1]):
        return {"conclusion": "dominated", "basis": "open_inner_angles"}
    # A symbolic necessary condition excludes all active polynomial
    # families of degree at most one, irrespective of radial precision.
    from .dtlz56_active_degree import max_active_degree
    degree = max_active_degree(x[1:m-1])
    if degree <= 1:
        return {"conclusion":"dominated", "basis":"active_degree_obstruction",
                "degree":degree}
    lower = tuple(a for a,b in caps[:-1])
    upper = tuple(b for a,b in caps[:-1])
    c0,c1 = caps[-1]
    cache = {}

    def evaluate(r):
        if r not in cache:
            w0,w1 = w_bounds(r, pi_terms)
            if dyadic_bits is not None:
                from .dtlz56_continuous_superset import round_out
                w0,w1=round_out(w0,dyadic_bits),round_out(w1,dyadic_bits,upper=True)
            low_cap,_ = capacity_path(lower, w0)
            high_cap,path = capacity_path(upper, w1)
            cache[r] = (w1, r*r-c1-high_cap, r*r-c0-low_cap, path)
        return cache[r]

    def lower_violation(r, path):
        return r*r-c1-evaluate_path(upper,evaluate(r)[0],path)

    # Search for a source-active suffix certificate at progressively
    # closer rational radii, while retaining a strict source bound.
    end = None
    suffix = None
    for i in range(depth+1):
        r = rl-(rl-1)/2**i
        w1,_,hi,_ = evaluate(r)
        if hi <= 0:
            return {"conclusion":"dominated", "basis":"certified_feasible_radius",
                    "radius":r}
        cap,path = capacity_path(upper,w1,positions=x[1:m-1])
        lo = r*r-c1-cap
        if lo > 0:
            end,suffix = r,(r,path,lo)
            break
    if end is None:
        # The derivative theorem resolves some zero-gap cases without
        # requiring a numerically separated witness radius. Import
        # lazily because the derivative module shares w_bounds here.
        from .dtlz56_source_local_derivative import source_local_certificate
        local = source_local_certificate(
            x, problem=problem, m=m, k=k,
            root_bits=root_bits, pi_terms=pi_terms)
        if local["conclusion"] == "dominated":
            return {"conclusion":"dominated",
                    "basis":"source_local_dominance", "local":local}
        # Local exclusion alone cannot establish global membership.
        return {"conclusion":"unverified", "basis":"source_suffix_unresolved",
                "local":local}
    stack = [] if end == 1 else [(Fraction(1),end,0)]
    excluded = []
    unresolved = []
    while stack:
        a,b,d = stack.pop()
        ea,eb = evaluate(a),evaluate(b)
        for r,e in ((a,ea),(b,eb)):
            if e[2] <= 0:
                return {"conclusion":"dominated", "basis":"certified_feasible_radius",
                        "radius":r}
        for path in (ea[3],eb[3]):
            va,vb = lower_violation(a,path),lower_violation(b,path)
            if va > 0 and vb > 0:
                excluded.append((a,b,path,va,vb))
                break
        else:
            if d == depth:
                unresolved.append((a,b))
            else:
                mid = (a+b)/2
                stack.extend(((mid,b,d+1),(a,mid,d+1)))
    return {"conclusion":"unverified" if unresolved else "globally_pf",
            "basis":"implicit_radial_cover", "suffix":suffix,
            "excluded":excluded, "unresolved":unresolved,
            "evaluated_radii":len(cache)}


def replay_implicit(decision, record, **kwargs):
    """Recompute the source-bound certificate; reject unresolved or altered records."""
    try:
        expected = classify_implicit(decision, **kwargs)
        return expected["conclusion"] != "unverified" and record == expected
    except (ValueError, TypeError, ArithmeticError):
        return False

def dyadic_source_caps(x, *, problem, m, k, root_bits, pi_terms, bits):
    """Outward enclosure using the same rational geometry as continuous cover."""
    from .dtlz56_continuous_superset import image_box
    from .dtlz56_dtlz6_radial_enclosure import rational_tenth_root_enclosure
    if type(bits) is not int or not 24<=bits<=64:
        raise ValueError("Invalid dyadic precision")
    if problem not in ("DTLZ5","DTLZ6") or m<3 or k<1 or len(x)!=m+k-1 or any(not 0<=v<=1 for v in x):
        raise ValueError("Invalid original decision")
    if problem=="DTLZ5":
        g=sum((v-Fraction(1,2))**2 for v in x[m-1:])
        radii=(1+g,1+g)
    else:
        roots=[rational_tenth_root_enclosure(v,bits=root_bits) for v in x[m-1:]]
        radii=(1+sum(a for a,b in roots),1+sum(b for a,b in roots))
    cell=(radii,*((v,v) for v in x[:m-1]))
    box=image_box(cell,pi_terms,dyadic_bits=bits)
    return radii,tuple((a*a,b*b) for a,b in box)
