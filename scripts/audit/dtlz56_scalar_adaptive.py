"""Research-only adaptive scalar search with explicit unresolved intervals."""
from fractions import Fraction
from .dtlz56_global_scalar_interval import scalar_interval, _exact

def search(caps_squared, *, problem, depth=8, budget=127):
    y=tuple(map(_exact,caps_squared))
    if len(y)!=4 or min(y)<0 or problem not in ("DTLZ5","DTLZ6"):
        raise ValueError("Invalid candidate")
    if type(depth) is not int or not 0<=depth<=20 or type(budget) is not int or not 1<=budget<=4095:
        raise ValueError("Invalid search budget")
    # A rational upper bound on the candidate radius; strict witnesses
    # are independently checked against its exact squared norm.
    limit=Fraction(5,4) if problem=="DTLZ5" else Fraction(2)
    if not 1<=sum(y)<=limit**2:
        raise ValueError("Candidate norm outside feasible radial range")
    if sum(y)==1:
        return {"status":"no_smaller_feasible_radius","visited":0,"unresolved":[]}
    stack=[(Fraction(1),limit,0)]
    unresolved=[]
    visited=0
    while stack and visited<budget:
        lo,hi,d=stack.pop()
        if lo**2>=sum(y):
            continue
        rec=scalar_interval(y,lower=lo,upper=hi,problem=problem)
        visited+=1
        if rec["status"]=="strict_dominator_radius":
            return {"status":"strict_dominator_radius","witness":rec,"visited":visited}
        if rec["status"]=="excluded":
            continue
        if d==depth:
            unresolved.append((str(lo),str(hi)))
        else:
            mid=(lo+hi)/2
            stack.extend([(mid,hi,d+1),(lo,mid,d+1)])
    unresolved.extend((str(lo),str(hi)) for lo,hi,d in stack if lo**2<sum(y))
    return {"status":"unverified" if unresolved else "no_smaller_feasible_radius",
            "visited":visited,"unresolved":unresolved}


def search_original(decision, *, problem, depth=8, budget=127):
    """Bound the exact original M4 K1 image, not the stored floating F.

    Lower caps establish witnesses; upper caps exclude competitors.
    The exact radius is enclosed independently of the objective caps.
    Exhaustion or an unresolved open endpoint never implies membership.
    """
    from .dtlz56_rational_interval import _as_exact_fraction, _pi_rational_bounds
    from .dtlz56_dtlz6_radial_enclosure import rational_tenth_root_enclosure
    from .dtlz5_row10_exact_dominance import _sine_bounds, _cosine_bounds
    if problem not in ("DTLZ5", "DTLZ6"):
        raise ValueError("Unsupported original problem")
    if type(depth) is not int or not 0 <= depth <= 20 or type(budget) is not int or not 1 <= budget <= 4095:
        raise ValueError("Invalid search budget")
    x = tuple(_as_exact_fraction(v, name="decision") for v in decision)
    if len(x) != 4 or any(not 0 <= v <= 1 for v in x):
        raise ValueError("Expected feasible original M4 K1 decision")
    if problem == "DTLZ5":
        gl = gh = (x[3] - Fraction(1, 2))**2
    else:
        gl, gh = rational_tenth_root_enclosure(x[3], bits=64)
    rl, rh = 1+gl, 1+gh
    p0, p1 = _pi_rational_bounds(16)
    coeffs = [(x[0]/2, x[0]/2)]
    for v in x[1:3]:
        a, b = ((1+2*g*v)/(4*(1+g)) for g in (gl, gh))
        coeffs.append((min(a,b), max(a,b)))
    ss, cc = [], []
    for a,b in coeffs:
        lo,hi = p0*a,p1*b
        ss.append((max(Fraction(0), _sine_bounds(lo)[0]),
                   min(Fraction(1), _sine_bounds(hi)[1])))
        cc.append((max(Fraction(0), _cosine_bounds(hi)[0]),
                   min(Fraction(1), _cosine_bounds(lo)[1])))
    # Outward dyadic rounding controls rational size without sacrificing rigor.
    scale = 1 << 64
    lower, upper = [], []
    for factors in ((cc[0],cc[1],cc[2]), (cc[0],cc[1],ss[2]),
                    (cc[0],ss[1]), (ss[0],)):
        a,b = rl,rh
        for l,h in factors:
            a *= l
            b *= h
        lower.append(Fraction((a*a*scale).__floor__(),scale))
        upper.append(Fraction((b*b*scale).__ceil__(),scale))
    record = {"problem":problem, "decision":[str(v) for v in x],
              "radius_bounds":[str(rl),str(rh)],
              "lower_caps_squared":[str(v) for v in lower],
              "upper_caps_squared":[str(v) for v in upper],
              "depth":depth,"budget":budget,
              "scientific_certification":"unverified"}
    stack = [(Fraction(1),rh,0)]
    unresolved = []
    visited = 0
    while stack and visited < budget:
        lo,hi,d = stack.pop()
        if lo >= rh:
            continue
        visited += 1
        witness = scalar_interval(lower, lower=lo, upper=hi, problem=problem)
        if lo < rl and witness["status"] == "strict_dominator_radius":
            return dict(record,status="strict_dominator_radius",visited=visited,witness=witness)
        exclusion = scalar_interval(upper, lower=lo, upper=hi, problem=problem)
        if exclusion["status"] == "excluded":
            continue
        if d == depth:
            unresolved.append((str(lo),str(hi)))
        else:
            mid = (lo+hi)/2
            stack.extend([(mid,hi,d+1),(lo,mid,d+1)])
    unresolved.extend((str(lo),str(hi)) for lo,hi,d in stack if lo < rh)
    return dict(record,status="unverified" if unresolved else "no_smaller_feasible_radius",
                visited=visited,unresolved=unresolved)


def replay_original(decision, record, **kwargs):
    """Recompute the complete deterministic research record."""
    try:
        expected = search_original(decision, **kwargs)
        return expected == record and expected["status"] != "unverified"
    except (ValueError, TypeError, ArithmeticError):
        return False
