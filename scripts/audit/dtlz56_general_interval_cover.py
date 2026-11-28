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


def endpoint_bounds(radius, caps_squared_bounds, *, pi_terms=16):
    """Outward bounds of all concave violations at u=radius**2.

    Squared objective cap intervals must enclose the original exact
    objective image. Their provenance is not established here.
    Constraint ordering matches expanded_constraints.
    """
    from .dtlz56_rational_interval import _pi_rational_bounds
    from .dtlz5_row10_exact_dominance import _trig_bounds
    r = Fraction(radius)
    caps = tuple(tuple(map(Fraction, v)) for v in caps_squared_bounds)
    if r < 1 or len(caps) < 3 or any(not 0 <= a <= b for a,b in caps):
        raise ValueError("Invalid radius or squared cap intervals")
    if type(pi_terms) is not int or not 4 <= pi_terms <= 32:
        raise ValueError("Invalid pi_terms")
    s0,s1 = _trig_bounds(1/(4*r), _pi_rational_bounds(pi_terms), sine=True)
    if not 0 < s0 <= s1 <= 1:
        raise ArithmeticError("Invalid sine enclosure")
    w0,w1 = 1/s1**2, 1/s0**2
    lower = expanded_constraints([a for a,b in caps])
    upper = expanded_constraints([b for a,b in caps])
    out = []
    for (p,terms0,b0),(p1,terms1,b1) in zip(lower,upper):
        if p != p1 or tuple(e for a,e in terms0) != tuple(e for a,e in terms1):
            raise ArithmeticError("Constraint structure mismatch")
        lo = r*r-caps[-1][1]-sum(a*w1**(p-e) for a,e in terms1)-b1*w1**p
        hi = r*r-caps[-1][0]-sum(a*w0**(p-e) for a,e in terms0)-b0*w0**p
        out.append((lo,hi))
    return tuple(out)


def original_squared_caps(decision, *, problem, m, k, root_bits=56, pi_terms=16):
    """Enclose exact original decision-image squared objectives for M>=3."""
    from .dtlz56_rational_interval import _as_exact_fraction, _pi_rational_bounds
    from .dtlz56_dtlz6_radial_enclosure import rational_tenth_root_enclosure
    from .dtlz5_row10_exact_dominance import _trig_bounds
    if problem not in ("DTLZ5","DTLZ6") or type(m) is not int or m<3 or type(k) is not int or k<1:
        raise ValueError("Invalid original problem dimensions")
    if type(pi_terms) is not int or not 4<=pi_terms<=32 or type(root_bits) is not int or not 4<=root_bits<=80:
        raise ValueError("Invalid enclosure precision")
    x=tuple(_as_exact_fraction(v,name="decision") for v in decision)
    if len(x)!=m+k-1 or any(not 0<=v<=1 for v in x):
        raise ValueError("Invalid original decision")
    tail=x[m-1:]
    if problem=="DTLZ5":
        gl=gh=sum(((v-Fraction(1,2))**2 for v in tail),Fraction(0))
    else:
        roots=[rational_tenth_root_enclosure(v,bits=root_bits) for v in tail]
        gl=sum((a for a,b in roots),Fraction(0))
        gh=sum((b for a,b in roots),Fraction(0))
    pi=_pi_rational_bounds(pi_terms)
    angles=[(x[0]/2,x[0]/2)]
    for v in x[1:m-1]:
        a=(1+2*gl*v)/(4*(1+gl))
        b=(1+2*gh*v)/(4*(1+gh))
        angles.append((min(a,b),max(a,b)))
    residual=((1+gl)**2,(1+gh)**2)
    out=[]
    for a,b in angles:
        sl=max(0,_trig_bounds(a,pi,sine=True)[0])
        sh=min(1,_trig_bounds(b,pi,sine=True)[1])
        cl=max(0,_trig_bounds(b,pi,sine=False)[0])
        ch=min(1,_trig_bounds(a,pi,sine=False)[1])
        out.append((residual[0]*sl**2,residual[1]*sh**2))
        residual=(residual[0]*cl**2,residual[1]*ch**2)
    out.append(residual)
    return (1+gl,1+gh),tuple(reversed(out))


def audit_radial_prefix(decision, *, problem, m, k, depth=8,
                        root_bits=56, pi_terms=16):
    """Bounded adaptive search; never promote prefix coverage to full PF.

    A feasible radius strictly below the source lower radius proves
    dominance. Positive concave endpoint bounds exclude closed
    intervals. The unresolved source endpoint remains explicit.
    """
    if type(depth) is not int or not 0 <= depth <= 12:
        raise ValueError("Expected subdivision depth in [0,12]")
    radii,caps=original_squared_caps(decision,problem=problem,m=m,k=k,
                                     root_bits=root_bits,pi_terms=pi_terms)
    rl,rh=radii
    if rh==1:
        return {"conclusion":"globally_pf","basis":"exact_unit_radius"}
    if rl==1:
        return {"conclusion":"unverified","basis":"source_radius_unresolved"}
    if caps[-1][0]>=1:
        return {"conclusion":"dominated","basis":"unit_last_axis"}
    if caps[-1][1]>=1:
        return {"conclusion":"unverified","basis":"last_axis_cap_unresolved"}
    # Search a strict prefix only. Its right endpoint is feasible as
    # a competitor because it lies strictly below the source radius.
    end=(1+rl)/2
    cache={}
    excluded=[]
    unresolved=[]
    def evaluate(r):
        if r not in cache:
            cache[r]=endpoint_bounds(r,caps,pi_terms=pi_terms)
        return cache[r]
    stack=[(Fraction(1),end,0)]
    while stack:
        a,b,d=stack.pop()
        ea,eb=evaluate(a),evaluate(b)
        for r,values in ((a,ea),(b,eb)):
            if all(hi<=0 for lo,hi in values):
                return {"conclusion":"dominated","basis":"certified_feasible_radius",
                        "witness_radius":r,"evaluated_radii":len(cache)}
        index=next((i for i,(va,vb) in enumerate(zip(ea,eb))
                    if va[0]>0 and vb[0]>0),None)
        if index is not None:
            excluded.append((a,b,index,ea[index][0],eb[index][0]))
        elif d==depth:
            unresolved.append((a,b))
        else:
            mid=(a+b)/2
            stack.extend(((mid,b,d+1),(a,mid,d+1)))
    return {"conclusion":"unverified","basis":"strict_prefix_only",
            "prefix_end":end,"source_radius_bounds":radii,
            "excluded":excluded,"unresolved":unresolved,
            "evaluated_radii":len(cache)}


def active_constraint_indices(positions):
    """Symbolically identify constraints equal at the original radius.

    Positive g and x1<1 assumed. Track which expanded residual
    expressions equal the actual residual. At x_j=1 the beta
    branch is exact; the subtraction branch is always exact
    when the previous expression is exact, since the cap is
    the actual source objective. Minimum-angle constraints
    are exact at x_j=0. At the final residual every active
    expression yields equality.
    """
    from .dtlz56_rational_interval import _as_exact_fraction
    x=tuple(_as_exact_fraction(v,name="position") for v in positions)
    if len(x)<2 or any(not 0<=v<=1 for v in x) or x[0]==1:
        raise ValueError("Expected M>=3 and nonzero inner residual")
    active=[True]
    result=[]
    offset=0
    for v in x[1:]:
        if v==0:
            result.extend(offset+i for i,a in enumerate(active) if a)
        offset+=len(active)
        active=active+[a and v==1 for a in active]
    result.extend(offset+i for i,a in enumerate(active) if a)
    return tuple(result)


def certify_source_suffix(decision, radius, *, problem, m, k,
                          root_bits=56, pi_terms=16):
    """Prove exclusion from rational radius to the open source endpoint.

    A symbolically active constraint has exact zero at the true
    source radius, even when that radius is irrational. Concavity
    and a positive lower bound at the earlier radius prove strict
    violation everywhere between them, excluding the source itself.
    """
    from .dtlz56_rational_interval import _as_exact_fraction
    x=tuple(_as_exact_fraction(v,name="decision") for v in decision)
    radii,caps=original_squared_caps(x,problem=problem,m=m,k=k,
                                     root_bits=root_bits,pi_terms=pi_terms)
    r=Fraction(radius)
    if not 1<=r<radii[0] or caps[-1][1]>=1 or x[0]==1:
        return {"conclusion":"unverified"}
    values=endpoint_bounds(r,caps,pi_terms=pi_terms)
    for i in active_constraint_indices(x[:m-1]):
        if values[i][0]>0:
            return {"conclusion":"suffix_excluded","radius":r,
                    "source_radius_bounds":radii,"constraint":i,
                    "left_lower":values[i][0],"source_exact_zero":True}
    return {"conclusion":"unverified"}


def classify_general(decision, *, problem, m, k, depth=8,
                     root_bits=56, pi_terms=16):
    """Integrate strict prefix and symbolic suffix; abstain on any gap."""
    from .dtlz56_rational_interval import _as_exact_fraction
    x=tuple(_as_exact_fraction(v,name="decision") for v in decision)
    kwargs=dict(problem=problem,m=m,k=k,root_bits=root_bits,pi_terms=pi_terms)
    radii,caps=original_squared_caps(x,**kwargs)
    if radii[1]==1:
        return {"conclusion":"globally_pf","basis":"exact_unit_radius"}
    if radii[0]>1 and (x[0]==1 or caps[-1][0]>=1):
        return {"conclusion":"dominated","basis":"unit_last_axis"}
    if radii[0]>1 and all(0<v<1 for v in x[1:m-1]):
        return {"conclusion":"dominated","basis":"open_inner_angles"}
    if m==4:
        from .dtlz56_m4_exact_pf import classify_m4_decision
        return classify_m4_decision(x,problem=problem,k=k,
                                    root_bits=root_bits,pi_terms=pi_terms)
    prefix=audit_radial_prefix(x,depth=depth,**kwargs)
    if prefix["conclusion"]!="unverified" or prefix["basis"]!="strict_prefix_only":
        return prefix
    suffix=certify_source_suffix(x,prefix["prefix_end"],**kwargs)
    segments=[(a*a,b*b,lo,hi) for a,b,i,lo,hi in prefix["excluded"]]
    if (suffix["conclusion"]=="suffix_excluded"
            and certify_cover(prefix["prefix_end"]**2,segments)):
        return {"conclusion":"globally_pf","basis":"complete_radial_cover",
                "prefix":prefix,"suffix":suffix}
    return {"conclusion":"unverified","basis":"incomplete_radial_cover",
            "prefix":prefix,"suffix":suffix}


def replay_general(decision, record, **kwargs):
    try:
        expected=classify_general(decision,**kwargs)
        return record==expected and expected["conclusion"]!="unverified"
    except (ValueError,TypeError,ArithmeticError):
        return False
