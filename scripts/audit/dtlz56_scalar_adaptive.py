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
