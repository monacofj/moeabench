# SPDX-License-Identifier: GPL-3.0-or-later
"""Conservative continuous PF covering-radius upper bound.

Cover a superset of the original PF using the necessary active-degree
condition. Rational objective boxes enclose every point of each cell.
The result is a valid upper bound, not a claim of tightness.
"""
from fractions import Fraction as F
from math import isqrt
from heapq import heappush, heappop
from itertools import count
from functools import lru_cache

from .dtlz56_general_interval_cover import original_squared_caps
from .dtlz56_rational_interval import _pi_rational_bounds
from .dtlz5_row10_exact_dominance import _trig_bounds


def sqrt_bounds(q,bits=32):
    q=F(q)
    if q<0:
        raise ValueError("Negative squared objective")
    scale=1<<bits
    n=isqrt((q.numerator*scale*scale)//q.denominator)
    lo=F(n,scale)
    return lo,lo if lo*lo==q else F(n+1,scale)


def round_out(value,bits,upper=False):
    """Exact directed rounding to a dyadic grid; no binary64 conversion."""
    scale=1<<bits
    q=value*scale
    n=-(-q.numerator//q.denominator) if upper else q.numerator//q.denominator
    return F(n,scale)


@lru_cache(maxsize=32768)
def cached_trig(angle,pi_terms,sine,bits):
    lo,hi=_trig_bounds(angle,_pi_rational_bounds(pi_terms),sine=sine)
    if bits is not None:
        lo,hi=round_out(lo,bits),round_out(hi,bits,upper=True)
    return max(F(0),lo),min(F(1),hi)


def image_box(cell,pi_terms=8,dyadic_bits=None):
    # Coordinates are radius, outer decision, then inner decisions.
    (rl,rh),outer,*inner=cell
    angles=[(outer[0]/2,outer[1]/2)]
    for xl,xh in inner:
        vals=[(1+2*(r-1)*x)/(4*r) for r in (rl,rh) for x in (xl,xh)]
        angles.append((min(vals),max(vals)))
    residual=(rl,rh)
    out=[]
    for a,b in angles:
        sl=cached_trig(a,pi_terms,True,dyadic_bits)[0]
        sh=cached_trig(b,pi_terms,True,dyadic_bits)[1]
        cl=cached_trig(b,pi_terms,False,dyadic_bits)[0]
        ch=cached_trig(a,pi_terms,False,dyadic_bits)[1]
        out.append((residual[0]*sl,residual[1]*sh))
        residual=(residual[0]*cl,residual[1]*ch)
    box=tuple(reversed((*out,residual)))
    if dyadic_bits is not None:
        box=tuple((round_out(a,dyadic_bits),round_out(b,dyadic_bits,upper=True)) for a,b in box)
    return box


def root_cells(problem,m,k,*,outer_restrict=False,dyadic_bits=40,grouped_roots=False):
    """Cover unit curve plus necessary positive-radius strata.

    The source-local obstruction requires d*cos(theta_1)^2*t*cot(t)>1
    for some active degree d <= M-2, with t=pi/(4r)>0.
    Since t*cot(t)<1, cos(theta_1)^2>1/(M-2) is necessary.
    Bisection on exact cosine upper bounds gives an outward angular cap.
    The separate unit-radius root retains the entire unit curve.
    """
    
    if problem not in ("DTLZ5","DTLZ6") or m<4 or k<1:
        raise ValueError("Invalid original configuration")
    free=(F(0),F(1))
    # Unit radius: all inner angles collapse, regardless of decisions.
    yield ((F(1),F(1)),free,*((F(1,2),F(1,2)),)*(m-2))
    rmax=1+(F(k,4) if problem=="DTLZ5" else F(k))
    outer=free
    if outer_restrict:
        lo,hi=F(0),F(1)
        for _ in range(20):
            mid=(lo+hi)/2
            c=cached_trig(mid/2,8,False,dyadic_bits)[1]
            if (m-2)*c*c<=1:
                hi=mid
            else:
                lo=mid
        outer=(F(0),hi)
    # Degree >=2 requires an outer upper endpoint and a strictly
    # more internal endpoint of either sign. Overlap is harmless.
    if grouped_roots:
        # For each outer fixed endpoint, replace the union over all
        # inner endpoint choices by its containing parameter box.
        # This is a relaxation, not an equivalent decomposition.
        for i in range(m-3):
            inner=[free]*(m-2)
            inner[i]=(F(1),F(1))
            yield ((F(1),rmax),outer,*inner)
        return
    for i in range(m-3):
        for j in range(i+1,m-2):
            for side in (F(0),F(1)):
                inner=[free]*(m-2)
                inner[i]=(F(1),F(1))
                inner[j]=(side,side)
                yield ((F(1),rmax),outer,*inner)


def local_derivative_excluded(cell,box,pi_terms=8):
    """Uniform upper bound on every possible source-active derivative.

    A closed interval containing an endpoint permits its active branch,
    even if most points do not have that branch. This overestimates the
    true maximum and therefore cannot incorrectly discard PF images.
    """
    (rl,rh),_,*inner=cell
    if rl<=1:
        return False
    pi1=_pi_rational_bounds(pi_terms)[1]
    s0=cached_trig(1/(4*rh),pi_terms,True,40)[0]
    c1=cached_trig(1/(4*rh),pi_terms,False,40)[1]
    if s0<=0:
        return False
    w=round_out(1/s0**2,40,upper=True)
    dw=round_out(pi1*c1/(4*rl**3*s0**3),40,upper=True)
    caps=[b*b for a,b in box[:-1]]
    b,e=caps[0],F(0)
    for a,(lo,hi) in zip(caps[1:],reversed(inner)):
        options=[e]
        if hi==1:
            options.append(e*w+b*dw)
        if lo==0:
            options.append(a*dw)
        e=max(options)
        b+=a
    return e<=1


def feasible_cell_radius(cell,box,r,pi_terms=8):
    """Verify a proposed strict smaller-radius witness for every cell image."""
    if not 1<=r<cell[0][0]:
        return False
    from .dtlz56_implicit_radial_cover import capacity_path
    caps=tuple(a*a for a,b in box)
    # The last coordinate may itself admit the entire radius.
    if caps[-1]>=r*r:
        return r==1  # only the unit last-axis image is feasible
    if r==1:
        w=F(2)
    else:
        s=cached_trig(1/(4*r),pi_terms,True,40)[1]
        w=round_out(1/s**2,40)
    cap,_=capacity_path(caps[:-1],w)
    return r*r-caps[-1]<=cap


def adaptive_witness(cell,box,pi_terms=8):
    """Search closer to the source; use numerical search only for proposals."""
    from math import sin,pi
    rl=cell[0][0]
    if rl<=1:
        return None
    caps=[float(a*a) for a,b in box]
    # Dyadic fractions at both ends of the admissible radius interval.
    # In particular, cover the near-source witnesses missed by 1/2,3/4.
    shares=sorted(set([F(i,16) for i in range(16)]+
                      [1-F(1,2**j) for j in range(5,41)]))
    candidates=[]
    for share in shares:
        r=1+share*(rl-1)
        rr=float(r)
        w=1/sin(pi/(4*rr))**2
        c=caps[0]
        for a in caps[1:-1]:
            c=min(c+a,c*w,a*w)
        violation=rr*rr-caps[-1]-c
        candidates.append((violation,r))
    # No floating result is itself a proof. Retry the best candidates
    # using exact rational arithmetic and a strict radius inequality.
    for _,r in sorted(candidates)[:4]:
        if feasible_cell_radius(cell,box,r,pi_terms):
            return r
    return None


def endpoint_pair_possible(cell):
    """Necessary degree-two endpoint pattern, tested on a closed box."""
    seen_upper=False
    for lo,hi in cell[2:]:
        if seen_upper and (lo==0 or hi==1):
            return True
        if hi==1:
            seen_upper=True
    return False


def dominated_cell(cell,box,pi_terms=8,*,multiple_radii=False,local_prune=False,witness_search=False,dyadic_witness=False):
    """Prove a uniform strict dominator for the entire closed cell.

    The unit-radius capacity criterion uses the lower coordinate caps.
    If even these caps admit a unit-radius image, every cell image
    is strictly dominated provided its minimum radius exceeds one.
    """
    if cell[0][0]<=1:
        return False
    if local_prune and local_derivative_excluded(cell,box,pi_terms):
        return True
    from .dtlz56_implicit_radial_cover import capacity_path
    caps=tuple(a*a for a,b in box)
    if caps[-1]>=1:
        return True
    capacity,_=capacity_path(caps[:-1],F(2))
    if 1-caps[-1]<=capacity:
        return True
    if multiple_radii:
        # Every trial radius is strictly below the cell minimum radius.
        # The lower cap vector is feasible if the conservative lower
        # capacity suffices; a witness then dominates the whole cell.
        from .dtlz56_implicit_radial_cover import w_bounds
        rl=cell[0][0]
        for share in (F(1,2),F(3,4)):
            r=1+share*(rl-1)
            if dyadic_witness:
                if feasible_cell_radius(cell,box,r,pi_terms):
                    return True
            else:
                wlo,_=w_bounds(r,pi_terms)
                cap,_=capacity_path(caps[:-1],wlo)
                if r*r-caps[-1]<=cap:
                    return True
    if witness_search and adaptive_witness(cell,box,pi_terms) is not None:
        return True
    return False


def radial_box_distance_upper(cell,box,ref,ref_norm_upper):
    """Squared distance bound using the exact target radial identity.

    For a nonnegative target y and reference p,
    ||y-p||^2 = ||y||^2 + ||p||^2 - 2 y.p.
    Bound the dot product below by both coordinate lower bounds and
    the target squared norm constraint. All arithmetic is rational.
    """
    rl,rh=cell[0]
    lower=sum(a*c for (a,b),(c,d) in zip(box,ref))
    # y_i^2-a_i^2 <= (a_i+b_i)(y_i-a_i).
    # Allocate the necessary residual squared norm to the cheapest
    # coordinates first: a fractional-knapsack relaxation.
    residual=max(F(0),rl*rl-sum(a*a for a,b in box))
    capacities=sorted((c/(a+b),b*b-a*a) for (a,b),(c,d) in zip(box,ref)
                      if b>a)
    for cost,capacity in capacities:
        take=min(residual,capacity)
        lower+=cost*take
        residual-=take
        if not residual:
            break
    if residual:
        raise ArithmeticError("Radial box enclosure inconsistent")
    return max(F(0),rh*rh+ref_norm_upper-2*lower)


def geometric_split_scores(cell):
    """Coordinate-wise arc-length upper estimates used only for scheduling.

    Spherical angular derivatives have norm at most the radius times
    the product of preceding cosines. For inner coordinates the cosine
    factors are at most one; the first angle has a distinct derivative.
    Radial movement includes the changing inner angles. These scores
    determine which interval to bisect, not which cells to exclude.
    """
    from math import pi, cos, sqrt
    (rl,rh),outer,*inner=cell
    lo,hi=float(rl),float(rh)
    # Uniform upper estimate for each inner angular derivative.
    prefix=cos(float(outer[0])*pi/2)
    angular=[]
    for a,b in inner:
        angular.append(prefix*pi*(hi-1)/2*float(b-a))
        # The smallest feasible angle occurs at a radial endpoint.
        amin=min((1+2*(r-1)*float(a))/(4*r) for r in (lo,hi))
        prefix*=cos(pi*amin)
    # Radial derivative of theta_i is pi*(2*x_i-1)/(4*r^2).
    # Orthogonality of radial and angular derivatives gives a safe
    # global estimate without relying on correlation between angles.
    radial=float(rh-rl)*sqrt(1+len(inner)*(pi/(4*lo))**2)
    return [radial,hi*pi/2*float(outer[1]-outer[0]),*angular]


def spherical_endpoint_grid(cell, pi_terms, bits):
    """Lower sine/cosine endpoint coefficients on a common dyadic grid."""
    (rl,rh),outer,*inner=cell
    angles=[(outer[0]/2,outer[1]/2)]
    for xl,xh in inner:
        vals=[(1+2*(r-1)*x)/(4*r) for r in (rl,rh) for x in (xl,xh)]
        angles.append((min(vals),max(vals)))
    scale=1<<bits
    return tuple(tuple((int(cached_trig(t,pi_terms,False,bits)[0]*scale),
                        int(cached_trig(t,pi_terms,True,bits)[0]*scale))
                       for t in (a,b)) for a,b in reversed(angles))


def spherical_dot_grid(ref, endpoints, scale):
    """Lower bound on unit-direction dot product, in grid units.

    For nonnegative A,B, A*cos(t)+B*sin(t) is concave on [0,pi/2].
    Its minimum is therefore at an endpoint. Recursing from the inner
    angle preserves a lower bound even when the angles are dependent.
    Integer floor division and lower trig endpoints are directed down.
    """
    if len(ref)!=len(endpoints)+1:
        raise ValueError("Dimension mismatch")
    v=ref[0][0]
    for (p,_),((c0,s0),(c1,s1)) in zip(ref[1:],endpoints):
        a=v*c0+p*s0
        b=v*c1+p*s1
        v=(a if a<=b else b)//scale
    return v


def covering_upper(decisions,*,problem,m,k,splits=64,pi_terms=8,root_bits=32,prune=True,multiple_radii=False,radial_geometry=False,geometric_split=False,dyadic_bits=None,checkpoints=(),outer_restrict=False,local_prune=False,witness_search=False,integer_distance=False,spherical_dot=False,grouped_roots=False,endpoint_prune=False,dyadic_witness=False):
    if type(splits) is not int or splits<0:
        raise ValueError("Invalid split budget")
    if dyadic_bits is not None and (type(dyadic_bits) is not int or not 24<=dyadic_bits<=64):
        raise ValueError("Invalid dyadic precision")
    if integer_distance and (dyadic_bits is None or radial_geometry):
        raise ValueError("Integer distance requires dyadic boxes and no knapsack relaxation")
    if spherical_dot and not integer_distance:
        raise ValueError("Spherical dot requires integer distance")
    refs=[]
    norms=[]
    for x in decisions:
        if integer_distance:
            from .dtlz56_implicit_radial_cover import dyadic_source_caps
            from .dtlz56_rational_interval import _as_exact_fraction
            exact=tuple(_as_exact_fraction(v,name="decision") for v in x)
            radii,caps=dyadic_source_caps(exact,problem=problem,m=m,k=k,
                pi_terms=pi_terms,root_bits=root_bits,bits=dyadic_bits)
            refs.append(tuple((sqrt_bounds(a,dyadic_bits)[0],
                               sqrt_bounds(b,dyadic_bits)[1]) for a,b in caps))
        else:
            radii,caps=original_squared_caps(x,problem=problem,m=m,k=k,
                                         pi_terms=pi_terms,root_bits=root_bits)
            refs.append(tuple((sqrt_bounds(a)[0],sqrt_bounds(b)[1]) for a,b in caps))
        norms.append(radii[1]**2)
    if not refs:
        raise ValueError("Empty reference")
    scale=1<<dyadic_bits if integer_distance else 1
    def grid(box):
        pairs=tuple((a*scale,b*scale) for a,b in box)
        if any(a.denominator!=1 or b.denominator!=1 for a,b in pairs):
            raise ArithmeticError("Non-dyadic distance enclosure")
        return tuple((int(a),int(b)) for a,b in pairs)
    integer_refs=[grid(ref) for ref in refs] if integer_distance else []
    def bound(cell,box):
        if integer_distance:
            # Exact integer arithmetic on a common dyadic grid. The norm
            # identity additionally bounds squared distance by R^2+r^2
            # minus twice the lower dot product of nonnegative images.
            target=grid(box)
            endpoints=spherical_endpoint_grid(cell,pi_terms,dyadic_bits) if spherical_dot else None
            best=None
            radius_term=cell[0][1]**2*scale**2
            for ref,norm in zip(integer_refs,norms):
                v=sum(max(abs(a-d),abs(b-c))**2 for (a,b),(c,d) in zip(target,ref))
                base=radius_term+norm*scale**2
                radial=base-2*sum(a*c for (a,b),(c,d) in zip(target,ref))
                v=min(F(v),radial)
                best=v if best is None else min(best,v)
                if endpoints is not None:
                    # The spherical lower dot estimate times the minimum
                    # radius cannot exceed any actual cell dot product.
                    # Upper box endpoints bound that product from above.
                    # Consequently this is a lower bound on the computed
                    # spherical distance upper bound, not on the distance.
                    floor=base-2*sum(b*d for (a,b),(c,d) in zip(target,ref))
                    if floor>=best:
                        continue
                    dot=spherical_dot_grid(ref,endpoints,scale)
                    best=min(best,base-2*cell[0][0]*dot*scale)
            return best/scale**2
        # For each exact reference image, every point of the target
        # box is within this squared distance upper bound.
        bounds=[]
        for ref,norm in zip(refs,norms):
            v=sum(max(abs(a-d),abs(b-c))**2
                  for (a,b),(c,d) in zip(box,ref))
            if radial_geometry:
                v=min(v,radial_box_distance_upper(cell,box,ref,norm))
            bounds.append(v)
        return min(bounds)
    heap=[]
    serial=count()
    pruned=0
    endpoint_exclusions=0
    def push(cell):
        nonlocal pruned,endpoint_exclusions
        if endpoint_prune and cell[0][0]>1 and not endpoint_pair_possible(cell):
            pruned+=1
            endpoint_exclusions+=1
            return
        box=image_box(cell,pi_terms,dyadic_bits)
        if prune and dominated_cell(cell,box,pi_terms,multiple_radii=multiple_radii,local_prune=local_prune,witness_search=witness_search,dyadic_witness=dyadic_witness):
            pruned+=1
            return
        heappush(heap,(-bound(cell,box),next(serial),cell))
    for cell in root_cells(problem,m,k,outer_restrict=outer_restrict,grouped_roots=grouped_roots):
        push(cell)
    initial_cells=len(heap)
    initial=-heap[0][0]
    performed=0
    history={}
    best=initial
    stop_reason='budget'
    for _ in range(splits):
        neg,_,cell=heappop(heap)
        widths=[b-a for a,b in cell]
        scores=geometric_split_scores(cell) if geometric_split else widths
        i=max((j for j in range(len(cell)) if widths[j]>0),
              key=lambda j:scores[j],default=0)
        if widths[i]==0:
            heappush(heap,(neg,next(serial),cell))
            stop_reason='point_cell'
            break
        a,b=cell[i]
        mid=(a+b)/2
        for segment in ((a,mid),(mid,b)):
            child=cell[:i]+(segment,)+cell[i+1:]
            push(child)
        performed+=1
        best=min(best,-heap[0][0])
        if performed in checkpoints:
            history[str(performed)]=sqrt_bounds(best)[1]
    final=best
    # Child boxes are not assumed nested numerically; the original
    # root bound remains independently valid.
    final=min(initial,final)
    return dict(initial_squared_upper=initial,squared_upper=final,
                upper=sqrt_bounds(final)[1],splits=performed,
                remaining_cells=len(heap),initial_cells=initial_cells,grouped_roots=grouped_roots,endpoint_exclusions=endpoint_exclusions,endpoint_prune=endpoint_prune,dyadic_witness=dyadic_witness,pruned_cells=pruned,stop_reason=stop_reason,metric="raw_euclidean",
                scope="continuous_pf_superset",tightness="unverified",
                radial_geometry=radial_geometry,geometric_split=geometric_split,
                dyadic_bits=dyadic_bits,checkpoints=history,
                outer_restrict=outer_restrict,local_prune=local_prune,witness_search=witness_search,integer_distance=integer_distance,spherical_dot=spherical_dot,
                worst_cells=[dict(squared_upper=-v,cell=c) for v,_,c in sorted(heap)[:8]])

def covering_lower(decisions,targets,*,problem,m,k,root_bits=40,pi_terms=8,dyadic_bits=None):
    """Lower bound on continuous radius using certified PF target decisions.

    Reverify membership at the original exact decision, not merely its
    floating-point image. Unresolved targets contribute no evidence.
    """
    from .dtlz56_implicit_radial_cover import classify_implicit,replay_implicit
    kw=dict(problem=problem,m=m,k=k,root_bits=root_bits,pi_terms=pi_terms)
    cert_kw=dict(kw)
    if dyadic_bits is not None:
        cert_kw['dyadic_bits']=dyadic_bits
    def enclosure(x):
        if dyadic_bits is None:
            _,caps=original_squared_caps(x,**kw)
        else:
            from .dtlz56_implicit_radial_cover import dyadic_source_caps
            from .dtlz56_rational_interval import _as_exact_fraction
            exact=tuple(_as_exact_fraction(v,name='decision') for v in x)
            _,caps=dyadic_source_caps(exact,**kw,bits=dyadic_bits)
        return tuple((sqrt_bounds(a,bits=40)[0],sqrt_bounds(b,bits=40)[1])
                     for a,b in caps)
    refs=[enclosure(x) for x in decisions]
    if not refs:
        raise ValueError("Empty reference")
    best=F(0)
    count=0
    witness=None
    for i,x in enumerate(targets):
        cert=classify_implicit(x,depth=4,**cert_kw)
        if cert["conclusion"]!="globally_pf":
            continue
        if not replay_implicit(x,cert,depth=4,**cert_kw):
            raise ArithmeticError("Target certificate replay failed")
        count+=1
        box=enclosure(x)
        d=min(sum(max(F(0),a-d,c-b)**2
                  for (a,b),(c,d) in zip(box,ref)) for ref in refs)
        if d>best:
            best,witness=d,i
    if not count:
        raise ArithmeticError("No certified lower-bound targets")
    return dict(squared_lower=best,lower=sqrt_bounds(best)[0],
                certified_targets=count,witness_index=witness)
