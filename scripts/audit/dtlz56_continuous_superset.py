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


def image_box(cell,pi_terms=8):
    # Coordinates are radius, outer decision, then inner decisions.
    (rl,rh),outer,*inner=cell
    pi=_pi_rational_bounds(pi_terms)
    angles=[(outer[0]/2,outer[1]/2)]
    for xl,xh in inner:
        vals=[(1+2*(r-1)*x)/(4*r) for r in (rl,rh) for x in (xl,xh)]
        angles.append((min(vals),max(vals)))
    residual=(rl,rh)
    out=[]
    for a,b in angles:
        sl=max(F(0),_trig_bounds(a,pi,sine=True)[0])
        sh=min(F(1),_trig_bounds(b,pi,sine=True)[1])
        cl=max(F(0),_trig_bounds(b,pi,sine=False)[0])
        ch=min(F(1),_trig_bounds(a,pi,sine=False)[1])
        out.append((residual[0]*sl,residual[1]*sh))
        residual=(residual[0]*cl,residual[1]*ch)
    return tuple(reversed((*out,residual)))


def root_cells(problem,m,k):
    if problem not in ("DTLZ5","DTLZ6") or m<4 or k<1:
        raise ValueError("Invalid original configuration")
    free=(F(0),F(1))
    # Unit radius: all inner angles collapse, regardless of decisions.
    yield ((F(1),F(1)),free,*((F(1,2),F(1,2)),)*(m-2))
    rmax=1+(F(k,4) if problem=="DTLZ5" else F(k))
    # Degree >=2 requires an outer upper endpoint and a strictly
    # more internal endpoint of either sign. Overlap is harmless.
    for i in range(m-3):
        for j in range(i+1,m-2):
            for side in (F(0),F(1)):
                inner=[free]*(m-2)
                inner[i]=(F(1),F(1))
                inner[j]=(side,side)
                yield ((F(1),rmax),free,*inner)


def dominated_cell(cell,box,pi_terms=8,*,multiple_radii=False):
    """Prove a uniform strict dominator for the entire closed cell.

    The unit-radius capacity criterion uses the lower coordinate caps.
    If even these caps admit a unit-radius image, every cell image
    is strictly dominated provided its minimum radius exceeds one.
    """
    if cell[0][0]<=1:
        return False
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
            wlo,_=w_bounds(r,pi_terms)
            cap,_=capacity_path(caps[:-1],wlo)
            if r*r-caps[-1]<=cap:
                return True
    return False


def covering_upper(decisions,*,problem,m,k,splits=64,pi_terms=8,root_bits=32,prune=True,multiple_radii=False):
    if type(splits) is not int or splits<0:
        raise ValueError("Invalid split budget")
    refs=[]
    for x in decisions:
        _,caps=original_squared_caps(x,problem=problem,m=m,k=k,
                                     pi_terms=pi_terms,root_bits=root_bits)
        refs.append(tuple((sqrt_bounds(a)[0],sqrt_bounds(b)[1]) for a,b in caps))
    if not refs:
        raise ValueError("Empty reference")
    def bound(box):
        # For each exact reference image, every point of the target
        # box is within this squared distance upper bound.
        return min(sum(max(abs(a-d),abs(b-c))**2
                       for (a,b),(c,d) in zip(box,ref)) for ref in refs)
    heap=[]
    serial=count()
    pruned=0
    def push(cell):
        nonlocal pruned
        box=image_box(cell,pi_terms)
        if prune and dominated_cell(cell,box,pi_terms,multiple_radii=multiple_radii):
            pruned+=1
            return
        heappush(heap,(-bound(box),next(serial),cell))
    for cell in root_cells(problem,m,k):
        push(cell)
    initial=-heap[0][0]
    performed=0
    for _ in range(splits):
        neg,_,cell=heappop(heap)
        widths=[b-a for a,b in cell]
        i=max(range(len(cell)),key=widths.__getitem__)
        if widths[i]==0:
            heappush(heap,(neg,next(serial),cell))
            break
        a,b=cell[i]
        mid=(a+b)/2
        for segment in ((a,mid),(mid,b)):
            child=cell[:i]+(segment,)+cell[i+1:]
            push(child)
        performed+=1
    final=-heap[0][0]
    # Child boxes are not assumed nested numerically; the original
    # root bound remains independently valid.
    final=min(initial,final)
    return dict(initial_squared_upper=initial,squared_upper=final,
                upper=sqrt_bounds(final)[1],splits=performed,
                remaining_cells=len(heap),pruned_cells=pruned,metric="raw_euclidean",
                scope="continuous_pf_superset",tightness="unverified")
