# SPDX-License-Identifier: GPL-3.0-or-later
"""Reusable exact-rational outer-scale verifier for arbitrary inner shapes.

The conceptual outer coordinate is represented by z=cos(theta1)^2.
This is a feasible exact-real image for every z in [0,1]. The fixed
inner decisions and original radial tail are unchanged.
"""
from fractions import Fraction as F

from .dtlz56_general_interval_cover import original_squared_caps
from .dtlz56_implicit_radial_cover import capacity_path, evaluate_path, w_bounds
from .dtlz56_source_local_derivative import source_local_certificate
from .dtlz56_active_degree import max_active_degree
from .dtlz56_rational_interval import _as_exact_fraction


class OuterScaleVerifier:
    def __init__(self, fixed, *, problem, m, k, root_bits=48, pi_terms=12):
        self.fixed = tuple(_as_exact_fraction(v,name="decision") for v in fixed)
        self.kw = dict(problem=problem,m=m,k=k,root_bits=root_bits,pi_terms=pi_terms)
        (self.rl,self.rh),caps = original_squared_caps((F(0),*self.fixed),**self.kw)
        self.ul,self.uh=self.rl**2,self.rh**2
        self.lower=tuple(a for a,b in caps[:-1])
        self.upper=tuple(b for a,b in caps[:-1])
        self.positions=self.fixed[:m-2]
        self.cache={}
        self.local=None

    def radial(self,r):
        if r not in self.cache:
            wl,wh=w_bounds(r,self.kw["pi_terms"])
            low,_=capacity_path(self.lower,wl)
            high,path=capacity_path(self.upper,wh)
            active,apath=capacity_path(self.upper,wh,positions=self.positions)
            self.cache[r]=(wh,low,high,path,active,apath)
        return self.cache[r]

    def classify(self,z,*,depth=8):
        z=_as_exact_fraction(z,name="outer scale")
        if not 0<=z<=1 or type(depth) is not int or not 0<=depth<=20:
            raise ValueError("Invalid scale or depth")
        if self.rh==1:
            return dict(conclusion="globally_pf",basis="unit_radius")
        if self.rl==1:
            return dict(conclusion="unverified",basis="radius_unresolved")
        if z==0 or (1-z)*self.ul>=1:
            return dict(conclusion="dominated",basis="unit_last_axis")
        if max_active_degree(self.positions)<=1:
            return dict(conclusion="dominated",basis="active_degree")
        # F=r²-(1-z)U-z C0. All coefficients here are nonnegative.
        def bounds(r):
            _,low,high,*_=self.radial(r)
            return (r*r-(1-z)*self.uh-z*high,
                    r*r-(1-z)*self.ul-z*low)
        def violation(r,path):
            w=self.radial(r)[0]
            return r*r-(1-z)*self.uh-z*evaluate_path(self.upper,w,path)
        end=None
        for i in range(depth+1):
            r=self.rl-(self.rl-1)/2**i
            if bounds(r)[1]<=0:
                return dict(conclusion="dominated",basis="feasible_radius",radius=r)
            path=self.radial(r)[5]
            if violation(r,path)>0:
                end=r
                break
        if end is None:
            if self.local is None:
                self.local=source_local_certificate((F(0),*self.fixed),**self.kw)
            derivatives=self.local.get("derivative_bounds")
            if derivatives is not None and z*derivatives[1]<=1:
                return dict(conclusion="dominated",basis="local_derivative")
            return dict(conclusion="unverified",basis="source_suffix_unresolved")
        stack=[] if end==1 else [(F(1),end,0)]
        gaps=[]
        while stack:
            a,b,d=stack.pop()
            for r in (a,b):
                if bounds(r)[1]<=0:
                    return dict(conclusion="dominated",basis="feasible_radius",radius=r)
            if any(violation(a,p)>0 and violation(b,p)>0
                   for p in (self.radial(a)[3],self.radial(b)[3])):
                continue
            if d==depth:
                gaps.append((a,b))
            else:
                mid=(a+b)/2
                stack.extend(((a,mid,d+1),(mid,b,d+1)))
        return dict(conclusion="unverified" if gaps else "globally_pf",
                    basis="radial_cover",gaps=gaps)

    def bracket(self,*,steps=8,depth=8):
        if type(steps) is not int or not 0<=steps<=30:
            raise ValueError("Invalid subdivision budget")
        if self.rh==1:
            return dict(status="unit_curve",trials=[])
        trials=[]
        def probe(z):
            record=self.classify(z,depth=depth)
            trials.append((z,record))
            return record["conclusion"]
        if probe(F(0))!="dominated":
            return dict(status="unverified",trials=trials)
        top=probe(F(1))
        if top=="dominated":
            return dict(status="empty",trials=trials)
        if top!="globally_pf":
            return dict(status="unverified",trials=trials)
        lo,hi=F(0),F(1)
        for _ in range(steps):
            mid=(lo+hi)/2
            c=probe(mid)
            if c=="dominated":
                lo=mid
            elif c=="globally_pf":
                hi=mid
            else:
                break
        return dict(status="bracketed",threshold=(lo,hi),trials=trials)
