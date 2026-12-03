# SPDX-License-Identifier: GPL-3.0-or-later
"""Reusable rational outer threshold for the upper-prefix family."""
from fractions import Fraction as F

from .dtlz56_general_interval_cover import original_squared_caps
from .dtlz56_implicit_radial_cover import w_bounds
from .dtlz56_rational_interval import _as_exact_fraction, _pi_rational_bounds
from .dtlz5_row10_exact_dominance import _trig_bounds


def upper_prefix_threshold(fixed, *, problem, m, k, root_bits=56,
                           pi_terms=16, switch_steps=24):
    """Bound the strict threshold on cos²(theta1), or abstain."""
    if type(m) is not int or m < 4:
        raise ValueError("Upper-prefix threshold requires M>=4")
    if type(switch_steps) is not int or not 0<=switch_steps<=40:
        raise ValueError("Invalid switch budget")
    fixed=tuple(_as_exact_fraction(v,name="decision") for v in fixed)
    x=(F(0),*fixed)
    (rl,rh),caps=original_squared_caps(
        x,problem=problem,m=m,k=k,root_bits=root_bits,pi_terms=pi_terms)
    if rh==1:
        return dict(status="unit_curve")
    if rl==1 or any(v!=1 for v in x[1:m-2]):
        return dict(status="unverified")
    ul,uh=rl*rl,rh*rh
    d=m-2
    a,b=caps[:2]
    sl,sh=a[0]+b[0],a[1]+b[1]
    hl,hh=min(a[0],b[0]),min(a[1],b[1])

    def ratio(rlo,rhi,cl,ch):
        denlo,denhi=ul-ch,uh-cl
        if denlo<=0:
            return None
        return max(F(0),ul-rhi*rhi)/denhi, (uh-rlo*rlo)/denlo

    unit=ratio(F(1),F(1),min(sl*2**(d-1),hl*2**d),
               min(sh*2**(d-1),hh*2**d))
    if unit is None:
        return dict(status="unverified")
    checks=[unit]
    if x[m-2] not in (0,F(1,2),1):
        if hl<=0:
            return dict(status="unverified")
        wl,wh=max(F(2),sl/hh),sh/hl
        lo,hi=F(1),rh
        for _ in range(switch_steps):
            mid=(lo+hi)/2
            ml,mh=w_bounds(mid,pi_terms)
            if mh<wl:
                lo=mid
            elif ml>wh:
                hi=mid
            else:
                break
        switch=ratio(lo,hi,sl*wl**(d-1),sh*wh**(d-1))
        if switch is None:
            return dict(status="unverified")
        checks.append(switch)
    bounds=max(v[0] for v in checks),max(v[1] for v in checks)
    return dict(status="empty" if bounds[0]>=1 else "bounded",
                threshold=bounds, checks=tuple(checks), pi_terms=pi_terms)


def classify_outer_coordinate(outer, record):
    x=_as_exact_fraction(outer,name="outer")
    if not 0<=x<=1:
        raise ValueError("Outer coordinate outside [0,1]")
    if record["status"]=="unit_curve":
        return "globally_pf"
    if record["status"]=="empty":
        return "dominated"
    if record["status"]!="bounded":
        return "unverified"
    if x==0:
        zl=zh=F(1)
    elif x==1:
        zl=zh=F(0)
    else:
        a,b=_trig_bounds(x/2,_pi_rational_bounds(record["pi_terms"]),sine=False)
        zl,zh=max(F(0),a)**2,min(F(1),b)**2
    lo,hi=record["threshold"]
    if zl>hi:
        return "globally_pf"
    if zh<=lo:
        return "dominated"
    return "unverified"
