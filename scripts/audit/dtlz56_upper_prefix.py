# SPDX-License-Identifier: GPL-3.0-or-later
"""Exact interval classifier for the upper-prefix, arbitrary-terminal family."""
from fractions import Fraction as F

from .dtlz56_general_interval_cover import original_squared_caps
from .dtlz56_implicit_radial_cover import w_bounds
from .dtlz56_rational_interval import _as_exact_fraction


def classify_upper_prefix(decision, *, problem, m, k, root_bits=56,
                          pi_terms=16, switch_steps=24):
    """Certify the special family; abstain on all other positive-radius shapes."""
    if type(switch_steps) is not int or not 0 <= switch_steps <= 40:
        raise ValueError("Invalid switch budget")
    x = tuple(_as_exact_fraction(v, name="decision") for v in decision)
    (rl,rh), caps = original_squared_caps(
        x, problem=problem,m=m,k=k,root_bits=root_bits,pi_terms=pi_terms)
    if rh == 1:
        return dict(conclusion="globally_pf",basis="unit_radius")
    if rl == 1:
        return dict(conclusion="unverified",basis="radius_unresolved")
    if x[0] == 1 or caps[-1][0] >= 1:
        return dict(conclusion="dominated",basis="unit_last_axis")
    if any(v != 1 for v in x[1:m-2]):
        return dict(conclusion="unverified",basis="outside_family")
    d=m-2
    a,b=caps[:2]
    cl,ch=caps[-1]
    sl,sh=a[0]+b[0],a[1]+b[1]
    hl,hh=min(a[0],b[0]),min(a[1],b[1])
    unit=(1-ch-min(sh*2**(d-1),hh*2**d),
          1-cl-min(sl*2**(d-1),hl*2**d))
    record=dict(unit_violation=unit)
    if unit[1] <= 0:
        return dict(conclusion="dominated",basis="unit_radius_feasible",**record)
    terminal=x[m-2]
    if terminal in (0,F(1,2),1):
        return dict(conclusion="globally_pf" if unit[0]>0 else "unverified",
                    basis="single_branch",**record)
    if hl<=0:
        return dict(conclusion="unverified",basis="switch_ratio_unresolved",**record)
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
    switch=(lo*lo-ch-sh*wh**(d-1),
            hi*hi-cl-sl*wl**(d-1))
    record.update(switch_radius=(lo,hi),switch_w=(wl,wh),
                  switch_violation=switch)
    if switch[1]<=0:
        result="dominated"
    elif unit[0]>0 and switch[0]>0:
        result="globally_pf"
    else:
        result="unverified"
    return dict(conclusion=result,basis="two_branch_switch",**record)
