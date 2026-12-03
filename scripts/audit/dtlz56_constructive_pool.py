# SPDX-License-Identifier: GPL-3.0-or-later
"""Bounded research-only constructive candidate generator.

Each returned binary64 decision passes the general source-bound membership
verifier. This is a certified subset, not a complete-front reference.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from time import perf_counter

import numpy as np

from .dtlz56_active_degree import max_active_degree
from .dtlz56_outer_scale import OuterScaleVerifier
from .dtlz56_implicit_radial_cover import classify_implicit, replay_implicit


def constructive_pool(*,problem,m,k,shape_budget=12,depth=4,
                      root_bits=32,pi_terms=8,enriched=False):
    if problem not in ("DTLZ5","DTLZ6") or m<4 or k<1 or shape_budget<1:
        raise ValueError("Invalid constructive pool configuration")
    kw=dict(problem=problem,m=m,k=k,root_bits=root_bits,pi_terms=pi_terms)
    start=perf_counter()
    zero=F(1,2) if problem=="DTLZ5" else F(0)
    tails=(F(3,4),F(1)) if problem=="DTLZ5" else (F(1,1024),F(1))
    if enriched:
        tails=(F(9,16),F(11,16),F(13,16),F(15,16),F(1)) if problem=="DTLZ5" else (F(1,1048576),F(1,4096),F(1,64),F(1,4),F(1))
    candidates=[]
    counts=Counter()
    seen=set()

    def accept(x):
        # All proposed coordinates are dyadic; nevertheless bind proofs
        # to the exact binary64 representation, not the conceptual input.
        x=tuple(F.from_float(float(v)) for v in x)
        if x in seen:
            return
        seen.add(x)
        cert=classify_implicit(x,depth=depth,**kw)
        counts[cert["conclusion"]]+=1
        if cert["conclusion"]=="globally_pf":
            assert replay_implicit(x,cert,depth=depth,**kw)
            candidates.append(dict(decision=x,certificate=cert))

    for x1 in (F(0),F(1,4),F(1,2),F(3,4),F(1)):
        accept((x1,)+(F(1,2),)*(m-2)+(zero,)*k)

    # Deterministic bounded shape enumeration. Order favors several
    # active upper faces but includes lower and interior representatives.
    # It deliberately does not claim coverage of all strata.
    shapes=[]
    for prefix in product((F(1),F(0),F(1,2)),repeat=m-3):
        for terminal in (F(0),F(1,2)):
            inner=(*prefix,terminal)
            if max_active_degree(inner)>=2:
                shapes.append(inner)
                if len(shapes)>=(max(1,shape_budget//3) if enriched else shape_budget):
                    break
        if len(shapes)>=shape_budget:
            break
    if enriched:
        # Cover different ordered endpoint-pair strata before spending
        # further budget on variations within a single stratum.
        diverse=[]
        for j in range(1,m-2):
            for i in range(j):
                for side in (F(0),F(1)):
                    inner=[F(1,2)]*(m-2)
                    inner[i]=F(1)
                    inner[j]=side
                    diverse.append(tuple(inner))
        # Include interior variations and the original high-degree shapes.
        extra=[]
        for inner in diverse:
            for i,v in enumerate(inner):
                if v==F(1,2):
                    for w in (F(1,4),F(3,4)):
                        extra.append(inner[:i]+(w,)+inner[i+1:])
        shapes=list(dict.fromkeys(shapes+diverse+extra))[:shape_budget]
        for i in (1,3,5,7):
            accept((F(i,8),)+(F(1,2),)*(m-2)+(zero,)*k)
    shape_counts=Counter()
    for inner in shapes:
        for tail in tails:
            fixed=(*inner,*((tail,)*k))
            verifier=OuterScaleVerifier(fixed,**kw)
            bracket=verifier.bracket(steps=3,depth=depth)
            shape_counts[bracket["status"]]+=1
            if bracket["status"]!="bracketed":
                continue
            _,hi=bracket["threshold"]
            # Use the threshold only to propose angles. The actual
            # binary64 decision must independently pass membership.
            limit=2*np.arccos(np.sqrt(float(hi)))/np.pi
            for share in (0.,.5,.9):
                outer=F.from_float(float(limit*share))
                accept((outer,*fixed))
                # Restore reflected terminal endpoints/interior shapes.
                reflected=(*inner[:-1],1-inner[-1],*((tail,)*k))
                accept((outer,*reflected))
    return dict(configuration=dict(kw,depth=depth,shape_budget=shape_budget,enriched=enriched),
                candidates=candidates,proposal_counts=dict(counts),
                shape_counts=dict(shape_counts),elapsed_seconds=perf_counter()-start,
                continuous_front_coverage="unverified")


def select_reference(pool,n_points,mop):
    """Deterministic objective farthest-first selection; never pad or duplicate."""
    if type(n_points) is not int or n_points<2:
        raise ValueError("Invalid reference size")
    rows=pool["candidates"]
    if len(rows)<n_points:
        raise RuntimeError("Insufficient certified distinct decisions")
    x=np.asarray([r["decision"] for r in rows],dtype=np.float64)
    f=np.asarray(mop.evaluation(x)["F"],dtype=np.float64)
    if not np.isfinite(f).all():
        raise ArithmeticError("Nonfinite objective image")
    # Eliminate identical objective rows before selecting.
    _,unique=np.unique(f,axis=0,return_index=True)
    unique=np.sort(unique)
    if len(unique)<n_points:
        raise RuntimeError("Insufficient distinct objective images")
    scale=np.maximum(np.ptp(f[unique],axis=0),1e-12)
    chosen=[0,4] if n_points>=2 else [0]
    if not set(chosen).issubset(set(unique)):
        raise ArithmeticError("Unit-curve anchors missing")
    distance=np.min(np.sum(((f[:,None,:]-f[chosen][None,:,:])/scale)**2,axis=2),axis=1)
    eligible=np.zeros(len(f),dtype=bool)
    eligible[unique]=True
    eligible[chosen]=False
    while len(chosen)<n_points:
        idx=int(np.argmax(np.where(eligible,distance,-np.inf)))
        chosen.append(idx)
        eligible[idx]=False
        distance=np.minimum(distance,np.sum(((f-f[idx])/scale)**2,axis=1))
    return x[chosen],f[chosen],chosen
