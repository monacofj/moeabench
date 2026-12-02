# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent fixed-input challenge set and finite coverage diagnostics.

Distances are numerical observations, not outward interval certificates.
The challenge set is not used to select or tune the candidate reference.
"""
from fractions import Fraction as F
from random import Random
from collections import Counter
import numpy as np

from .dtlz56_implicit_radial_cover import classify_implicit, replay_implicit
from .dtlz56_active_degree import max_active_degree


def challenge_set(*, problem,m,k,budget=24,seed=17503,depth=4,
                  root_bits=32,pi_terms=8,dyadic_bits=None):
    rng=Random(seed)
    kw=dict(problem=problem,m=m,k=k,depth=depth,root_bits=root_bits,pi_terms=pi_terms)
    if dyadic_bits is not None:
        kw['dyadic_bits']=dyadic_bits
    seen=set()
    rows=[]
    counts=Counter()
    zero=F(1,2) if problem=="DTLZ5" else F(0)
    tails=(F(5,8),F(7,8)) if problem=="DTLZ5" else (F(1,16),F(1,256))
    def probe(x,label):
        if x in seen:
            return
        seen.add(x)
        record=classify_implicit(x,**kw)
        counts[record["conclusion"]]+=1
        if record["conclusion"]!="unverified":
            assert replay_implicit(x,record,**kw)
        rows.append(dict(decision=x,label=label,certificate=record))
    for i in (1,3,5,7):
        probe((F(i,8),)+(F(1,2),)*(m-2)+(zero,)*k,"unit_curve")
    for j in range(budget):
        inner=[F(rng.choice((0,1,2,3,4)),4) for _ in range(m-2)]
        # Deliberately include both a known high-degree family and mixed
        # faces distinct from the selection pool's ternary representatives.
        if j%2==0:
            inner[0]=F(1)
            inner[-1]=F(j%4==0)
        else:
            for i in rng.sample(range(m-2),2):
                inner[i]=F(1)
        if max_active_degree(inner)<2:
            continue
        outer=F(rng.choice((0,1,2,3)),8)
        tail=tails[j%2]
        probe((outer,*inner,*((tail,)*k)),"positive_radius")
    return dict(configuration=kw,seed=seed,budget=budget,rows=rows,counts=dict(counts))


def finite_distances(reference,targets):
    ref=np.asarray(reference,dtype=float)
    target=np.asarray(targets,dtype=float)
    if ref.ndim!=2 or target.ndim!=2 or ref.shape[1]!=target.shape[1] or not len(ref) or not len(target):
        raise ValueError("Nonempty aligned objective matrices required")
    if not np.isfinite(ref).all() or not np.isfinite(target).all():
        raise ValueError("Nonfinite objective matrix")
    # Raw Euclidean objective units; no reference-dependent normalization.
    nearest=np.sqrt(np.min(np.sum((target[:,None,:]-ref[None,:,:])**2,axis=2),axis=1))
    return dict(n_targets=len(target),max=float(np.max(nearest)),
                mean=float(np.mean(nearest)),median=float(np.median(nearest)),
                nearest=nearest.tolist())


def evaluate_challenge(reference,mop,challenge):
    report={}
    for label in ("unit_curve","positive_radius","all"):
        selected=[r for r in challenge["rows"]
                  if r["certificate"]["conclusion"]=="globally_pf"
                  and (label=="all" or r["label"]==label)]
        if not selected:
            report[label]=dict(status="no_certified_targets",n_targets=0)
            continue
        decisions=np.asarray([r["decision"] for r in selected],dtype=np.float64)
        objectives=mop.evaluation(decisions)["F"]
        report[label]=dict(status="observed",**finite_distances(reference,objectives))
    return report
