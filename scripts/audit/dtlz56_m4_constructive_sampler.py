# SPDX-License-Identifier: GPL-3.0-or-later
"""Experimental M4 reference sampler; not a production sampling policy."""
import math
from .dtlz56_m4_exact_pf import classify_m4_decision


def sample_m4(problem, k, n, *, grid=12):
    if problem not in ("DTLZ5","DTLZ6") or type(k) is not int or k<1:
        raise ValueError("Invalid problem")
    if type(n) is not int or n<4 or type(grid) is not int or grid<2:
        raise ValueError("Expected n>=4 and grid>=2")
    zero=0.5 if problem=="DTLZ5" else 0.0
    cap=k/4 if problem=="DTLZ5" else k
    def image(x):
        g=sum((v-.5)**2 for v in x[3:]) if problem=="DTLZ5" else sum(v**.1 for v in x[3:])
        r=1+g
        a=math.pi*x[0]/2
        b,c=(math.pi*(1+2*g*v)/(4*r) for v in x[1:3])
        return (r*math.cos(a)*math.cos(b)*math.cos(c),
                r*math.cos(a)*math.cos(b)*math.sin(c),
                r*math.cos(a)*math.sin(b),r*math.sin(a))
    pool=[]
    def add(x):
        cert=classify_m4_decision(x,problem=problem,k=k)
        if cert["conclusion"]=="globally_pf":
            pool.append((x,image(x),cert))
    for j in range(grid+1):
        add((j/grid,1.,1.)+(zero,)*k)
    anchors=[0,grid]
    for i in range(1,grid+1):
        g=cap*i/grid
        r=1+g
        beta=math.sin(math.pi/(4*r))**2
        cmax=math.sqrt(max(0.,(1-4*r*r*beta**2)/(1-4*beta**2)))
        tail=.5+math.sqrt(g/k) if problem=="DTLZ5" else (g/k)**10
        for side in (0.,1.):
            for j in range(grid):
                c=cmax*j/grid
                x=(2*math.asin(c/r)/math.pi,1.,side)+(tail,)*k
                add(x)
    if len(pool)<n:
        raise ValueError("Insufficient certified candidates; increase grid")
    selected=anchors[:]
    # Include one certified positive-g candidate on each symmetric branch.
    for side in (0.,1.):
        ids=[i for i,(x,_,_) in enumerate(pool) if i>grid and x[2]==side]
        if not ids:
            raise ValueError("Missing certified positive-g branch")
        selected.append(max(ids,key=lambda i:(min(math.dist(pool[i][1],pool[j][1]) for j in selected),-i)))
    nearest=[min(math.dist(p[1],pool[j][1]) for j in selected) for p in pool]
    while len(selected)<n:
        i=max((i for i in range(len(pool)) if i not in selected),key=lambda i:(nearest[i],-i))
        selected.append(i)
        nearest=[min(d,math.dist(p[1],pool[i][1])) for d,p in zip(nearest,pool)]
    return {"decisions":[pool[i][0] for i in selected],
            "objectives_approximate":[pool[i][1] for i in selected],
            "certificates":[pool[i][2] for i in selected],
            "certified_pool_size":len(pool),"grid":grid,
            "scientific_certification":"unverified"}
