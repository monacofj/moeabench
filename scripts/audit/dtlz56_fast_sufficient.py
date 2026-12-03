# SPDX-License-Identifier: GPL-3.0-or-later
"""Vectorized sufficient-condition proposals; research, not a certified sampler."""
import numpy as np
from scipy.stats import qmc


def sufficient_pool(mop,n_points,*,seed=17531,batch_factor=8):
    """Return proposals satisfying strict source-active unit-radius exclusion.

    The exact-real criterion is sufficient, not necessary. Floating-point
    evaluation is a proposal filter, not an outward-rounded certificate.
    """
    m=mop.M
    k=mop.N-m+1
    name=type(mop).__name__
    if m<4 or k<1 or name not in ("DTLZ5","DTLZ6") or n_points<1:
        raise ValueError("Invalid configuration")
    count=max(256,batch_factor*n_points)
    u=qmc.Sobol(d=m,seed=seed,scramble=True).random_base2(int(np.ceil(np.log2(count))))[:count]
    x=np.full((count,mop.N),.5 if name=="DTLZ5" else 0.)
    # Threshold derivation requires unscaled inner caps at outer x1=0.
    # DTLZ5 tail initialization is 0.5, not the outer angle.
    x[:,0]=0.
    x[:,1:m-1]=u[:,2:m]
    # Every proposed positive-radius shape has an outer upper endpoint
    # and a strictly inner endpoint. Additional endpoints explore
    # higher active polynomial degrees.
    rng=np.random.default_rng(seed)
    for j in range(count):
        i,h=sorted(rng.choice(m-2,2,replace=False))
        x[j,1+i]=1.
        x[j,1+h]=float(rng.integers(2))
        if j%4==0:
            x[j,1:m-1]=1.
            x[j,m-2]=float(rng.integers(2))
        elif j%4==1:
            mask=rng.random(m-2)<.5
            x[j,1:m-1][mask]=1.
    frac=np.maximum(u[:,1],1e-5)
    x[:,m-1:]=(.5+.5*np.sqrt(frac) if name=="DTLZ5" else frac**10)[:,None]
    g=np.sum((x[:,m-1:]-.5)**2,axis=1) if name=="DTLZ5" else np.sum(x[:,m-1:]**.1,axis=1)
    U=(1+g)**2
    f=np.asarray(mop.evaluation(x)["F"],dtype=float)
    if not np.allclose(f[:,-1],0.,rtol=0.,atol=1e-14) or not np.allclose(np.sum(f[:,:-1]**2,axis=1),U,rtol=1e-12,atol=1e-14):
        raise ArithmeticError("Outer-zero source capacity premise violated")
    caps=f[:,:-1]**2
    C=caps[:,0].copy()
    for j in range(1,m-1):
        a=caps[:,j]
        pos=x[:,m-1-j]
        C=np.minimum(C+a,np.where(pos==1,2*C,np.inf))
        C=np.minimum(C,np.where(pos==0,2*a,np.inf))
    denominator=U-C
    with np.errstate(divide="ignore",invalid="ignore"):
        threshold=(U-1)/denominator
    # Margin avoids cancellation near the boundary; not a proof of
    # floating-point error bounds. Exact oracle validates actual rows.
    good=np.isfinite(threshold)&(denominator>0)&(threshold>=0)&(threshold<1-1e-8)
    x=x[good]
    threshold=threshold[good]
    x[:,0]=(2/np.pi)*np.arccos(np.sqrt(threshold))*u[good,0]*(1-1e-6)
    return x


def select_proposals(mop,n_points,*,seed=17531):
    if n_points<1:
        raise ValueError("Invalid budget")
    n_curve=min(n_points,max(2,int(2*np.sqrt(n_points))))
    anchors=np.full((n_curve,mop.N),.5 if type(mop).__name__=="DTLZ5" else 0.)
    anchors[:,0]=np.linspace(0,1,n_curve)
    anchors[:,1:mop.M-1]=.5
    if n_curve==n_points:
        return anchors
    x=sufficient_pool(mop,n_points,seed=seed)
    f=np.asarray(mop.evaluation(x)["F"],dtype=float)
    _,idx=np.unique(f,axis=0,return_index=True)
    x,f=x[idx],f[idx]
    if len(x)<n_points-n_curve:
        raise RuntimeError("Insufficient sufficient-condition proposals")
    near=np.full(len(x),np.inf)
    for a in mop.evaluation(anchors)["F"]:
        near=np.minimum(near,np.sum((f-a)**2,axis=1))
    selected=[]
    for _ in range(n_points-n_curve):
        j=int(np.argmax(near))
        selected.append(j)
        near=np.minimum(near,np.sum((f-f[j])**2,axis=1))
        near[selected]=-1.
    return np.vstack((anchors,x[selected]))
