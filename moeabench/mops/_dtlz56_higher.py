# SPDX-License-Identifier: GPL-3.0-or-later
"""Higher-M constructive finite references, numerically filtered.

Exact-real sufficient condition; independent row and coverage audits remain
necessary. No research imports or implicit caching.
"""
import numpy as np
from scipy.stats import qmc
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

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


def select(mop, anchors, pool, n):
    """Original raw-distance maximin policy with fixed unit-curve anchors."""
    f = np.asarray(mop.evaluation(pool)["F"], dtype=float)
    af = np.asarray(mop.evaluation(anchors)["F"], dtype=float)
    _, idx = np.unique(f, axis=0, return_index=True)
    pool, f = pool[idx], f[idx]
    near = np.full(len(f), np.inf)
    for a in af:
        near = np.minimum(near, np.sum((f-a)**2, axis=1))
    near[near == 0] = -1
    selected = []
    for _ in range(n-len(anchors)):
        j = int(np.argmax(near))
        if near[j] <= 0:
            raise ArithmeticError("Insufficient distinct candidate images")
        selected.append(j)
        near = np.minimum(near, np.sum((f-f[j])**2, axis=1))
        near[selected] = -1
    return np.vstack((anchors, pool[selected]))


def refine(mop, initial, pool, targets, n_anchors, steps=16):
    """Improve both finite steering metrics by bounded deterministic swaps.

    No target can enter the reference unless it is already in the same
    proposal pool. The unit anchors and reference cardinality are fixed.
    """
    if len(targets) == 0:
        raise ValueError("Nonempty steering targets required")
    x = initial.copy()
    f = np.asarray(mop.evaluation(x)["F"], dtype=float)
    pf = np.asarray(mop.evaluation(pool)["F"], dtype=float)
    _, idx = np.unique(pf, axis=0, return_index=True)
    pool, pf = pool[idx], pf[idx]
    tree = cKDTree(pf)
    history = []
    for _ in range(steps):
        d = cdist(targets, f)
        order = np.argsort(d, axis=1, kind="stable")[:, :2]
        nearest = d[np.arange(len(d)), order[:, 0]]
        second = d[np.arange(len(d)), order[:, 1]]
        old = (float(nearest.max()), float(nearest.mean()))
        without = np.where(order[:, 0, None] == np.arange(len(x))[None, :],
                           second[:, None], nearest[:, None])
        worst = np.argsort(-nearest, kind="stable")[:8]
        candidates = np.unique(tree.query(targets[worst], k=min(4, len(pool)))[1])
        occupied = set(map(tuple, f))
        best = old
        pair = None
        for j in candidates:
            if tuple(pf[j]) in occupied:
                continue
            trial = np.minimum(without, cdist(targets, pf[j:j+1]))
            mx, mn = trial.max(axis=0), trial.mean(axis=0)
            for i in range(n_anchors, len(x)):
                score = (float(mx[i]), float(mn[i]))
                # Strict lexicographic improvement, neither measure worsens.
                if score < best and score[0] <= old[0] and score[1] <= old[1]:
                    best, pair = score, (i, int(j))
        if pair is None:
            break
        i, j = pair
        x[i], f[i] = pool[j], pf[j]
        history.append(dict(replaced=i, proposal=j, before=old, after=best))
    return x, history



def sample_higher_ps(mop, n):
    problem, m = type(mop).__name__, mop.M
    count = min(n, max(2, int(2*np.sqrt(n))))
    anchors = np.full((count, mop.N), .5 if problem == "DTLZ5" else 0.)
    anchors[:, 0] = np.linspace(0, 1, count)
    anchors[:, 1:m-1] = .5
    if count == n:
        return anchors
    pool = np.vstack((sufficient_pool(mop, n, batch_factor=8),
                      sufficient_pool(mop, n, batch_factor=64)))
    x = select(mop, anchors, pool, n)
    if problem == "DTLZ6" and m == 10:
        from ._dtlz56_proof.dtlz56_constructive_coverage import challenge_set
        steering = challenge_set(problem=problem, m=m, k=mop.N-m+1,
                                 budget=192, seed=17711, dyadic_bits=64)
        rows = [r["decision"] for r in steering["rows"]
                if r["label"] == "positive_radius" and
                r["certificate"]["conclusion"] == "globally_pf"]
        if len(rows) >= 16:
            t = mop.evaluation(np.asarray(rows, dtype=float))["F"]
            x, _ = refine(mop, x, pool, t, count)
    return x
