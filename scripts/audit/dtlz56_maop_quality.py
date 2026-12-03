# SPDX-License-Identifier: GPL-3.0-or-later
"""Bounded MaOP quality observations; no continuous coverage certification."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.spatial import cKDTree
from moeabench.mops import DTLZ5, DTLZ6
from .dtlz56_fast_sufficient import select_proposals
from .dtlz56_constructive_coverage import challenge_set,evaluate_challenge
from .dtlz56_implicit_batch_audit import audit_decisions
from .dtlz56_paired_gt_evidence import audit_paired_candidate
from .dtlz56_outer_survey import encode


def spacing(f):
    if len(f)<2:
        return dict(status="insufficient_rows",rows=len(f))
    d=cKDTree(f).query(f,k=2)[0][:,1]
    mean=float(d.mean())
    return dict(status="observed",rows=len(f),minimum=float(d.min()),
                median=float(np.median(d)),mean=mean,maximum=float(d.max()),
                cv=float(d.std()/mean) if mean>0 else None)


def main():
    for name,cls in (("DTLZ5",DTLZ5),("DTLZ6",DTLZ6)):
        for m in (20,40):
            mop=cls(M=m,K=1)
            # Small exact challenge budget: high-dimensional rational
            # arithmetic is expensive. Report the actual certified count.
            target=challenge_set(problem=name,m=m,k=1,budget=4,seed=17551,
                                 depth=2,root_bits=24,pi_terms=6)
            for n in (128,2000):
                start=perf_counter()
                x=select_proposals(mop,n)
                elapsed=perf_counter()-start
                f=mop.evaluation(x)["F"]
                assert x.shape==(n,m) and f.shape==(n,m)
                assert len(np.unique(f,axis=0))==n
                # Audit both anchors and positive-radius points; a
                # fixed small subset is deliberately not all-row evidence.
                ids=np.array([0,n-1]) if n==128 else np.array([n//2,n-1])
                audit=audit_decisions(x[ids],problem=name,m=m,k=1,
                                     depth=4,root_bits=32,pi_terms=8)
                alignment=audit_paired_candidate(x[ids],f[ids],problem=name,m=m,k=1,tolerance=1e-9)
                assert alignment["independent_objective_alignment"]=="pass"
                unit=np.all(x[:,m-1:]==(.5 if name=="DTLZ5" else 0.),axis=1)
                coverage=evaluate_challenge(f,mop,target)
                quality=dict(unit=spacing(f[unit]),positive=spacing(f[~unit]))
                record=dict(problem=name,M=m,K=1,n=n,generation_seconds=elapsed,
                    matrix_bytes=x.nbytes+f.nbytes,distinct_rows=len(np.unique(f,axis=0)),
                    audit=audit,audit_indices=ids.tolist(),alignment=alignment,
                    challenge=target,coverage=coverage,spacing=quality,
                    continuous_coverage="unverified",all_rows_certified=False)
                stem=f"gt175-maop-{name}-M{m}-n{n}"
                np.savez_compressed(stem+".npz",decisions=x,objectives=f)
                Path(stem+".json").write_text(json.dumps(record,default=encode,
                    indent=2,allow_nan=False),encoding="utf-8")
                print("MaOP quality:",name,m,n,elapsed,audit["counts"],
                      "coverage",coverage["all"]["max"],coverage["all"]["mean"],
                      "positive_targets",coverage["positive_radius"]["n_targets"],
                      "spacing",quality,flush=True)
                assert not audit["counts"]["dominated"]


if __name__=="__main__":
    main()
