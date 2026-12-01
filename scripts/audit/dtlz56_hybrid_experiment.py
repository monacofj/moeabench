# SPDX-License-Identifier: GPL-3.0-or-later
"""Bounded hybrid research experiment with separate steering and test targets."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from moeabench.mops import DTLZ5, DTLZ6
from moeabench.mops._dtlz56_front import scalarized_candidate, decision_vector
from .dtlz56_fast_sufficient import select_proposals
from .dtlz56_constructive_coverage import challenge_set, evaluate_challenge
from .dtlz56_implicit_batch_audit import audit_decisions
from .dtlz56_paired_gt_evidence import audit_paired_candidate
from .dtlz56_outer_survey import encode
from .compare_external_gt import compare, describe


def refine(mop, x, steering, *, budget=12):
    """Try scalarized rays at poorly covered steering targets; reject unproved rows."""
    name=type(mop).__name__
    m,k=mop.M,mop.N-mop.M+1
    f=np.asarray(mop.evaluation(x)["F"])
    targets=np.asarray([r["decision"] for r in steering["rows"]
                        if r["certificate"]["conclusion"]=="globally_pf"],dtype=float)
    t=mop.evaluation(targets)["F"]
    attempts=[]
    available=np.ones(len(t),dtype=bool)
    for _ in range(min(budget,len(t))):
        gap=np.min(np.linalg.norm(t[:,None,:]-f[None,:,:],axis=2),axis=1)
        j=int(np.argmax(np.where(available,gap,-np.inf)))
        available[j]=False
        w=np.maximum(t[j],1.01e-7*np.max(t[j]))
        record=dict(target=j,gap=float(gap[j]))
        try:
            candidate=scalarized_candidate(w,k/4 if name=="DTLZ5" else float(k),
                                           abs_tol=1e-5,max_nodes=12000)
            y=decision_vector(candidate,M=m,K=k,problem=name)
        except (RuntimeError,ArithmeticError,ValueError) as exc:
            attempts.append(dict(record,status="solver_failure",reason=str(exc)))
            continue
        audit=audit_decisions([y],problem=name,m=m,k=k,depth=4,root_bits=32,pi_terms=8)
        record["audit"]=audit
        if not audit["all_rows_pf"]:
            attempts.append(dict(record,status="rejected_membership"))
            continue
        fy=mop.evaluation(y[None,:])["F"][0]
        if np.any(np.all(f==fy,axis=1)):
            attempts.append(dict(record,status="duplicate"))
            continue
        # Keep cardinality and protect the two unit-curve endpoints.
        # Evaluate replacement against steering only, never test targets.
        trial_f=np.vstack((f,fy))
        distances=np.linalg.norm(t[:,None,:]-trial_f[None,:,:],axis=2)
        old=(float(np.max(gap)),float(np.mean(gap)))
        best=old
        victim=None
        for i in range(1,len(x)):
            if np.linalg.norm(f[i])<=1+1e-12:
                continue
            d=distances.copy()
            d[:,i]=np.inf
            nearest=d.min(axis=1)
            score=(float(nearest.max()),float(nearest.mean()))
            if score<best:
                best,victim=score,i
        if victim is None:
            attempts.append(dict(record,status="no_steering_improvement"))
            continue
        x=x.copy()
        x[victim]=y
        f=trial_f[:-1].copy()
        f[victim]=fy
        attempts.append(dict(record,status="accepted",replaced=victim,
                             steering_before=old,steering_after=best))
    return x,attempts


def main():
    for name,cls in (("DTLZ5",DTLZ5),("DTLZ6",DTLZ6)):
        for m in (5,6):
            mop=cls(M=m,K=1)
            initial=select_proposals(mop,32)
            steering=challenge_set(problem=name,m=m,k=1,budget=32,seed=17541)
            start=perf_counter()
            final,attempts=refine(mop,initial,steering)
            elapsed=perf_counter()-start
            # Test targets generated only after selection.
            test=challenge_set(problem=name,m=m,k=1,budget=48,seed=17543)
            a=mop.evaluation(initial)["F"]
            b=mop.evaluation(final)["F"]
            assert len(np.unique(b,axis=0))==32
            audit=audit_decisions(final,problem=name,m=m,k=1,depth=4,root_bits=32,pi_terms=8)
            alignment=audit_paired_candidate(final,b,problem=name,m=m,k=1,tolerance=1e-9)
            assert alignment["independent_objective_alignment"]=="pass"
            reports={}
            for key,f in (("initial",a),("hybrid",b)):
                reports[key]=dict(geometry=describe(f),coverage=evaluate_challenge(f,mop,test))
                r=reports[key]["coverage"]["all"]
                print("Hybrid coverage:",name,m,key,r["max"],r["mean"],flush=True)
            counts={s:sum(r["status"]==s for r in attempts) for s in sorted({r["status"] for r in attempts})}
            print("Hybrid audit:",name,m,elapsed,counts,audit["counts"],flush=True)
            stem=f"gt175-hybrid-{name}-M{m}"
            np.savez_compressed(stem+".npz",initial_x=initial,initial_f=a,final_x=final,final_f=b)
            Path(stem+".json").write_text(json.dumps(dict(steering=steering,test=test,attempts=attempts,
                elapsed_seconds=elapsed,reports=reports,audit=audit,alignment=alignment),
                default=encode,indent=2,allow_nan=False),encoding="utf-8")
            assert audit["all_rows_pf"]


if __name__=="__main__":
    main()
