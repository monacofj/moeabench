# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare rigorous continuous bounds for initial and hybrid references."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .dtlz56_continuous_superset import covering_upper, covering_lower
from .dtlz56_constructive_coverage_experiment import decode
from .compare_external_gt import digest
from .dtlz56_constructive_coverage import challenge_set, evaluate_challenge
from .dtlz56_paired_gt_evidence import audit_paired_candidate
from moeabench.mops import DTLZ6
from .dtlz56_outer_survey import encode
from .dtlz56_implicit_batch_audit import audit_decisions


def repair_reference(initial, hybrid, witnesses):
    """Fixed-cardinality repair with certified proposals and separate test seed."""
    mop=DTLZ6(M=6,K=1)
    x=np.asarray(hybrid,dtype=np.float64).copy()
    candidates=np.asarray(witnesses,dtype=float)
    f=mop.evaluation(x)["F"]
    # Previous held-out challenges are now historical evidence, not fresh tests.
    steering=challenge_set(problem="DTLZ6",m=6,k=1,budget=32,seed=17561)
    steering_x=np.asarray([r["decision"] for r in steering["rows"]
                          if r["certificate"]["conclusion"]=="globally_pf"],
                          dtype=np.float64).reshape(-1,mop.N)
    parts=[mop.evaluation(np.asarray(initial,dtype=np.float64))["F"],
           f.copy(),mop.evaluation(candidates)["F"]]
    if len(steering_x):
        parts.append(mop.evaluation(steering_x)["F"])
    t=np.vstack(parts)
    assert t.dtype==np.float64 and np.isfinite(t).all()
    attempts=[]
    for y in candidates:
        fy=mop.evaluation(y[None,:])["F"][0]
        if np.any(np.all(f==fy,axis=1)):
            continue
        old=np.linalg.norm(t[:,None,:]-f[None,:,:],axis=2).min(axis=1)
        best=(float(old.max()),float(old.mean()))
        victim=None
        d=np.linalg.norm(t[:,None,:]-np.vstack((f,fy))[None,:,:],axis=2)
        for i in range(len(x)):
            if np.linalg.norm(f[i])<=1+1e-12:
                continue
            trial=d.copy()
            trial[:,i]=np.inf
            near=trial.min(axis=1)
            score=(float(near.max()),float(near.mean()))
            if score<best:
                best,victim=score,i
        if victim is not None:
            x[victim]=y
            f[victim]=fy
            attempts.append(dict(replaced=victim,score=best))
    audit=audit_decisions(x,problem="DTLZ6",m=6,k=1,depth=4,root_bits=40,pi_terms=8)
    assert audit["all_rows_pf"]
    assert len(np.unique(f,axis=0))==len(initial)==len(hybrid)
    alignment=audit_paired_candidate(x,f,problem="DTLZ6",m=6,k=1,tolerance=1e-9)
    assert alignment["independent_objective_alignment"]=="pass"
    # Same rigorous continuous proof, independent of the selection heuristic.
    start=perf_counter()
    report=covering_upper(x,problem="DTLZ6",m=6,k=1,splits=1024,
                          multiple_radii=True,geometric_split=True,outer_restrict=True,
                          local_prune=True,witness_search=True,dyadic_bits=40,
                          checkpoints=(256,512,1024))
    report["seconds"]=perf_counter()-start
    fresh=challenge_set(problem="DTLZ6",m=6,k=1,budget=48,seed=17563)
    targets=[r["decision"] for r in fresh["rows"]
             if r["certificate"]["conclusion"]=="globally_pf"]
    report.update(covering_lower(x,targets+list(witnesses),problem="DTLZ6",m=6,k=1))
    assert report["squared_lower"]<=report["squared_upper"]
    comparisons={key:evaluate_challenge(mop.evaluation(ref)["F"],mop,fresh)
                 for key,ref in (("initial",initial),("hybrid",hybrid),("repaired",x))}
    print("Certified repair:",len(attempts),float(report["lower"]),float(report["upper"]),
          report["seconds"],{key:(v["all"]["max"],v["all"]["mean"])
                             for key,v in comparisons.items()},flush=True)
    np.savez_compressed("gt175-repair-DTLZ6-M6.npz",decisions=x,objectives=f)
    return dict(report=report,attempts=attempts,audit=audit,alignment=alignment,
                fresh=fresh,comparisons=comparisons,decision_digest=digest(x))


def main():
    for problem in ("DTLZ5","DTLZ6"):
        for m in (5,6):
            stem=f"gt175-hybrid-{problem}-M{m}"
            reports={}
            witnesses=[]
            evidence=json.loads(Path(stem+'.json').read_text(),object_hook=decode)
            targets=[r['decision'] for r in evidence['test']['rows']
                     if r['certificate']['conclusion']=='globally_pf']
            with np.load(stem+".npz",allow_pickle=False) as data:
                for method,key in (("initial","initial_x"),("hybrid","final_x")):
                    start=perf_counter()
                    r=covering_upper(data[key],problem=problem,m=m,k=1,
                                     splits=1024,multiple_radii=True,geometric_split=True,
                                     outer_restrict=True,local_prune=True,witness_search=True,
                                     dyadic_bits=40,checkpoints=(256,512,1024))
                    r["seconds"]=perf_counter()-start
                    # Probe the worst remaining boxes, without treating
                    # their midpoint classification as a cell certificate.
                    probes=[]
                    for item in r["worst_cells"]:
                        cell=item["cell"]
                        radius,*angles=[float((a+b)/2) for a,b in cell]
                        g=max(0.,radius-1.)
                        tail=.5+np.sqrt(g) if problem=="DTLZ5" else g**10
                        probes.append([*angles,min(1.,tail)])
                    audit=audit_decisions(probes,problem=problem,m=m,k=1,
                                          depth=4,root_bits=40,pi_terms=8)
                    r["worst_cell_probe_audit"]=audit
                    certified=[row["decision"] for row in audit["rows"]
                               if row["certificate"]["conclusion"]=="globally_pf"]
                    witnesses.extend(certified)
                    r.update(covering_lower(data[key],targets+certified,problem=problem,m=m,k=1))
                    print("Worst cell probe audit:",problem,m,method,audit["counts"],
                          [row["certificate"].get("basis") for row in audit["rows"]],flush=True)
                    assert r["squared_lower"]<=r["squared_upper"]
                    r["decision_digest"]=digest(data[key])
                    r["bracket_width"]=r["upper"]-r["lower"]
                    reports[method]=r
                    print("Hybrid witness bracket:",problem,m,method,float(r["upper"]),
                          r["pruned_cells"],r["seconds"],float(r["lower"]),
                          {k:float(v) for k,v in r["checkpoints"].items()},flush=True)
                    print("Worst cell:",problem,m,method,
                          [[float(a),float(b)] for a,b in r["worst_cells"][0]["cell"]],flush=True)
                if problem=="DTLZ6" and m==6 and witnesses:
                    reports["repaired"]=repair_reference(data["initial_x"],data["final_x"],witnesses)
            Path(f"gt175-hybrid-bound-{problem}-M{m}.json").write_text(
                json.dumps(reports,default=encode,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
