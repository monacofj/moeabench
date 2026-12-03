# SPDX-License-Identifier: GPL-3.0-or-later
"""Cardinality scaling with common certified targets and continuous bounds."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.spatial import cKDTree
from moeabench.mops import DTLZ5, DTLZ6
from .dtlz56_fast_sufficient import select_proposals
from .dtlz56_constructive_coverage import challenge_set,evaluate_challenge
from .dtlz56_continuous_superset import covering_upper,covering_lower
from .dtlz56_implicit_batch_audit import audit_decisions
from .dtlz56_paired_gt_evidence import audit_paired_candidate
from .dtlz56_outer_survey import encode
from .compare_external_gt import digest


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--problem",choices=("DTLZ5","DTLZ6"),required=True)
    parser.add_argument("--m",type=int,choices=(10,20,40),required=True)
    args=parser.parse_args()
    for name,cls in ((args.problem,{"DTLZ5":DTLZ5,"DTLZ6":DTLZ6}[args.problem]),):
        for m in (args.m,):
            mop=cls(M=m,K=1)
            # Common independent targets, not used by the generator.
            reports={}
            for n in (128,):
                start=perf_counter()
                x=select_proposals(mop,n)
                generation=perf_counter()-start
                f=np.asarray(mop.evaluation(x)["F"],dtype=float)
                assert len(np.unique(f,axis=0))==n
                # Persist each chunk before beginning the next one.
                chunks=[]
                stem=f"gt175-dimensional-full-{name}-M{m}"
                np.savez_compressed(stem+"-source.npz",decisions=x,objectives=f)
                for first in range(0,n,16):
                    part=audit_decisions(x[first:first+16],problem=name,m=m,k=1,
                                         depth=4,root_bits=40,pi_terms=8,dyadic_bits=64)
                    # Retain both records if the accelerated proof is unresolved.
                    fallback=[]
                    for row in part["rows"]:
                        if row["certificate"]["conclusion"]=="unverified":
                            full=audit_decisions([row["decision"]],problem=name,m=m,k=1,
                                                 depth=4,root_bits=40,pi_terms=8)
                            fallback.append(dict(index=row["index"],result=full))
                    chunk=dict(first=first,source_digest=digest(x),fast=part,fallback=fallback)
                    Path(f"{stem}-chunk-{first:03d}.json").write_text(
                        json.dumps(chunk,default=encode,indent=2,allow_nan=False))
                    chunks.append(chunk)
                    print("Dimensional chunk:",name,m,first,part["counts"],
                          part["elapsed_seconds"],len(fallback),flush=True)
                counts={key:0 for key in ("globally_pf","dominated","unverified")}
                for chunk in chunks:
                    overrides={a["index"]:a["result"]["rows"][0]["certificate"]["conclusion"]
                               for a in chunk["fallback"]}
                    for row in chunk["fast"]["rows"]:
                        counts[overrides.get(row["index"],row["certificate"]["conclusion"])]+=1
                audit=dict(counts=counts,all_rows_pf=counts["globally_pf"]==n,chunks=chunks)
                print("Dimensional membership complete:",name,m,counts,
                      "source_digest",digest(x),flush=True)
                assert audit["all_rows_pf"],(name,m,n,counts)
                alignment=audit_paired_candidate(x,f,problem=name,m=m,k=1,tolerance=1e-9)
                assert alignment["independent_objective_alignment"]=="pass"
                challenge=challenge_set(problem=name,m=m,k=1,budget=8,seed=17581,
                                        dyadic_bits=64)
                targets=[r["decision"] for r in challenge["rows"]
                         if r["certificate"]["conclusion"]=="globally_pf"]
                bounds=None
                residual=None
                if m in (10,20,40):
                    start=perf_counter()
                    bounds=covering_upper(x,problem=name,m=m,k=1,splits=4096,
                        multiple_radii=True,geometric_split=True,outer_restrict=True,
                        local_prune=True,witness_search=True,dyadic_bits=40,integer_distance=True,
                        spherical_dot=True,grouped_roots=True,
                        endpoint_prune=True,dyadic_witness=True,
                        checkpoints=(64,128,256,512,1024,2048,4096))
                    bounds["seconds"]=perf_counter()-start
                    print("Dimensional convergence:",name,m,
                          bounds["splits"],bounds["stop_reason"],
                          bounds["remaining_cells"],bounds["pruned_cells"],
                          "initial",bounds["initial_cells"],
                          "endpoint_exclusions",bounds["endpoint_exclusions"],
                          {key: str(value) for key,value in bounds["checkpoints"].items()},
                          flush=True)
                    for index,item in enumerate(bounds["worst_cells"]):
                        print("Dimensional residual cell:",name,m,index,
                              str(item["squared_upper"]),
                              [(str(a),str(b)) for a,b in item["cell"]],flush=True)
                    # Use cell proposals only after the generator is fixed.
                    probes=[]
                    for item in bounds["worst_cells"]:
                        r,*angles=[float((a+b)/2) for a,b in item["cell"]]
                        g=max(0.,r-1.)
                        tail=.5+np.sqrt(g) if name=="DTLZ5" else g**10
                        probes.append([*angles,min(1.,tail)])
                    residual=audit_decisions(probes,problem=name,m=m,k=1,
                        depth=4,root_bits=40,pi_terms=8,dyadic_bits=64)
                    extra=[r["decision"] for r in residual["rows"]
                           if r["certificate"]["conclusion"]=="globally_pf"]
                    baseline=covering_lower(x,targets+extra,problem=name,m=m,k=1,dyadic_bits=64)
                    # Fixed independent extension: do not tune the reference
                    # or replace the original finite challenge.
                    expanded=challenge_set(problem=name,m=m,k=1,budget=64,
                                           seed=17581,dyadic_bits=64)
                    extended=[r["decision"] for r in expanded["rows"]
                              if r["certificate"]["conclusion"]=="globally_pf"]
                    # Probe endpoint-compatible shapes in residual boxes.
                    # Proposals are not assumed feasible or nondominated.
                    rng=np.random.default_rng(17593)
                    proposals=[]
                    for item in bounds["worst_cells"]:
                        cell=item["cell"]
                        for trial in range(16):
                            v=[float(a+(b-a)*float(rng.random())) for a,b in cell]
                            pairs=[(i,j,side) for i in range(2,len(cell))
                                   if cell[i][1]==1
                                   for j in range(i+1,len(cell))
                                   for side in (0,1)
                                   if cell[j][0]<=side<=cell[j][1]]
                            if not pairs:
                                continue
                            i,j,side=pairs[int(rng.integers(len(pairs)))]
                            v[i]=1.
                            v[j]=float(side)
                            g=max(0.,v[0]-1.)
                            tail=.5+np.sqrt(g) if name=="DTLZ5" else g**10
                            proposals.append([*v[1:],min(1.,tail)])
                    if proposals:
                        pf=np.asarray(mop.evaluation(np.asarray(proposals))["F"])
                        order=np.argsort(-cKDTree(f).query(pf,k=1)[0],kind="stable")
                        chosen=np.asarray(proposals)[order[:32]]
                        residual_extended=audit_decisions(chosen,problem=name,m=m,k=1,
                            depth=4,root_bits=40,pi_terms=8,dyadic_bits=64)
                        extended.extend(r["decision"] for r in residual_extended["rows"]
                            if r["certificate"]["conclusion"]=="globally_pf")
                    else:
                        residual_extended=None
                    bounds.update(covering_lower(x,targets+extra+extended,
                        problem=name,m=m,k=1,dyadic_bits=64))
                    assert bounds["squared_lower"]>=baseline["squared_lower"]
                    bounds["baseline_lower"]=baseline
                    Path(stem+"-extended-witnesses.json").write_text(json.dumps(
                        dict(challenge=expanded,residual=residual_extended),
                        default=encode,indent=2,allow_nan=False),encoding="utf-8")
                    print("Dimensional witness extension:",name,m,
                          str(baseline["lower"]),str(bounds["lower"]),
                          baseline["certified_targets"],bounds["certified_targets"],
                          expanded["counts"],flush=True)
                    assert bounds["squared_lower"]<=bounds["squared_upper"]
                common=challenge_set(problem=name,m=m,k=1,budget=64,
                                     seed=17581,dyadic_bits=64)
                for pilot_n in (128,2000):
                    # Bounded matched production pilot at a smaller budget.
                    # Never infer Pareto membership from finite distance metrics.
                    from .compare_external_gt import compare, describe
                    pilot={}
                    matrices={}
                    for label,generate in (
                        ("public",lambda: mop.ps(n_points=pilot_n)),
                        ("constructive",lambda: select_proposals(mop,pilot_n))):
                        try:
                            start=perf_counter()
                            px=np.asarray(generate(),dtype=float)
                            elapsed=perf_counter()-start
                            assert px.shape==(pilot_n,mop.N)
                            pf=np.asarray(mop.evaluation(px)["F"],dtype=float)
                            pa=audit_paired_candidate(px,pf,problem=name,m=m,k=1,tolerance=1e-9)
                            assert pa["independent_objective_alignment"]=="pass"
                            audit_start=perf_counter()
                            parts=[]
                            for first in range(0,pilot_n,128):
                                part=audit_decisions(px[first:first+128],problem=name,m=m,k=1,
                                    depth=4,root_bits=40,pi_terms=8,dyadic_bits=64)
                                parts.append(part)
                                Path(f"{stem}-pilot-{pilot_n}-{label}-chunk-{first}.json").write_text(
                                    json.dumps(part,default=encode,indent=2,allow_nan=False))
                            proof=dict(counts={key:sum(p["counts"].get(key,0) for p in parts)
                                for key in ("globally_pf","dominated","unverified")},parts=parts)
                            audit_seconds=perf_counter()-audit_start
                            matrices[label]=pf
                            np.savez_compressed(f"{stem}-pilot-{pilot_n}-{label}.npz",decisions=px,objectives=pf)
                            pilot[label]=dict(seconds=elapsed,audit_seconds=audit_seconds,counts=proof["counts"],
                                alignment=pa,geometry=describe(pf),
                                finite=evaluate_challenge(pf,mop,common),
                                decision_digest=digest(px))
                            print("Matched scaling:",name,m,pilot_n,label,elapsed,audit_seconds,proof["counts"],
                                  {key:{k:v for k,v in value.items() if k!="nearest"}
                                   for key,value in pilot[label]["finite"].items()},flush=True)
                        except Exception as exc:
                            pilot[label]=dict(error=type(exc).__name__,message=str(exc))
                            print("Matched scaling error:",name,m,pilot_n,label,repr(exc),flush=True)
                    if len(matrices)==2:
                        pilot["pairwise_observational"]=compare(matrices["public"],matrices["constructive"])
                    Path(f"{stem}-matched-pilot-{pilot_n}.json").write_text(json.dumps(
                        dict(n=pilot_n,challenge=common,results=pilot),
                        default=encode,indent=2,allow_nan=False),encoding="utf-8")
                finite=evaluate_challenge(f,mop,challenge)
                spacing={}
                unit=np.linalg.norm(f,axis=1)<=1+1e-12
                for label,subset in (("unit",f[unit]),("positive",f[~unit])):
                    if len(subset)<2:
                        spacing[label]={"count":len(subset),"mean":None,"cv":None}
                        continue
                    d=cKDTree(subset).query(subset,k=2)[0][:,1]
                    spacing[label]={"count":len(subset),"mean":float(d.mean()),
                        "cv":float(d.std()/d.mean())}
                reports[str(n)]=dict(bounds=bounds,audit=audit,alignment=alignment,
                    finite=finite,spacing=spacing,residual=residual,
                    generation_seconds=generation,decision_digest=digest(x))
                print("Dimensional full audit:",name,m,n,
                      None if bounds is None else float(bounds["lower"]),
                      None if bounds is None else float(bounds["upper"]),
                      None if bounds is None else bounds["seconds"],generation,
                      finite["all"]["max"],finite["all"]["mean"],
                      audit["counts"],spacing,flush=True)
                np.savez_compressed(f"gt175-dimensional-full-{name}-M{m}-n{n}.npz",
                                    decisions=x,objectives=f)
            Path(f"gt175-dimensional-full-{name}-M{m}.json").write_text(
                json.dumps(dict(challenge=challenge,reports=reports),default=encode,
                           indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
