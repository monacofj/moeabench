# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare actual native pymoo PF with certified constructive references."""
import hashlib
import importlib.metadata
import inspect
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from pymoo.problems import get_problem
from moeabench.mops import DTLZ5, DTLZ6
from .compare_external_gt import validate,describe,compare,digest
from .dtlz56_constructive_pool import select_reference
from .dtlz56_constructive_coverage import challenge_set,evaluate_challenge
from .dtlz56_constructive_coverage_experiment import decode
from .dtlz56_outer_survey import encode
from .dtlz56_paired_gt_evidence import audit_paired_candidate


def main():
    for name,cls in (("DTLZ5",DTLZ5),("DTLZ6",DTLZ6)):
        for m in (5,6):
            path=Path(f"gt175-resolution-{name}-M{m}.json")
            frozen=json.loads(path.read_text(),object_hook=decode)
            mop=cls(M=m,K=1)
            x,f,idx=select_reference(frozen["enriched_pool"],32,mop)
            alignment=audit_paired_candidate(x,f,problem=name,m=m,k=1,tolerance=1e-9)
            assert alignment["independent_objective_alignment"]=="pass"
            external=get_problem(name.lower(),n_var=m,n_obj=m)
            start=perf_counter()
            ext=validate(external.pareto_front(n_points=32))
            elapsed=perf_counter()-start
            assert ext.shape[1]==m
            source=Path(inspect.getfile(type(external)))
            # New seed, not the challenge used during pool development.
            challenge=challenge_set(problem=name,m=m,k=1,budget=48,seed=17519)
            targets=[r for r in challenge["rows"] if r["certificate"]["conclusion"]=="globally_pf"]
            assert any(r["label"]=="positive_radius" for r in targets)
            tx=np.asarray([r["decision"] for r in targets],dtype=float)
            tf=validate(mop.evaluation(tx)["F"])
            label=f"gt175-external-{name}-M{m}"
            np.savez_compressed(label+".npz",constructive_x=x,constructive_f=f,
                                pymoo_f=ext,challenge_x=tx,challenge_f=tf)
            reports={}
            for key,a in (("constructive",f),("pymoo",ext)):
                reports[key]=dict(reference=describe(a),against_challenge=compare(a,tf),
                                  coverage=evaluate_challenge(a,mop,challenge))
                r=reports[key]["coverage"]
                print("External GT:",name,m,key,len(a),
                      "all_max",r["all"]["max"],"all_mean",r["all"]["mean"],
                      "positive_max",r["positive_radius"]["max"],
                      "positive_mean",r["positive_radius"]["mean"],flush=True)
            record=dict(source_sha=frozen["source_sha"],problem=name,M=m,K=1,
                        requested_points=32,matched_cardinality=len(ext)==len(f),
                        python=sys.version,numpy=np.__version__,platform=platform.platform(),
                        pymoo=importlib.metadata.version("pymoo"),
                        pymoo_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                        pymoo_seconds=elapsed,pool_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        alignment=alignment,selected_indices=idx,challenge=challenge,
                        challenge_f_sha256=digest(tf),reports=reports,
                        pairwise=compare(f,ext),continuous_coverage="not certified by this comparison",
                        external_membership="not assessed")
            Path(label+".json").write_text(json.dumps(record,default=encode,indent=2,allow_nan=False),
                                           encoding="utf-8")


if __name__=="__main__":
    main()
