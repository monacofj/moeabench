# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare fast construction on the frozen external experiment targets."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from moeabench.mops import DTLZ5, DTLZ6
from .compare_external_gt import compare, describe, digest
from .dtlz56_constructive_coverage_experiment import decode
from .dtlz56_constructive_coverage import evaluate_challenge
from .dtlz56_fast_sufficient import select_proposals
from .dtlz56_implicit_batch_audit import audit_decisions
from .dtlz56_outer_survey import encode
from .dtlz56_paired_gt_evidence import audit_paired_candidate


def main():
    for name,cls in (("DTLZ5",DTLZ5),("DTLZ6",DTLZ6)):
        for m in (5,6):
            stem=f"gt175-external-{name}-M{m}"
            external=json.loads(Path(stem+".json").read_text(),object_hook=decode)
            with np.load(stem+".npz",allow_pickle=False) as data:
                target=data["challenge_f"].copy()
                slow=data["constructive_f"].copy()
                pymoo=data["pymoo_f"].copy()
            assert digest(target)==external["challenge_f_sha256"]
            mop=cls(M=m,K=1)
            start=perf_counter()
            x=select_proposals(mop,32)
            elapsed=perf_counter()-start
            f=mop.evaluation(x)["F"]
            assert x.shape==(32,m)
            assert len(np.unique(f,axis=0))==32
            audit=audit_decisions(x,problem=name,m=m,k=1,depth=4,root_bits=32,pi_terms=8)
            alignment=audit_paired_candidate(x,f,problem=name,m=m,k=1,tolerance=1e-9)
            assert alignment["independent_objective_alignment"]=="pass"
            reports={}
            for key,a in (("fast",f),("constructive",slow),("pymoo",pymoo)):
                reports[key]=dict(reference=describe(a),against_challenge=compare(a,target),
                                  coverage=evaluate_challenge(a,mop,external["challenge"]))
                r=reports[key]["coverage"]
                print("Fast coverage:",name,m,key,len(a),r["all"]["max"],r["all"]["mean"],
                      r["positive_radius"]["max"],r["positive_radius"]["mean"],flush=True)
            path=f"gt175-fast-coverage-{name}-M{m}"
            np.savez_compressed(path+".npz",decisions=x,objectives=f,targets=target)
            Path(path+".json").write_text(json.dumps(dict(source_sha=external["source_sha"],
                seconds=elapsed,audit=audit,alignment=alignment,challenge_digest=digest(target),
                reports=reports),default=encode,indent=2,allow_nan=False),encoding="utf-8")
            print("Fast full audit:",name,m,audit["counts"],flush=True)
            assert audit["all_rows_pf"], (name,m,audit["counts"])


if __name__=="__main__":
    main()
