# SPDX-License-Identifier: GPL-3.0-or-later
"""Measure vectorized proposal scaling and audit deterministic subsets."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from moeabench.mops import DTLZ5, DTLZ6
from .dtlz56_fast_sufficient import select_proposals
from .dtlz56_implicit_batch_audit import audit_decisions
from .dtlz56_outer_survey import encode
from .dtlz56_paired_gt_evidence import audit_paired_candidate


def main():
    for name,cls in (("DTLZ5",DTLZ5),("DTLZ6",DTLZ6)):
        for m,k,n in ((5,1,32),(6,1,128),(6,10,2000),(10,1,2000)):
            mop=cls(M=m,K=k)
            start=perf_counter()
            x=select_proposals(mop,n)
            elapsed=perf_counter()-start
            f=mop.evaluation(x)["F"]
            assert x.shape==(n,m+k-1)
            assert len(np.unique(f,axis=0))==n
            ids=np.unique(np.linspace(0,n-1,min(n,16),dtype=int))
            audit=audit_decisions(x[ids],problem=name,m=m,k=k,depth=4,root_bits=32,pi_terms=8)
            align=audit_paired_candidate(x[ids],f[ids],problem=name,m=m,k=k,tolerance=1e-9)
            assert align["independent_objective_alignment"]=="pass"
            report=dict(problem=name,M=m,K=k,n=n,seconds=elapsed,audit_indices=ids.tolist(),
                        audit=audit,alignment=align,all_rows_certified=False)
            stem=f"gt175-fast-{name}-M{m}-K{k}-n{n}"
            np.savez_compressed(stem+".npz",decisions=x,objectives=f)
            Path(stem+".json").write_text(json.dumps(report,default=encode,indent=2,allow_nan=False))
            print("Fast sufficient:",name,m,k,n,elapsed,audit["counts"],flush=True)
            assert not audit["counts"]["dominated"]


if __name__=="__main__":
    main()
