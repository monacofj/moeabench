# SPDX-License-Identifier: GPL-3.0-or-later
"""Fixed-cardinality comparison of baseline and diversified candidate pools."""
import json
from pathlib import Path
import hashlib
from moeabench.mops import DTLZ5, DTLZ6
from .dtlz56_constructive_pool import constructive_pool,select_reference
from .dtlz56_constructive_coverage import evaluate_challenge
from .dtlz56_constructive_coverage_experiment import decode
from .dtlz56_outer_survey import encode


def main():
    for problem,cls in (("DTLZ5",DTLZ5),("DTLZ6",DTLZ6)):
        for m in (5,6):
            baseline=json.loads(Path(f"gt175-constructive-{problem}-M{m}.json").read_text(),object_hook=decode)
            challenge=json.loads(Path(f"gt175-coverage-{problem}-M{m}.json").read_text(),object_hook=decode)["challenge"]
            mop=cls(M=m,K=1)
            pool=constructive_pool(problem=problem,m=m,k=1,shape_budget=12,enriched=True)
            reports=[]
            for label,p in (("baseline",baseline),("enriched",pool)):
                x,f,idx=select_reference(p,32,mop)
                coverage=evaluate_challenge(f,mop,challenge)
                report=dict(label=label,n=32,n_candidates=len(p["candidates"]),
                            selected=idx,decision_digest=hashlib.sha256(x.tobytes()).hexdigest(),
                            coverage=coverage,elapsed_seconds=p["elapsed_seconds"])
                reports.append(report)
                print("Pool resolution:",problem,m,label,len(p["candidates"]),
                      coverage["all"]["max"],coverage["all"]["mean"],
                      p["elapsed_seconds"],flush=True)
            Path(f"gt175-resolution-{problem}-M{m}.json").write_text(json.dumps(
                dict(source_sha=baseline["source_sha"],reports=reports,enriched_pool=pool,
                     continuous_front_coverage="unverified"),default=encode,indent=2,allow_nan=False),
                encoding="utf-8")


if __name__=="__main__":
    main()
