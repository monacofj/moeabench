# SPDX-License-Identifier: GPL-3.0-or-later
"""Controlled nested-cardinality comparison on frozen certified inputs."""
import hashlib
import json
from pathlib import Path
import numpy as np
from moeabench.mops import DTLZ5, DTLZ6
from .dtlz56_constructive_pool import select_reference
from .dtlz56_constructive_coverage import finite_distances,evaluate_challenge
from .dtlz56_constructive_coverage_experiment import decode
from .dtlz56_outer_survey import encode


def compare_cardinalities(pool,challenge,mop,sizes=(8,16,32)):
    sizes=tuple(sizes)
    if not sizes or any(type(n) is not int or n<2 for n in sizes) or tuple(sorted(set(sizes)))!=sizes:
        raise ValueError("Strictly increasing cardinalities required")
    decisions=np.asarray([r["decision"] for r in pool["candidates"]],dtype=float)
    targets=mop.evaluation(decisions)["F"]
    x,f,indices=select_reference(pool,sizes[-1],mop)
    reports=[]
    for n in sizes:
        report=dict(n=n,selected=indices[:n],
                    decision_digest=hashlib.sha256(x[:n].tobytes()).hexdigest(),
                    objective_digest=hashlib.sha256(f[:n].tobytes()).hexdigest(),
                    within_pool=finite_distances(f[:n],targets),
                    held_out=evaluate_challenge(f[:n],mop,challenge))
        if reports:
            prev=reports[-1]
            for name in ("within_pool",):
                assert report[name]["max"]<=prev[name]["max"]+1e-12
                assert report[name]["mean"]<=prev[name]["mean"]+1e-12
            for label,v in report["held_out"].items():
                if v["status"]=="observed":
                    assert v["max"]<=prev["held_out"][label]["max"]+1e-12
                    assert v["mean"]<=prev["held_out"][label]["mean"]+1e-12
        reports.append(report)
    return reports


def main():
    for problem,cls in (("DTLZ5",DTLZ5),("DTLZ6",DTLZ6)):
        for m in (5,6):
            p=Path(f"gt175-constructive-{problem}-M{m}.json")
            c=Path(f"gt175-coverage-{problem}-M{m}.json")
            pool=json.loads(p.read_text(),object_hook=decode)
            coverage=json.loads(c.read_text(),object_hook=decode)
            assert pool["source_sha"]==coverage["source_sha"]
            reports=compare_cardinalities(pool,coverage["challenge"],cls(M=m,K=1))
            assert reports[0]["selected"]==pool["selected"]
            for r in reports:
                print("Cardinality:",problem,m,r["n"],
                      "pool_max",r["within_pool"]["max"],
                      "heldout_max",r["held_out"]["all"]["max"],
                      "heldout_mean",r["held_out"]["all"]["mean"],flush=True)
            Path(f"gt175-cardinality-{problem}-M{m}.json").write_text(json.dumps(
                dict(source_sha=pool["source_sha"],pool_file_digest=hashlib.sha256(p.read_bytes()).hexdigest(),
                     challenge_file_digest=hashlib.sha256(c.read_bytes()).hexdigest(),
                     reports=reports,continuous_front_coverage="unverified"),
                default=encode,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
