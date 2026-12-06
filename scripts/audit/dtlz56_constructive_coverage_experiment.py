# SPDX-License-Identifier: GPL-3.0-or-later
"""Evaluate archived constructive selections against separately proposed targets."""
import json
from fractions import Fraction as F
from pathlib import Path
from moeabench.mops import DTLZ5, DTLZ6
from .dtlz56_constructive_coverage import challenge_set,evaluate_challenge,finite_distances
from .dtlz56_outer_survey import encode
import numpy as np


def decode(value):
    if set(value)=={"numerator_hex","denominator_hex"}:
        return F(int(value["numerator_hex"],16),int(value["denominator_hex"],16))
    return value


def main():
    for problem,cls in (("DTLZ5",DTLZ5),("DTLZ6",DTLZ6)):
        for m in (5,6):
            path=Path(f"gt175-constructive-{problem}-M{m}.json")
            pool=json.loads(path.read_text(),object_hook=decode)
            mop=cls(M=m,K=1)
            ref=np.asarray(pool["objectives"],dtype=float)
            decisions=np.asarray([r["decision"] for r in pool["candidates"]],dtype=float)
            targets=mop.evaluation(decisions)["F"]
            challenge=challenge_set(problem=problem,m=m,k=1)
            report=dict(source_sha=pool["source_sha"],problem=problem,M=m,
                        reference_digest=pool["objective_matrix_sha256"],
                        within_pool=finite_distances(ref,targets),
                        held_out=evaluate_challenge(ref,mop,challenge),
                        challenge=challenge,continuous_front_coverage="unverified")
            Path(f"gt175-coverage-{problem}-M{m}.json").write_text(
                json.dumps(report,default=encode,indent=2,allow_nan=False),encoding="utf-8")
            print("Constructive coverage:",problem,m,"pool_max",report["within_pool"]["max"],
                  "challenge_counts",challenge["counts"],"held_out",
                  {k:{a:b for a,b in v.items() if a!="nearest"} for k,v in report["held_out"].items()},
                  flush=True)


if __name__=="__main__":
    main()
