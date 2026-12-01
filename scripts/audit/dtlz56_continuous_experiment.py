# SPDX-License-Identifier: GPL-3.0-or-later
"""Bounded rigorous continuous covering experiment on frozen references."""
import json
from pathlib import Path
from .dtlz56_constructive_coverage_experiment import decode
from .dtlz56_outer_survey import encode
from .dtlz56_continuous_superset import covering_upper
from time import perf_counter


def main():
    for problem in ("DTLZ5","DTLZ6"):
        for m in (5,6):
            pool=json.loads(Path(f"gt175-constructive-{problem}-M{m}.json").read_text(),
                            object_hook=decode)
            decisions=[pool["candidates"][i]["decision"] for i in pool["selected"]]
            reports=[]
            for budget in (0,32,128):
                start=perf_counter()
                r=covering_upper(decisions,problem=problem,m=m,k=1,splits=budget)
                r.update(budget=budget,elapsed_seconds=perf_counter()-start)
                reports.append(r)
                print("Continuous upper:",problem,m,budget,float(r["upper"]),
                      "pruned=",r["pruned_cells"],"seconds=",r["elapsed_seconds"],flush=True)
            Path(f"gt175-continuous-{problem}-M{m}.json").write_text(json.dumps(
                dict(source_sha=pool["source_sha"],reference_digest=pool["decision_matrix_sha256"],
                     reports=reports,acceptance="unverified"),default=encode,indent=2),
                encoding="utf-8")


if __name__=="__main__":
    main()
