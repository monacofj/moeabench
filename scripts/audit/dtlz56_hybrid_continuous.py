# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare rigorous continuous bounds for initial and hybrid references."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .dtlz56_continuous_superset import covering_upper, covering_lower
from .dtlz56_constructive_coverage_experiment import decode
from .compare_external_gt import digest
from .dtlz56_outer_survey import encode


def main():
    for problem in ("DTLZ5","DTLZ6"):
        for m in (5,6):
            stem=f"gt175-hybrid-{problem}-M{m}"
            reports={}
            evidence=json.loads(Path(stem+'.json').read_text(),object_hook=decode)
            targets=[r['decision'] for r in evidence['test']['rows']
                     if r['certificate']['conclusion']=='globally_pf']
            with np.load(stem+".npz",allow_pickle=False) as data:
                for method,key in (("initial","initial_x"),("hybrid","final_x")):
                    start=perf_counter()
                    r=covering_upper(data[key],problem=problem,m=m,k=1,
                                     splits=1024,multiple_radii=True,geometric_split=True,
                                     outer_restrict=True,
                                     dyadic_bits=40,checkpoints=(256,512,1024))
                    r["seconds"]=perf_counter()-start
                    r.update(covering_lower(data[key],targets,problem=problem,m=m,k=1))
                    assert r["squared_lower"]<=r["squared_upper"]
                    r["decision_digest"]=digest(data[key])
                    r["bracket_width"]=r["upper"]-r["lower"]
                    reports[method]=r
                    print("Hybrid restricted bracket:",problem,m,method,float(r["upper"]),
                          r["pruned_cells"],r["seconds"],float(r["lower"]),
                          {k:float(v) for k,v in r["checkpoints"].items()},flush=True)
                    print("Worst cell:",problem,m,method,
                          [[float(a),float(b)] for a,b in r["worst_cells"][0]["cell"]],flush=True)
            Path(f"gt175-hybrid-bound-{problem}-M{m}.json").write_text(
                json.dumps(reports,default=encode,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
