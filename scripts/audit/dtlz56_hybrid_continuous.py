# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare rigorous continuous bounds for initial and hybrid references."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .dtlz56_continuous_superset import covering_upper
from .dtlz56_outer_survey import encode


def main():
    for problem in ("DTLZ5","DTLZ6"):
        for m in (5,6):
            stem=f"gt175-hybrid-{problem}-M{m}"
            reports={}
            with np.load(stem+".npz",allow_pickle=False) as data:
                for method,key in (("initial","initial_x"),("hybrid","final_x")):
                    start=perf_counter()
                    r=covering_upper(data[key],problem=problem,m=m,k=1,
                                     splits=256,multiple_radii=True,geometric_split=True,
                                     dyadic_bits=40,checkpoints=(64,128,256))
                    r["seconds"]=perf_counter()-start
                    reports[method]=r
                    print("Hybrid dyadic continuous:",problem,m,method,float(r["upper"]),
                          r["pruned_cells"],r["seconds"],
                          {k:float(v) for k,v in r["checkpoints"].items()},flush=True)
            Path(f"gt175-hybrid-bound-{problem}-M{m}.json").write_text(
                json.dumps(reports,default=encode,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
