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
from .dtlz56_implicit_batch_audit import audit_decisions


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
                                     outer_restrict=True,local_prune=True,witness_search=True,
                                     dyadic_bits=40,checkpoints=(256,512,1024))
                    r["seconds"]=perf_counter()-start
                    # Probe the worst remaining boxes, without treating
                    # their midpoint classification as a cell certificate.
                    probes=[]
                    for item in r["worst_cells"]:
                        cell=item["cell"]
                        radius,*angles=[float((a+b)/2) for a,b in cell]
                        g=max(0.,radius-1.)
                        tail=.5+np.sqrt(g) if problem=="DTLZ5" else g**10
                        probes.append([*angles,min(1.,tail)])
                    audit=audit_decisions(probes,problem=problem,m=m,k=1,
                                          depth=4,root_bits=40,pi_terms=8)
                    r["worst_cell_probe_audit"]=audit
                    certified=[row["decision"] for row in audit["rows"]
                               if row["certificate"]["conclusion"]=="globally_pf"]
                    r.update(covering_lower(data[key],targets+certified,problem=problem,m=m,k=1))
                    print("Worst cell probe audit:",problem,m,method,audit["counts"],
                          [row["certificate"].get("basis") for row in audit["rows"]],flush=True)
                    assert r["squared_lower"]<=r["squared_upper"]
                    r["decision_digest"]=digest(data[key])
                    r["bracket_width"]=r["upper"]-r["lower"]
                    reports[method]=r
                    print("Hybrid witness bracket:",problem,m,method,float(r["upper"]),
                          r["pruned_cells"],r["seconds"],float(r["lower"]),
                          {k:float(v) for k,v in r["checkpoints"].items()},flush=True)
                    print("Worst cell:",problem,m,method,
                          [[float(a),float(b)] for a,b in r["worst_cells"][0]["cell"]],flush=True)
            Path(f"gt175-hybrid-bound-{problem}-M{m}.json").write_text(
                json.dumps(reports,default=encode,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
