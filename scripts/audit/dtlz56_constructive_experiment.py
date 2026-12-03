# SPDX-License-Identifier: GPL-3.0-or-later
"""Small source-bound experiment of a certified constructive reference pool."""
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy
from moeabench.mops import DTLZ5, DTLZ6
from .dtlz56_constructive_pool import constructive_pool, select_reference
from .dtlz56_outer_survey import encode
from .dtlz56_paired_gt_evidence import audit_paired_candidate


def main():
    for problem,cls in (("DTLZ5",DTLZ5),("DTLZ6",DTLZ6)):
        for m in (5,6):
            pool=constructive_pool(problem=problem,m=m,k=1,shape_budget=6)
            x,f,selected=select_reference(pool,8,cls(M=m,K=1))
            alignment=audit_paired_candidate(x,f,problem=problem,m=m,k=1,
                                             tolerance=1e-9)
            assert alignment["independent_objective_alignment"]=="pass"
            assert len(selected)==8 and len(set(selected))==8
            pool.update(selected=selected,objectives=f.tolist(),alignment=alignment,
                        source_sha=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                        python=sys.version,platform=platform.platform(),
                        numpy=np.__version__,scipy=scipy.__version__,
                        decision_matrix_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                        objective_matrix_sha256=hashlib.sha256(f.tobytes()).hexdigest(),
                        scientific_certification="unverified")
            path=Path(f"gt175-constructive-{problem}-M{m}.json")
            path.write_text(json.dumps(pool,default=encode,indent=2,allow_nan=False),encoding="utf-8")
            print("Constructive pool:",problem,m,len(pool["candidates"]),
                  pool["proposal_counts"],pool["shape_counts"],
                  "seconds=",pool["elapsed_seconds"],flush=True)


if __name__=="__main__":
    main()
