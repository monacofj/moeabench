# SPDX-License-Identifier: GPL-3.0-or-later
"""Ternary shape survey with exact terminal reflection reduction."""
from fractions import Fraction as F
from itertools import product
import json
import subprocess
import platform
import sys
from pathlib import Path
from collections import Counter

from .dtlz56_active_degree import max_active_degree
from .dtlz56_implicit_radial_cover import classify_implicit, replay_implicit
from .dtlz56_outer_survey import encode


def patterns(m):
    for prefix in product((F(0),F(1,2),F(1)),repeat=m-3):
        for terminal in (F(0),F(1,2)):
            yield (*prefix,terminal)


def main():
    rows=[]
    for problem in ("DTLZ5","DTLZ6"):
        for m in (4,5,6):
            counts=Counter()
            kw=dict(problem=problem,m=m,k=1,depth=4,root_bits=32,pi_terms=8)
            for inner in patterns(m):
                x=(F(0),*inner,F(1))
                record=classify_implicit(x,**kw)
                conclusion=record["conclusion"]
                if conclusion!="unverified":
                    assert replay_implicit(x,record,**kw)
                degree=max_active_degree(inner)
                if degree<=1:
                    assert conclusion=="dominated"
                counts[conclusion]+=1
                row=dict(problem=problem,M=m,decision=x,degree=degree,
                         certificate=record,configuration=kw)
                rows.append(row)
                print("Shape survey:",problem,m,
                      ",".join(str(v) for v in inner),degree,
                      conclusion,record["basis"],flush=True)
            print("Shape counts:",problem,m,dict(counts),flush=True)
    metadata=dict(source_sha=subprocess.check_output(
        ["git","rev-parse","HEAD"],text=True).strip(),
        python=sys.version,platform=platform.platform())
    Path("gt175-shape-survey.json").write_text(json.dumps(
        dict(metadata=metadata,rows=rows),default=encode,indent=2,
        allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
