# SPDX-License-Identifier: GPL-3.0-or-later
"""Reproducible objective-space comparison; no membership inference."""
import argparse
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
from time import perf_counter

import numpy as np


def validate(a):
    a=np.asarray(a,dtype=np.float64)
    if a.ndim!=2 or not len(a) or not a.shape[1] or not np.isfinite(a).all():
        raise ValueError("Expected a nonempty finite objective matrix")
    return a


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a,dtype="<f8").tobytes()).hexdigest()


def nearest(source,target,plus=False):
    source,target=validate(source),validate(target)
    if source.shape[1]!=target.shape[1]:
        raise ValueError("Objective dimensions differ")
    result=[]
    for a in source:
        delta=target-a
        if plus:
            delta=np.maximum(delta,0)
        result.append(float(np.min(np.linalg.norm(delta,axis=1))))
    return np.asarray(result)


def stats(d):
    return dict(mean=float(np.mean(d)),maximum=float(np.max(d)),median=float(np.median(d)))


def describe(a):
    u=np.unique(a,axis=0)
    spacing=[]
    for i,r in enumerate(u):
        if len(u)>1:
            spacing.append(float(np.min(np.linalg.norm(np.delete(u,i,axis=0)-r,axis=1))))
    return dict(rows=len(a),distinct_rows=len(u),M=a.shape[1],sha256=digest(a),
                nearest_distinct_spacing=stats(spacing) if spacing else None)


def compare(a,r):
    return dict(GD1=stats(nearest(a,r)),IGD1=stats(nearest(r,a)),
                IGDplus=stats(nearest(r,a,plus=True)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",required=True,type=Path)
    p.add_argument("--external",action="append",default=[],help="NAME=path.npy")
    p.add_argument("--challenge",type=Path)
    p.add_argument("--pymoo",choices=("dtlz5","dtlz6"))
    p.add_argument("--k",type=int)
    p.add_argument("--points",type=int)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    ref=validate(np.load(args.reference,allow_pickle=False))
    arrays={"moeabench":ref}
    metadata={}
    for item in args.external:
        name,path=item.split("=",1)
        if not name or name in arrays:
            raise ValueError("Unique nonempty source name required")
        arrays[name]=validate(np.load(path,allow_pickle=False))
        metadata[name]=dict(input_path=path)
    if args.pymoo:
        if args.k is None or args.k<1 or args.points is None or args.points<2:
            p.error("--pymoo requires positive --k and --points >= 2")
        from pymoo.problems import get_problem
        problem=get_problem(args.pymoo,n_var=ref.shape[1]+args.k-1,n_obj=ref.shape[1])
        start=perf_counter()
        a=validate(problem.pareto_front(n_points=args.points))
        elapsed=perf_counter()-start
        source=Path(inspect.getfile(type(problem)))
        arrays["pymoo"]=a
        metadata["pymoo"]=dict(version=importlib.metadata.version("pymoo"),
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            problem=args.pymoo,K=args.k,requested_points=args.points,elapsed_seconds=elapsed)
    challenge=validate(np.load(args.challenge,allow_pickle=False)) if args.challenge else None
    out=dict(metric="raw Euclidean; arithmetic mean nearest distances",
             membership="not assessed from objective arrays",sources={},comparisons={},
             challenge=describe(challenge) if challenge is not None else None)
    for name,a in arrays.items():
        out["sources"][name]=dict(**describe(a),**metadata.get(name,{}))
        out["comparisons"][name]=dict(against_moeabench=compare(a,ref),
            against_challenge=compare(a,challenge) if challenge is not None else None)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for name,a in arrays.items():
        safe=hashlib.sha256(name.encode()).hexdigest()[:16]
        filename=args.output.stem+"-"+safe+".npy"
        np.save(args.output.parent/filename,a)
        out["sources"][name]["archived_array"]=filename
    if challenge is not None:
        filename=args.output.stem+"-challenge.npy"
        np.save(args.output.parent/filename,challenge)
        out["challenge"]["archived_array"]=filename
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
