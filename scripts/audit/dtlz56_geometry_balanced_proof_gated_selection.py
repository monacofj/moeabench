# SPDX-FileCopyrightText: 2026 Monaco F. J.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Experimental geometry-balanced proof-gated n16 original DTLZ5/6 selection.

The original same-budget 448-source pool, original 4 g=0 anchors, and
independent exact individual-PF membership classifier remain untouched.
Candidate discovery uses ordinary objective arithmetic on 5x5 nodes
of EACH independently certified continuous full-radial PF surface.
Greedy selection minimizes the MAXIMUM nearest-node squared distance
over BOTH support surfaces (source-normalized Euclidean metric), with
deterministic tie-breaking. This empirical score does not prove
continuous-front coverage; independent outward rational bound
certificates are then replayed on the FINAL selected decision rows.
Compare against the previously replayed proof-gated maximin alternative.

All outcomes are research-only. A better sampled grid score is NOT
guaranteed to decrease the rigorous continuous covering upper.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .dtlz56_proof_gated_continuous_coverage import (
    _capture_original_dtlz6_pool,_alternative_dtlz6,
    _bound_certificates,_fingerprint,
)
from .dtlz5_final_selection_trace import trace_original_dtlz5_selection
from .dtlz5_pool_proof_reach import (
    evaluate_proof_reach,compare_proof_gated_maximin,
)
from .dtlz6_pool_proof_reach import audit_source as audit_dtlz6_source
from .dtlz56_full_radial_support_face import certify_full_radial_support_face
from .dtlz56_second_support_full_radial_surface import (
    certify_second_support_full_radial_surface,
)
from .dtlz56_paired_gt_evidence import _original_objectives
from .dtlz5_patch_actual_source_cover import _decode

SCHEMA="DTLZ56-M4K1-EXPERIMENTAL-GEOMETRY-BALANCED-PROOF-GATED-N16-V1"


def balanced_selection(original,pool,eligible,*,problem,n_extra=12):
    old=np.asarray(original,dtype=float)
    pool=np.asarray(pool,dtype=float)
    eligible=np.asarray(eligible,dtype=int)
    if (problem not in ("DTLZ5","DTLZ6") or old.shape!=(16,4)
        or pool.shape!=(448,4) or len(eligible)<n_extra
        or len(set(eligible.tolist()))!=len(eligible)
        or any(i<0 or i>=448 for i in eligible)
        or type(n_extra) is not int or not 1<=n_extra<=12):
        raise ValueError("Expected bounded original proved-only source and budget")
    if not np.all(np.isfinite(old)) or not np.all(np.isfinite(pool)):
        raise ValueError("Nonfinite selected or source decisions")
    faces=(
        certify_full_radial_support_face(problem=problem),
        certify_second_support_full_radial_surface(problem=problem),
    )
    grids=[
        np.asarray([[float(_decode(v)) for v in node["decision"]]
                    for node in proof["grid_decisions"]],dtype=float)
        for proof in faces
    ]
    if any(grid.shape!=(25,4) for grid in grids):
        raise AssertionError("Expected two independent complete 5x5 PF grids")
    objectives,_=_original_objectives(pool,problem=problem,m=4,k=1)
    anchor_y,_=_original_objectives(old[:4],problem=problem,m=4,k=1)
    scale=np.maximum(np.ptp(np.vstack((objectives,anchor_y)),axis=0),1e-12)
    grid_y=[
        _original_objectives(grid,problem=problem,m=4,k=1)[0]
        for grid in grids
    ]
    elig_y=objectives[eligible]
    base=[
        np.min(np.sum(((surface[:,None,:]-anchor_y[None,:,:])
                       /scale)**2,axis=2),axis=1)
        for surface in grid_y
    ]
    distances=[
        np.sum(((surface[:,None,:]-elig_y[None,:,:])
                 /scale)**2,axis=2) for surface in grid_y
    ]
    remaining=np.ones(len(eligible),dtype=bool)
    picked=[]
    progress=[]
    for _ in range(n_extra):
        # Objective: minimize current maximum of nearest-grid-point errors
        # across BOTH certified faces; low source indices break exact ties.
        scores=np.maximum.reduce([
            np.max(np.minimum(
                near[:,None],d),axis=0)
            for near,d in zip(base,distances)
        ])
        scores[~remaining]=np.inf
        local=int(np.argmin(scores))
        if not np.isfinite(scores[local]):
            raise ArithmeticError("No distinct feasible proved PF candidate")
        picked.append(int(eligible[local]))
        remaining[local]=False
        base=[
            np.minimum(near,d[:,local])
            for near,d in zip(base,distances)
        ]
        progress.append({
            "source_candidate_index":int(eligible[local]),
            "max_normalized_squared_grid_error_per_face":[
                float(np.max(arr)) for arr in base
            ],
            "max_normalized_squared_grid_error_both":float(
                max(np.max(arr) for arr in base)),
        })
    selected=np.vstack((old[:4],pool[picked]))
    return selected,{
        "selected_proved_source_indices":picked,
        "grid_source_objective_metric":"original_source_normalized_euclidean_squared",
        "independently_certified_surface_grid_nodes":[25,25],
        "greedy_balanced_grid_progress":progress,
        "final_max_normalized_grid_distance":float(
            max(np.sqrt(np.max(arr)) for arr in base)),
        "finite_grid_objective_scores_only":True,
        "individual_pf_membership":"proved_by_independent_source_classifier",
        "continuous_full_original_pf_coverage":"unverified",
    }


def assess_geometry_balanced():
    trace=trace_original_dtlz5_selection(include_candidate_pool=True)
    source5=evaluate_proof_reach(trace)
    old5=np.asarray([
        [float.fromhex(v) for v in row["decision_hex"]]
        for row in trace["selected_rows"]
    ])
    pool5=np.asarray([
        [float.fromhex(v) for v in row]
        for row in trace["candidate_pool_decision_hex"]
    ])
    eligible5=[row["index"] for row in source5["candidate_rows"]
               if row["status"]=="proved_pf"]
    maximin5=compare_proof_gated_maximin(
        trace,source5,require_low_g=True)
    standard5=np.vstack((old5[:4],
        pool5[maximin5["proved_source_candidate_indices"]]))
    old6,pool6=_capture_original_dtlz6_pool()
    source6=audit_dtlz6_source()
    eligible6=[row["index"] for row in source6["candidate_rows"]
               if row["status"]=="proved_pf"]
    standard6,index6=_alternative_dtlz6(old6,pool6,np.asarray(eligible6))
    if index6!=source6["counterfactual"]["selected_proved_candidate_indices"]:
        raise AssertionError("Original DTLZ6 maximin candidate drift")
    out={}
    for problem,old,pool,eligible,previous,bad in (
        ("DTLZ5",old5,pool5,eligible5,standard5,[10]),
        ("DTLZ6",old6,pool6,eligible6,standard6,[7,11]),
    ):
        balanced,selection=balanced_selection(
            old,pool,eligible,problem=problem)
        if not np.array_equal(old[:4],balanced[:4]):
            raise AssertionError("Original gzero anchors changed")
        if any(i not in eligible for i in selection["selected_proved_source_indices"]):
            raise AssertionError("Unproved candidate in geometry-balanced selection")
        if len(selection["selected_proved_source_indices"])!=12:
            raise AssertionError("Cardinality drift")
        out[problem]={
            "known_original_strictly_dominated_selected_indices":bad,
            "original_selected_sha256":_fingerprint(old),
            "maximin_selected_sha256":_fingerprint(previous),
            "balanced_selected_sha256":_fingerprint(balanced),
            "balanced_selection":selection,
            "original_proof_bounds":_bound_certificates(old,problem),
            "maximin_proof_bounds":_bound_certificates(previous,problem),
            "balanced_proof_bounds":_bound_certificates(balanced,problem),
            "balanced_all_points_individually_pf_proved":True,
            "original_anchors_preserved":True,
            "complete_original_pf_and_indicators":"unverified",
        }
    return {
        "schema":SCHEMA,"M":4,"K":1,"n_points":16,
        "original_candidate_pool":448,
        "DTLZ5":out["DTLZ5"],"DTLZ6":out["DTLZ6"],
        "numerical_grid_only_proposes_source_selections":True,
        "rigorous_bounds_only_on_three_declared_pf_subsets":True,
        "complete_original_pf_coverage":"unverified",
        "IGD_IGDplus_HV_scientific_acceptance":"unverified",
        "production_sampler_modified":False,
        "accepted_ADR_modified":False,
        "existing_regression_tests_modified":False,
        "scientific_certification":"unverified",
    }


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,required=True)
    args=p.parse_args(argv)
    if args.report.exists():
        raise FileExistsError("Research reports are immutable")
    r=assess_geometry_balanced()
    with args.report.open("x",encoding="utf-8") as out:
        json.dump(r,out,sort_keys=True,indent=2,allow_nan=False)
        out.write("\n")
    for problem in ("DTLZ5","DTLZ6"):
        x=r[problem]
        print(problem,"balanced selected proved candidate indices:",
              x["balanced_selection"]["selected_proved_source_indices"])
        for name in ("original_proof_bounds","maximin_proof_bounds",
                     "balanced_proof_bounds"):
            bounds=x[name]["per_subset_rigorous_raw_l2_upper"]
            print(problem,name,"rigorous per-face raw L2 upper",
                  {k:float(_decode(v)) for k,v in bounds.items()})
            print(problem,name,"union rigorous raw L2 upper",
                  float(_decode(x[name]["union_rigorous_raw_l2_upper"])))
    print("Scientific GT certification",r["scientific_certification"])


if __name__=="__main__":
    main()
