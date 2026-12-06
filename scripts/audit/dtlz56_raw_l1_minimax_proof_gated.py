# SPDX-FileCopyrightText: 2026 Monaco F. J.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Research-only raw-L1 two-PF-surface coverage driven proved-only n16 selection.

Select on source-normalization FREE approximate raw objective L1 distance,
matching the norm used by the independent rigorous grid-node intervals.
Optimize lexicographically (1) worst nearest node distance over both known
continuous globally proved radial surfaces and (2) mean residual nearest
node distance. This secondary term avoids arbitrary zero-progress ties.
Every chosen source candidate is independently EXACT global PF-proved
using established source classifiers; after selection independently replay
exact outward rational continuous surface one-sided L2 upper certificates.

All numeric calculations are only heuristic candidate proposals, NOT
scientific membership or continuous coverage certificates. No production,
ADR, historical test, or baseline modification.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .dtlz56_geometry_balanced_proof_gated_selection import (
    assess_geometry_balanced,
)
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

SCHEMA="DTLZ56-M4K1-RAW-L1-TWO-SURFACE-PROVED-ONLY-RESEARCH-V1"


def select_raw_l1_minimax(original,pool,eligible,*,problem,budget=12):
    original=np.asarray(original,dtype=float)
    pool=np.asarray(pool,dtype=float)
    eligible=np.asarray(eligible,dtype=int)
    if (problem not in ("DTLZ5","DTLZ6") or original.shape!=(16,4)
        or pool.shape!=(448,4) or type(budget) is not int
        or not 1<=budget<=12 or len(eligible)<budget
        or len(set(eligible.tolist()))!=len(eligible)
        or any(i<0 or i>=448 for i in eligible)
        or not np.all(np.isfinite(original))
        or not np.all(np.isfinite(pool))):
        raise ValueError("Expected original feasible source and proved membership")
    faces=(certify_full_radial_support_face(problem=problem),
           certify_second_support_full_radial_surface(problem=problem))
    nodes=[np.asarray([
        [float(_decode(v)) for v in item["decision"]]
        for item in face["grid_decisions"]],dtype=float) for face in faces]
    if any(n.shape!=(25,4) for n in nodes):
        raise AssertionError("Both exact global PF grids must have 25 nodes")
    target=np.vstack(nodes)
    ty,_=_original_objectives(target,problem=problem,m=4,k=1)
    ay,_=_original_objectives(original[:4],problem=problem,m=4,k=1)
    ey,_=_original_objectives(pool[eligible],problem=problem,m=4,k=1)
    # This heuristic metric matches the L1 norm of outward interval
    # node-to-reference upper, but these are FLOAT images, not a proof.
    distance=np.sum(np.abs(ty[:,None,:]-ey[None,:,:]),axis=2)
    incumbent=np.min(np.sum(np.abs(
        ty[:,None,:]-ay[None,:,:]),axis=2),axis=1)
    available=np.ones(len(eligible),dtype=bool)
    chosen=[]
    progress=[]
    for _ in range(budget):
        prospective=np.minimum(incumbent[:,None],distance)
        max_distance=np.max(prospective,axis=0)
        total_distance=np.sum(prospective,axis=0)
        max_distance[~available]=np.inf
        total_distance[~available]=np.inf
        # stable index order as final tie-break
        ordered=np.lexsort((eligible,total_distance,max_distance))
        j=int(ordered[0])
        if not np.isfinite(max_distance[j]):
            raise ArithmeticError("No eligible source point remains")
        available[j]=False
        chosen.append(int(eligible[j]))
        incumbent=prospective[:,j]
        progress.append({
            "candidate_index":int(eligible[j]),
            "sampled_first_surface_max_raw_l1":float(np.max(incumbent[:25])),
            "sampled_second_surface_max_raw_l1":float(np.max(incumbent[25:])),
            "sampled_union_max_raw_l1":float(np.max(incumbent)),
            "sampled_union_sum_raw_l1":float(np.sum(incumbent)),
        })
    return np.vstack((original[:4],pool[chosen])),{
        "selected_proved_candidate_indices":chosen,
        "two_rigorously_PF_proved_grids":[25,25],
        "criterion":"lexicographic_sampled_max_then_sum_raw_objective_l1",
        "selection_history":progress,
        "numeric_values_are_not_exact_proofs":True,
        "continuous_coverage":"unverified",
    }


def assess_raw_l1():
    old5_trace=trace_original_dtlz5_selection(include_candidate_pool=True)
    reach5=evaluate_proof_reach(old5_trace)
    old5=np.asarray([[float.fromhex(v) for v in row["decision_hex"]]
                    for row in old5_trace["selected_rows"]],dtype=float)
    pool5=np.asarray([[float.fromhex(v) for v in row]
                     for row in old5_trace["candidate_pool_decision_hex"]])
    eligible5=[r["index"] for r in reach5["candidate_rows"]
               if r["status"]=="proved_pf"]
    previous5=compare_proof_gated_maximin(
        old5_trace,reach5,require_low_g=True)
    baseline5=np.vstack((old5[:4],
        pool5[previous5["proved_source_candidate_indices"]]))
    old6,pool6=_capture_original_dtlz6_pool()
    reach6=audit_source_dtlz6()
    eligible6=[r["index"] for r in reach6["candidate_rows"]
               if r["status"]=="proved_pf"]
    baseline6,_=_alternative_dtlz6(
        old6,pool6,np.asarray(eligible6,dtype=int))
    out={}
    for problem,old,pool,eligible,baseline,bad in (
        ("DTLZ5",old5,pool5,eligible5,baseline5,[10]),
        ("DTLZ6",old6,pool6,eligible6,baseline6,[7,11]),
    ):
        selected,selection=select_raw_l1_minimax(
            old,pool,eligible,problem=problem)
        if (not np.array_equal(selected[:4],old[:4])
            or len(selection["selected_proved_candidate_indices"])!=12):
            raise AssertionError("Original four anchors and n16 budget required")
        if not all(i in eligible for i in
                   selection["selected_proved_candidate_indices"]):
            raise AssertionError("Unproved selected PF candidate")
        out[problem]={
            "original_known_dominated_indices":bad,
            "original_selected_sha256":_fingerprint(old),
            "maximin_selected_sha256":_fingerprint(baseline),
            "raw_l1_selected_sha256":_fingerprint(selected),
            "raw_l1_selection":selection,
            "original_rigorous_bounds":_bound_certificates(old,problem),
            "maximin_rigorous_bounds":_bound_certificates(baseline,problem),
            "raw_l1_rigorous_bounds":_bound_certificates(selected,problem),
            "individual_membership":"proved_for_all_16",
            "entire_original_front_and_indicators":"unverified",
        }
    return {
        "schema":SCHEMA,"M":4,"K":1,"n_points":16,
        "original_source_candidate_n":448,
        "DTLZ5":out["DTLZ5"],"DTLZ6":out["DTLZ6"],
        "rigorous_coverage_only_on_three_known_pf_subsets":True,
        "full_original_pf_coverage":"unverified",
        "IGD_IGDplus_HV":"unverified",
        "production_modified":False,
        "accepted_ADR_modified":False,
        "existing_regression_test_modified":False,
        "scientific_certification":"unverified",
    }


# Local alias keeps all original proof-reach classification unchanged.
audit_source_dtlz6=audit_dtlz6_source


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,required=True)
    args=p.parse_args(argv)
    if args.report.exists():
        raise FileExistsError("No overwrite of research proof")
    proof=assess_raw_l1()
    with args.report.open("x",encoding="utf-8") as f:
        json.dump(proof,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    for problem in ("DTLZ5","DTLZ6"):
        d=proof[problem]
        print(problem,"source candidate indices",
              d["raw_l1_selection"]["selected_proved_candidate_indices"])
        for name in ("original_rigorous_bounds","maximin_rigorous_bounds",
                     "raw_l1_rigorous_bounds"):
            b=d[name]["per_subset_rigorous_raw_l2_upper"]
            print(problem,name,
                  {key:float(_decode(value)) for key,value in b.items()})
            print(problem,name,"union exact rational upper",
                  float(_decode(d[name]["union_rigorous_raw_l2_upper"])))
    print("Scientific certification",proof["scientific_certification"])


if __name__=="__main__":
    main()
