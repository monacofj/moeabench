# SPDX-FileCopyrightText: 2026 Monaco F. J.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Additive research assertions on geometry-balanced proof-gated selections."""
from scripts.audit.dtlz56_geometry_balanced_proof_gated_selection import (
    assess_geometry_balanced,
)
from scripts.audit.dtlz5_patch_actual_source_cover import _decode


def test_two_surface_balanced_alternative_has_proved_membership_and_exact_bounds():
    report=assess_geometry_balanced()
    assert report["schema"]==(
        "DTLZ56-M4K1-EXPERIMENTAL-GEOMETRY-BALANCED-PROOF-GATED-N16-V1")
    assert report["n_points"]==16
    assert report["original_candidate_pool"]==448
    for problem,bad in (("DTLZ5",[10]),("DTLZ6",[7,11])):
        entry=report[problem]
        assert entry["known_original_strictly_dominated_selected_indices"]==bad
        assert entry["original_anchors_preserved"]
        assert entry["balanced_all_points_individually_pf_proved"]
        selection=entry["balanced_selection"]
        chosen=selection["selected_proved_source_indices"]
        assert len(chosen)==12 and len(set(chosen))==12
        assert all(0<=x<448 for x in chosen)
        assert len(selection["greedy_balanced_grid_progress"])==12
        scores=[x["max_normalized_squared_grid_error_both"]
                for x in selection["greedy_balanced_grid_progress"]]
        assert all(scores[i+1]<=scores[i]+1e-13
                   for i in range(len(scores)-1))
        for name in ("original_proof_bounds","maximin_proof_bounds",
                     "balanced_proof_bounds"):
            bound=entry[name]
            vals=[_decode(x) for x in
                  bound["per_subset_rigorous_raw_l2_upper"].values()]
            assert len(vals)==3 and all(x>=0 for x in vals)
            assert _decode(bound["union_rigorous_raw_l2_upper"])==max(vals)
            assert bound["entire_original_pf_coverage"]=="unverified"
        assert entry["complete_original_pf_and_indicators"]=="unverified"
    assert report["scientific_certification"]=="unverified"
    assert report["complete_original_pf_coverage"]=="unverified"
    assert report["IGD_IGDplus_HV_scientific_acceptance"]=="unverified"
    assert not report["production_sampler_modified"]
    assert not report["accepted_ADR_modified"]
    assert not report["existing_regression_tests_modified"]
