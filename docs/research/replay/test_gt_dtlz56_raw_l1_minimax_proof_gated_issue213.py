# SPDX-FileCopyrightText: 2026 Monaco F. J.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Additive research test for two-face raw L1 source selection and exact proof."""
from scripts.audit.dtlz56_raw_l1_minimax_proof_gated import assess_raw_l1
from scripts.audit.dtlz5_patch_actual_source_cover import _decode


def test_raw_l1_selection_preserves_mathematical_acceptance_separation():
    report=assess_raw_l1()
    assert report["schema"]=="DTLZ56-M4K1-RAW-L1-TWO-SURFACE-PROVED-ONLY-RESEARCH-V1"
    assert report["original_source_candidate_n"]==448
    for problem,bad in (("DTLZ5",[10]),("DTLZ6",[7,11])):
        r=report[problem]
        assert r["original_known_dominated_indices"]==bad
        assert r["individual_membership"]=="proved_for_all_16"
        selected=r["raw_l1_selection"]["selected_proved_candidate_indices"]
        assert len(selected)==12 and len(set(selected))==12
        hist=r["raw_l1_selection"]["selection_history"]
        assert len(hist)==12
        mx=[t["sampled_union_max_raw_l1"] for t in hist]
        assert all(a>=b-1e-10 for a,b in zip(mx,mx[1:]))
        for name in ("original_rigorous_bounds","maximin_rigorous_bounds",
                     "raw_l1_rigorous_bounds"):
            bounds=r[name]
            b=[_decode(v) for v in
               bounds["per_subset_rigorous_raw_l2_upper"].values()]
            assert len(b)==3 and all(x>=0 for x in b)
            assert _decode(bounds["union_rigorous_raw_l2_upper"])==max(b)
            assert bounds["entire_original_pf_coverage"]=="unverified"
        assert r["entire_original_front_and_indicators"]=="unverified"
    assert report["full_original_pf_coverage"]=="unverified"
    assert report["IGD_IGDplus_HV"]=="unverified"
    assert report["scientific_certification"]=="unverified"
    assert not report["production_modified"]
    assert not report["accepted_ADR_modified"]
    assert not report["existing_regression_test_modified"]
