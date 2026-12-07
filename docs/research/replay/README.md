# Historical research replays

These are preserved investigative assertions, not routine acceptance gates. Reproduce explicitly from the repository root with `python -m pytest docs/research/replay -v`. The scripts under `scripts/audit/` and original research reports remain available. No assertions or mathematical tolerances were removed. The ordinary runner excludes these modules.

## Initial relocation inventory

- `tests/unit/test_gt_dtlz56_geometry_balanced_proof_gated_issue213.py` → `docs/research/replay/test_gt_dtlz56_geometry_balanced_proof_gated_issue213.py`
- `tests/unit/test_gt_dtlz56_raw_l1_minimax_proof_gated_issue213.py` → `docs/research/replay/test_gt_dtlz56_raw_l1_minimax_proof_gated_issue213.py`
- `tests/unit/test_gt_dtlz56_proof_gated_continuous_coverage_issue213.py` → `docs/research/replay/test_gt_dtlz56_proof_gated_continuous_coverage_issue213.py`
- `tests/unit/test_gt_dtlz5_proof_only_maximin_comparison_issue175.py` → `docs/research/replay/test_gt_dtlz5_proof_only_maximin_comparison_issue175.py`
- `tests/unit/test_gt_dtlz5_stratified_proof_only_maximin_issue175.py` → `docs/research/replay/test_gt_dtlz5_stratified_proof_only_maximin_issue175.py`
- `tests/unit/test_gt_dtlz56_two_surface_union_cover_issue175.py` → `tests/scientific/test_gt_dtlz56_two_surface_union_cover_issue175.py`
- `tests/unit/test_gt_dtlz56_patch_actual_multiresolution_issue175.py` → `tests/scientific/test_gt_dtlz56_patch_actual_multiresolution_issue175.py`
- `tests/unit/test_gt_dtlz56_rational_partition_issue175.py` → `tests/scientific/test_gt_dtlz56_rational_partition_issue175.py`
- `tests/unit/test_gt_dtlz56_exact_g0_curve_issue175.py` → `tests/scientific/test_gt_dtlz56_exact_g0_curve_issue175.py`
- `tests/unit/test_gt_dtlz5_pool_proof_reach_issue175.py` → `tests/scientific/test_gt_dtlz5_pool_proof_reach_issue175.py`
- `tests/unit/test_gt_dtlz5_row10_final_selected_gate_issue175.py` → `tests/scientific/test_gt_dtlz5_row10_final_selected_gate_issue175.py`

The global-radius mixed module was split: API/report/error handling and independence contracts remain under UNIT; theorem and independent geometric checks are in SCIENTIFIC. The initial inventory is not a claim that every remaining mixed module has been classified.
