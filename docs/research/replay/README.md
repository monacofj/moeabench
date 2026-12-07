# Historical research replays

These are historical exploratory study assertions preserved for reproducibility, not routine acceptance gates. Reproduce explicitly from the repository root with `python -m pytest docs/research/replay -v` or individual files. Original independent scripts remain under `scripts/audit/`; historical reports and provenance remain unchanged. The seed fixture preserves the original deterministic test environment. Ordinary BASIC does not collect this directory.

## Relocation inventory

These modules were moved unchanged from `tests/unit/` (identical Git blobs):

- `test_dtlz56_constructive_cardinality_issue175.py`
- `test_dtlz56_constructive_coverage_issue175.py`
- `test_dtlz56_constructive_pool_issue175.py`
- `test_dtlz56_diversification_issue175.py`
- `test_dtlz56_selection_issue175.py`
- `test_dtlz56_shape_survey_issue175.py`
- `test_gt_complete_cost_reference_issue119.py`
- `test_gt_dpf5_allocation_issue119.py`
- `test_gt_dpf5_branch_sampler_compare_issue119.py`
- `test_gt_dtlz56_geometry_balanced_proof_gated_issue213.py`
- `test_gt_dtlz56_paired_proof_gated_replacement_issue213.py`
- `test_gt_dtlz56_proof_gated_continuous_coverage_issue213.py`
- `test_gt_dtlz56_raw_l1_minimax_proof_gated_issue213.py`
- `test_gt_dtlz56_small_scalarization_pilot_issue175.py`
- `test_gt_dtlz56_stratified_medium_pilot_issue175.py`
- `test_gt_dtlz5_candidate157_tolerance_issue175.py`
- `test_gt_dtlz5_final_selection_trace_issue175.py`
- `test_gt_dtlz5_proof_only_maximin_comparison_issue175.py`
- `test_gt_dtlz5_stratified_proof_only_maximin_issue175.py`
- `test_gt_dtlz6_original_scalarization_trace_issue213.py`
- `test_gt_fixed_moea_sensitivity_issue119.py`
- `test_gt_fps_comparison_issue119.py`
- `test_gt_fps_preimage_study_issue119.py`
- `test_gt_geometry_pilot_issue119.py`
- `test_gt_metric_sensitivity_issue119.py`
- `test_gt_reference_sensitivity_issue119.py`
- `test_gt_voronoi_controls_issue119.py`
- `test_hv_gt_refinement_issue89.py`

The historical DPF5 fixed-impact module was physically split: `test_gt_dpf5_fixed_impact_issue119.py` retains its fixed-population study; the two scientific conformity tests are in `tests/scientific/test_scientific_dpf5_fixed_impact_issue119.py`. All test bodies and parameterizations are retained.
