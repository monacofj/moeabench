# Scientific conformity checks

Explicit independent mathematical and scientific implementation checks, separate from ordinary UNIT, INTEGRATION and numerical STABILITY. These are not a certification or a general proof of complete reference coverage. Run `make test-scientific` locally (preferred), `make test-scientific-ci` remotely, or `python test.py --scientific` directly. Use `python test.py --list --scientific` to inspect the selected inventory. Plain unfiltered pytest over tests may execute this scope; use the authoritative runner for ordinary BASIC.

## Relocation inventory

The following files were relocated unchanged from `tests/unit/` (identical Git blobs):

- `test_dtlz56_active_degree_issue175.py`
- `test_dtlz56_continuous_pruning_issue175.py`
- `test_dtlz56_continuous_superset_issue175.py`
- `test_dtlz56_fast_sufficient_issue175.py`
- `test_dtlz56_implicit_original_crosscheck_issue175.py`
- `test_dtlz56_implicit_radial_capacity_issue175.py`
- `test_dtlz56_m6_archived_counterexample_issue175.py`
- `test_dtlz56_outer_bracket_issue175.py`
- `test_dtlz56_outer_scale_issue175.py`
- `test_dtlz56_source_local_derivative_issue175.py`
- `test_dtlz56_upper_prefix_issue175.py`
- `test_dtlz56_upper_threshold_issue175.py`
- `test_gt_angular_cover_issue119.py`
- `test_gt_certified_net_issue119.py`
- `test_gt_complex_mop_invariants_issue119.py`
- `test_gt_dpf3_d2_angular_cover_issue119.py`
- `test_gt_dpf3_global_membership_issue119.py`
- `test_gt_dpf3_nd_angular_cover_issue119.py`
- `test_gt_dpf5_corrected_cover_issue119.py`
- `test_gt_dpf5_finite_sampler_issue119.py`
- `test_gt_dpf5_general_d_issue119.py`
- `test_gt_dpf5_global_membership_issue119.py`
- `test_gt_dpf5_offpareto_issue119.py`
- `test_gt_dpf_branch_diagnostics_issue119.py`
- `test_gt_dpf_equation_probes_issue119.py`
- `test_gt_dpf_high_precision_issue119.py`
- `test_gt_dpf_numerics_kernel_issue119.py`
- `test_gt_dtlz56_energy_recurrence_issue175.py`
- `test_gt_dtlz56_exact_g0_curve_issue175.py`
- `test_gt_dtlz56_exact_same_ray_issue175.py`
- `test_gt_dtlz56_final_selected_small_issue175.py`
- `test_gt_dtlz56_full_radial_face_actual_source_issue175.py`
- `test_gt_dtlz56_full_radial_support_face_issue175.py`
- `test_gt_dtlz56_generalized_positive_g_issue175.py`
- `test_gt_dtlz56_gzero_continuous_cover_issue175.py`
- `test_gt_dtlz56_gzero_offray_dominance_issue175.py`
- `test_gt_dtlz56_higher_production.py`
- `test_gt_dtlz56_last_objective_cap_exclusion_issue175.py`
- `test_gt_dtlz56_open_inner_angle_exclusion_issue175.py`
- `test_gt_dtlz56_original_ps_gzero_offray_issue175.py`
- `test_gt_dtlz56_original_ps_last_objective_cap_issue175.py`
- `test_gt_dtlz56_original_ps_open_inner_exclusion_issue175.py`
- `test_gt_dtlz56_paired_evidence_issue175.py`
- `test_gt_dtlz56_paired_symbolic_audit_issue175.py`
- `test_gt_dtlz56_patch_actual_multiresolution_issue175.py`
- `test_gt_dtlz56_positive_g_global_pf_issue175.py`
- `test_gt_dtlz56_positive_g_open_first_angle_issue175.py`
- `test_gt_dtlz56_rational_interval_issue175.py`
- `test_gt_dtlz56_rational_partition_issue175.py`
- `test_gt_dtlz56_rational_tangent_issue175.py`
- `test_gt_dtlz56_rational_tangent_search_issue175.py`
- `test_gt_dtlz56_second_support_actual_source_issue175.py`
- `test_gt_dtlz56_second_support_full_radial_issue175.py`
- `test_gt_dtlz56_second_support_full_radial_surface_issue175.py`
- `test_gt_dtlz56_second_support_surface_actual_source_issue175.py`
- `test_gt_dtlz56_three_subset_union_cover_issue175.py`
- `test_gt_dtlz56_tight_sine_global_pf_issue175.py`
- `test_gt_dtlz56_two_surface_union_cover_issue175.py`
- `test_gt_dtlz5_candidate157_exact_tolerance_proofs_issue175.py`
- `test_gt_dtlz5_patch_actual_source_cover_issue175.py`
- `test_gt_dtlz5_pool_proof_reach_issue175.py`
- `test_gt_dtlz5_positive_g_patch_cover_issue175.py`
- `test_gt_dtlz5_row10_exact_dominance_issue175.py`
- `test_gt_dtlz5_row10_final_selected_gate_issue175.py`
- `test_gt_dtlz5_source157_proof_gated_refinement_issue175.py`
- `test_gt_dtlz6_exact_offray_witness_issue175.py`
- `test_gt_dtlz6_irrational_radial_support_issue175.py`
- `test_gt_dtlz6_patch_actual_source_cover_issue175.py`
- `test_gt_dtlz6_pool_proof_reach_issue175.py`
- `test_gt_dtlz6_positive_g_patch_cover_issue175.py`
- `test_gt_dtlz6_selected_support_obstruction_issue175.py`
- `test_gt_dtlz6_support_proximity_issue175.py`
- `test_gt_dtlz6_tight_irrational_pf_issue175.py`
- `test_gt_exact_curve_issue119.py`
- `test_gt_exact_grids_issue119.py`
- `test_gt_independent_geometry_issue119.py`
- `test_gt_independent_probes_issue119.py`
- `test_gt_local_angular_issue119.py`
- `test_gt_postfix_quantitative_issue119.py`
- `test_gt_refined_net_issue119.py`
- `test_hv_analytic_dtlz_issue89.py`
- `test_hv_dpf1_degenerate_issue89.py`
- `test_hv_dtlz234_equivalence_issue89.py`
- `test_hv_reference_density_issue89.py`

## Physically split mixed modules

| Original module in tests/unit | Scientific counterpart |
| --- | --- |
| `test_gt_dtlz56_global_radius_issue175.py` | `test_dtlz56_global_radius_scientific_issue175.py` |
| `test_gt_dtlz56_complete_g0_curve_issue175.py` | `test_scientific_dtlz56_complete_g0_curve_issue175.py` |
| `test_gt_dtlz56_decision_witness_issue175.py` | `test_scientific_dtlz56_decision_witness_issue175.py` |
| `test_gt_dtlz56_delta_dominance_issue175.py` | `test_scientific_dtlz56_delta_dominance_issue175.py` |
| `test_gt_dtlz56_singular_angles_issue175.py` | `test_scientific_dtlz56_singular_angles_issue175.py` |
| `test_gt_dtlz56_zero_gap_local_descent_issue175.py` | `test_scientific_dtlz56_zero_gap_local_descent_issue175.py` |
| `test_dtlz56_lowdim_curve.py` | `test_scientific_dtlz56_lowdim_curve.py` |
| `test_dtlz56_objective_descent.py` | `test_scientific_dtlz56_objective_descent.py` |
| `test_gt_dtlz56_independent_membership_issue175.py` | `test_scientific_gt_dtlz56_independent_membership_issue175.py` |
| `test_gt_dtlz56_m4_constructive_production.py` | `test_scientific_gt_dtlz56_m4_constructive_production.py` |
| `test_gt_dtlz9_arc_length_issue119.py` | `test_scientific_dtlz9_arc_length_issue119.py` |
| `test_gt_dpf5_fixed_impact_issue119.py` | `test_scientific_dpf5_fixed_impact_issue119.py` |

The original software-contract complement remains in UNIT except the DPF5 fixed-impact experiment, whose investigative complement lives in docs/research/replay. Every original test body and parametrization is retained. Scientific tests are selected only explicitly; see ADR 0060 for the evidence and certification policy.
