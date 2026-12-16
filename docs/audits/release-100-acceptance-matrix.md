# MoeaBench 1.0.0 — release acceptance matrix

**RF/RS section (#175), reviewed source:** `1d04b3abc5adb50fa4361b7935d96930cf6b4d5a`, 2026-12-08.
This is the RF/RS portion of the single release matrix designated by #247.
Sections 5–7 consolidate the remaining public API contracts under #247. This record is not a new certificate.

## 1. Interpretation and bounded configuration classes

ADR 0059 requires separate mathematical/oracle, execution-environment and
result/provenance gates for the same source, environment and artifact.
ADR 0061 distinguishes mathematical PF/PS from finite RF/RS. ADRs 0056,
0057 and 0058 retain their existing certification, sampling and HV rules.
The approved provisional integration in PR #212 does not waive these gates.

**A** = assured mathematical relation or expressly tested invariant within
the stated scope; **L** = limited historical/source-specific evidence;
**U** = unverified. These are matrix descriptions, not substitutes for
the three certification-gate fields. No row is a full RF adequacy
certificate. A finite observed distance is not a continuous covering
bound. No universal threshold, mixed-dimensional weighting or optimal
sampling is assumed.

Finite classes reviewed: historical representative M=3,5 at n=128,512
and defaults (DTLZ 2,000; DPF 10,000); additional M=2 boundary cases,
M=4/10 and DPF D=2,3 where recorded in linked tests; DTLZ8 nonmultiple
N and DTLZ9 constraint-boundary cases; original DTLZ5/6 M=2/3, M=4,
and M=5,6,10,20,40 with explicit K and budgets below. Evidence outside
these named cases is not extrapolated to arbitrary M,D,N,K or budgets.
Adaptive and externally supplied references do not inherit native
fixed-budget acceptance. The default budgets are policies, not
sufficiency guarantees.

## 2. Native reference matrix

Each row identifies the mathematical/oracle requirement, existing
evidence, assured/limited properties and residual uncertainty.
Paths for native implementations are `moeabench/mops/<MOP>.py`;
the independent public assessment implementation is
`moeabench/mops/gt_assessment.py`.

| MOP / class | Membership (PF/RS) | Component support | Coverage / regularity | Indicator applicability | Evidence / disposition |
|---|---|---|---|---|---|
| DTLZ1, representative M=3,5 | A: nonnegative simplex sum 0.5; L: sampled implementation | A: simplex vertices at eligible budgets | L: finite probes/spacing; U: quantitative adequacy | L: fixed-population sensitivity; conditional continuous HV | E1,E2,E4; retain |
| DTLZ2, M=3,5 | A: positive unit sphere; L: sampled implementation | A: axis anchors at eligible budgets | L: finite probes; U: adequacy | L: sensitivity; conditional continuous HV | E1,E2,E4; retain |
| DTLZ3, M=3,5 | A: same PF as DTLZ2, distinct evaluator | A: axis anchors at eligible budgets | L: finite probes; U: adequacy | L: sensitivity; conditional continuous HV | E1,E2,E4; retain |
| DTLZ4, M=3,5 | A: same PF; L: inverse power-100 precision | A: axis anchors at eligible budgets | L: finite probes; U: high-M inverse error/adequacy | L: sensitivity; conditional continuous HV | E1,E2,E4; retain |
| DTLZ5, M=2,3 | A: exact g=0 curve theorem; L: finite implementation | A: continuous curve characterization; L: sampled endpoints | U: general finite adequacy | finite-reference indicators only | E5; retain |
| DTLZ6, M=2,3 | A: exact g=0 curve theorem; L: finite implementation | A: continuous curve characterization; L: sampled endpoints | U: general finite adequacy | finite-reference indicators only | E5; retain |
| DTLZ5, M=4 | A: exact-real constructive geometry; L: actual n=16,K=1 membership proof | A: mathematical curve + two surfaces; L: constructive sampling, U: complete finite support at arbitrary budgets | L: research covering brackets; U: accepted tolerance | U: general indicator adequacy; finite HV | E5,E6; retain corrected sampler |
| DTLZ6, M=4 | A: exact-real constructive geometry; L: actual n=16,K=1 membership proof | A: mathematical curve + two surfaces; L: constructive sampling, U: complete finite support at arbitrary budgets | L: research covering brackets; U: accepted tolerance | U: general indicator adequacy; finite HV | E5,E6; retain corrected sampler |
| DTLZ5, M=5,6,10,20,40 | L: candidate exact-input rational classification at K=1,n=2000 and K=5/10,n=128 | L: g=0 anchors and positive-radius proposals; U: complete support | L: finite held-out gaps/CV; U: absolute adequacy | L: finite target IGD/IGD+; U: research-use adequacy | E7; approved provisional production integration, no new certificate |
| DTLZ6, M=5,6,10,20,40 | L: same bounded candidate classification, including M10 steering | L: anchors/positive-radius proposals; U: complete support | L: finite held-out gaps/CV, especially large gaps at higher K; U: absolute adequacy | L: finite target IGD/IGD+; U: research-use adequacy | E7; approved provisional production integration |
| DTLZ7, M=3,5 | A: exact Pareto-record parameter intervals | A: 2^(M-1) components; L: eligible-budget occupancy | L: componentwise probes/spacing; U: adequacy | L: sensitivity; finite HV | E1,E2,E8; retain corrected source |
| DTLZ8, M=2,3,4,5,10 | A: published line/patch geometry; L: independent constrained decision tests | A: M=2 line, otherwise central line + M-1 patches; L: occupancy | L: componentwise finite probes; U: weighting and adequacy | U: general sensitivity; finite HV | E1,E3,E8,E9; retain |
| DTLZ9, M=3,5; boundary tests | A: published constrained curve; L: float64 equality-boundary residuals | A: curve endpoints; L: replay | L: equal arc-length quadrature and finite gaps; U: accepted tolerance | L: sensitivity; finite HV | E1,E2,E9; retain |
| DPF1, representative M=3,5,D=2 | A: essential simplex plus linear projection | A: essential vertices at eligible budgets | L: projected finite probes; U: adequacy | L: sensitivity; conditional exact HV only M=3,D=2 | E1,E2,E4; retain |
| DPF2, M=3,5,D=2; D=3 component cases | A: restricted record intervals + monotone redundant projection | A: 2^(D-1) components; L: eligible-budget occupancy | L: projected componentwise probes; U: adequacy | L: sensitivity; finite HV | E1,E2,E8; retain corrected source |
| DPF3, M=3,4,5,10,D=2/3 | A: published global g=0 proof; L: independent equation/precision checks | A: continuous angular domain; L: grid support | A: conditional exact-real complete-grid bound; L: finite probes; U: float64 enclosure/adequacy | U: general sensitivity; finite HV | E1,E3,E8; retain |
| DPF4, M=3,4,5,10,D=2/3 | A: independent published geometry relation; L: equation/precision checks | L: essential angular domain and redundant projection | L: finite probes; U: adequate covering/regularity | U: general sensitivity; finite HV | E1,E3; retain |
| DPF5, M=3,4,5,10,D=2/3 (valid dimensions) | A: published global g=0 proof and P/D boundary; L: equation checks | A: both mathematical branches; L: branchwise sampling | A: conditional complete-grid real-arithmetic bound per branch; L: finite probes; U: float64/absolute adequacy | L: fixed-population sensitivity; U: universal measure/adequacy; finite HV | E1,E3,E8; retain |

A mathematical statement about an entire model is not an assertion that
every float64 reference produced by the implementation is correct.
For other admissible configurations and unlisted budgets, numerical
membership, component coverage, regularity and indicator adequacy remain
U unless separately evidenced. Native aligned RS rows follow ADR 0061;
alignment by evaluation is not an independent feasibility proof. External
objective-only RFs need not have RS. DTLZ8/9 feasible-population extraction
(#50) is functional qualification, not RF acceptance. FAIR/Closeness
and historical Headway are unavailable (#78/#81).

## 3. Evidence register and three-gate disposition

| ID | Evidence identity / scope | Mathematical/oracle gate | Environment gate | Result gate / applicability |
|---|---|---|---|---|
| E1 | [#119 quantitative checkpoint](../research/gt-issue119/gt-postfix-quantitative-evidence.md), PR #152, a7d837314803f2f82137290d508d0654a0c8db88; 72 combinations, 12 MOPs × M=3/5 × n=128/512/default | L: independent residuals where available; counts and replay, not all membership | U: no current same-artifact certificate established here | L: recorded all counts, uniqueness, replay; historical results only |
| E2 | Same report, 1a796041490cb518bcfe266bbe3fcf90eec29b25; independent 512 probes, seeds 11941–11943, eight MOPs; 48 fixed-population IGD+ comparisons | L: independent finite probes and observed sensitivity | U | L: source-bound historical measurements, no adequacy threshold |
| E3 | [Independent geometry](../research/gt-issue119/gt-independent-oracles-evidence.md), PR #153; M=3/4/5/10, 96 scenarios, 38 component groups; [DPF3 proof](../research/gt-issue119/gt-dpf3-global-pareto-proof-issue119.md), [DPF5 proof](../research/gt-issue119/gt-dpf5-global-pareto-proof-issue119.md), [DPF3 cover](../research/gt-issue119/gt-dpf3-nd-cover-and-acceptance-issue119.md), [DPF5 cover](../research/gt-issue119/gt-dpf5-angular-cover-candidate-issue119.md), [indicator impact](../research/gt-issue119/gt-dpf5-paired-indicator-impact-issue119.md) | A: scoped mathematical proofs; L: observed numerical geometry | U | L: historical results, conditional bounds are exact-real only |
| E4 | [ADR 0058](../adr/0058-scalar-absolute-hv-certified-reference.md), existing HV tests including [policy](../../tests/unit/test_hv_absolute_reference_policy_issue89.py) | A: exact denominator formulas under the ADR conditions | U for new release certificate | L: established formula contract; no extrapolation to arbitrary RF |
| E5 | [RF specification](../rf.md), section 3.6; [low-dimensional proof test](../../tests/scientific/test_scientific_dtlz56_lowdim_curve.py), [M4 characterization](../research/dtlz56-m4-exact-pf.md), [coverage brackets](../research/dtlz56-m4-coverage-bracket.md) | A: exact-real scope; L: finite sample experiments | U for whole-reference acceptance | L: mathematical proofs reusable, not a portable result certificate |
| E6 | [CI 46773022083](https://github.com/monacofj/moeabench/actions/runs/46773022083), job 143091194805, source 5a7a7fe198a97938d9f8c8e7b55b889fcb4b73f4; #209/#213 closure; [current scientific test](../../tests/scientific/test_scientific_gt_dtlz56_m4_constructive_production.py) | A: actual 16 decisions per M4/K1 problem globally PF under independent exact-input proof | L: historical CI; U for new portable certificate | L: M4 sampler blob unchanged at reviewed revision, dispatch changed elsewhere; #209/#213 recorded classifier identity at prior main; no full current pipeline identity assertion |
| E7 | [Default-budget results](../research/experiments/2026-12-06-dtlz56-default-budget-results.md), source 1be1c844608724e5a597b24868a9435295d120ba, two linked local attempts; 30 configurations, 22,560 row occurrences each, all classified globally PF | L: exact-input classification of candidate rows, no complete-domain proof | L: 41/41 stability in first attempt; U: independent portable gate | L: same-platform digests/replay, summary comparison not replay of all 824 manifest entries; candidate script retained, production dispatch and helper relocation changed; no claim of identical whole pipeline |
| E8 | [#78 disposition](../rf.md#104-release-disposition-of-historical-fair-analytical-sources-78), PR #262; historical PR #79 and #119 repairs | L: source-specific independent evidence | U for full certification | L: disposition remains applicable to unchanged five MOP files, not historical FAIR baseline validation |
| E9 | [DTLZ8 geometry](../../tests/unit/test_dtlz8_published_geometry_issue119.py), [DTLZ9 arc](../../tests/scientific/test_scientific_dtlz9_arc_length_issue119.py), [constrained adapters](../../tests/unit/test_constrained_adapter_matrix.py); #50 CI 48144816901 | L: scoped geometry and independent quadrature; functional extraction | L: historical BASIC CI | L: functional 12 adapter combinations; no full RF certification |
| E10 | [Assessment contract](../../tests/unit/test_gt_assessment_contract.py), [paired references](../../tests/unit/test_paired_reference_contract.py), [RF/RS persistence](../../tests/unit/test_rf_rs_persistence_contract.py), [adaptive](../../tests/unit/test_rf_adaptive_calibration.py), [manifest tool](../../scripts/audit/gt_evidence_manifest.py) | L: diagnostic and integrity contracts | U for scientific output | L: read-only assessment, provenance and alignment; manifest integrity is not certification |

Source identity inspection at the reviewed revision: compared Git trees
against E7 and E6. All twelve non-DTLZ5/6 native class files, BaseDPF,
DTLZ7 interval and DTLZ8 geometry kernels and M4 sampler matched both
revisions; E7 qualification script matched. DTLZ5/6 classes, shared
dispatch, BaseMop and assessor differ; higher-dimensional production
helper and relocated proof modules are new relative to E7. Thus reuse
proofs and bounded historical observations without asserting byte-identical
end-to-end execution. Historical artifacts were not re-downloaded or
fully replayed; no formal certificate was newly issued. The current
BASIC run 48144816901 passed 814/814 at #50 candidate ddef92f;
ordinary regression success is not an independent scientific gate.

## 4. Release disposition and remaining verification

No known unresolved current false-Pareto example was identified in this
bounded review. The historical M4 defects #209/#213 were corrected and
the older M>4 scalarizer replaced in #212. The approved integration
explicitly remains provisional regarding full higher-dimensional
support. Preserve original mathematical evaluators, fixed budgets,
baselines, tests and ADRs. Do not promote unverified properties.

For fixed RF comparisons, hold RF identity, scale and normalization
constant. GD/GD+ distance to a finite RF is not automatically distance
to the continuum; IGD/IGD+ depend on the finite reference distribution.
HV absolute uses the exact continuous denominator only under all ADR
0058 conditions (DTLZ1–4; special DPF1 M3/D2); otherwise sampled RF
denominator may yield values above 1. No clipping or universal guarantee.
Monte Carlo numerator uncertainty remains separate.

The mandatory release claim is the documented reference/diagnostic
contract and scoped evidence, not universal certified finite adequacy.
A stronger claim with any missing ADR 0059 gate remains blocked.
No compatible study needs rerunning solely for this inventory. Formal
release environment and distribution verification remain #248; the remaining public contracts are consolidated below without duplicating this RF/RS section. Broader mathematical completeness,
adaptive/reference quality and indicator sensitivity remain #176/#215/#228.
No new study, tolerance, certificate or baseline is authorized here.


## 5. Public API acceptance (#247)

Reviewed main: `e9a4fd1e5bcbc169041fd8b4f7e4bf2670d231df`, 2026-12-08.
Inventory authority: [API reference](../reference.md), [API map](../api_sheet.md),
[user guide](../userguide.md), and accepted ADR lineage. Only canonical
documented behavior is assessed; internal helpers and historical
experimental endpoints are not new public promises.

Evidence F1 is the actual BASIC execution
[48144816901](https://github.com/monacofj/moeabench/actions/runs/48144816901)
on candidate merge tree `5ce9e131` (PR head ddef92f): 757 unit,
16 integration, 41 stability, 814/814 passed. Logs were inspected for
individual passing test modules and final totals. Git recursive-tree
comparison with the reviewed main shows exactly five changed paths:
README.md, docs/mops.md, docs/rf.md, docs/userguide.md and this matrix.
All production, tests, runner, dependency and workflow blobs are
unchanged (118 production paths, 273 test paths). Thus F1 is applicable
as ordinary functional/numerical-regression evidence by source identity,
not a new formal numeric, performance or scientific certificate.
Unless stated otherwise the test files below were observed passing in F1;
paths are relative to tests/unit or tests/integration respectively.
Evidence is scoped to executed cases, not universal input/backend support.

| Public contract and governing decisions | Existing evidence (F1 unless noted) | Assured quality / limits | Disposition / minimal missing verification |
|---|---|---|---|
| Canonical namespaces, experiment constructor, Run, defaults; ADRs 0001, 0039, 0062 | unit/test_api_surface.py, test_api_breakage_expected.py, test_experiment.py; integration/test_full_walkthrough_smoke.py | A: canonical facade and experiment workflows; L: exercised configurations | Retain; no new universal promise |
| Experiment run/repeat/append, stop criteria, silent execution, metadata and seeds; 0002, 0012, 0038, 0045 | unit/test_experiment.py, test_nsga2_seed_issue75.py, test_nsga3_seeding.py, test_pymoo_behavioral_oracle_issue63.py, test_pymoo_mutation_policy.py; integration/test_full_walkthrough_smoke.py | A: tested behavior, deterministic component seed allocation; L: stochastic results are not bitwise portable in arbitrary environments | Retain |
| Native MOP and MOEA selection, configuration and extensibility; 0002, 0006 | unit/test_moead_config.py, test_unsga3.py, test_nsga2_constraints.py, test_pymoo_behavioral_oracle_issue63.py; E1–E10 | A: tested native cases; L: custom plugins depend on their implementation and backend contracts | Retain, scientific RF limits in sections 1–4 |
| Custom MOP evaluation, optional ps/pf and custom MOEA protocol; 0061, 0002 | unit/test_paired_reference_contract.py, test_gt_source_protocol_contracts.py, test_experiment.py; integration/test_gt_empirical_search_contract.py | A: tested reference-source behavior; no automatic certificate for subclasses or arbitrary plugin solvers | Retain; user-defined plugin validity remains user responsibility |
| Experiment/Run/Population/SmartArray indexing, history, objectives/variables, cloud delegation and optimal references; 0001, 0012, 0039, 0061 | unit/test_core_population.py, test_experiment.py, test_consistency_regression.py; integration/test_structure_pipeline.py, test_full_walkthrough_smoke.py | A: tested hierarchy and array extraction; finite optimal reference is not mathematical truth | Retain |
| Feasible/infeasible and ND/dominated filters; rank zero sentinel, aligned history, old constrained archives; #50 | unit/test_constrained_population_issue50.py, test_constrained_adapter_matrix.py; integration/test_structure_pipeline.py | A: 12 native combinations DTLZ8/9 x six MOEAs, M3, population40, generations4, seed7; true F/G reconstruction and persistence. L: deterministic reevaluation assumption, no convergence certification | Retain; historical constrained archives without aligned constraints explicitly restricted |
| RF/RS calibration, assessment, snapshots, empirical and adaptive references; 0057,0059,0061 | E1–E10; unit/test_gt_calibration_independent.py, test_reference_front_properties.py, test_rf_adaptive_calibration.py, test_rf_rs_persistence_contract.py; integration/test_gt_empirical_search_contract.py | A: tested read-only, provenance and alignment contracts; L/U: membership/coverage/indicator limits above | Retain; no duplicate scientific matrix |
| Conventional HV raw/rel/abs, reference geometry, exact/MC selection and diagnostics; 0020,0042,0043,0047,0058 | unit/test_independent_metric_oracles.py, test_hypervolume_reference.py, test_mc_hypervolume.py, test_absolute_hv_contract_guard.py, test_hv_absolute_reference_policy_issue89.py; E4 | A: hand-computed geometry, fixed final denominator and conditional exact formula; L: MC and finite RF error, sampled abs can exceed 1 | Retain; no universal upper bound |
| Ordinal HV raw/rel; 0044,0046 | unit/test_ordinal_hypervolume.py | A: tested ordinal semantics, relative denominator, prefix invariance; abs unsupported | Retain |
| GD/GD+/IGD/IGD+/EMD/front_ratio; 0022,0034 | unit/test_independent_metric_oracles.py, test_metrics.py, test_dpf3_emd_regression.py, test_constrained_population_issue50.py; integration/test_metrics_pipeline.py | A: tested scalar metric contracts and small independent examples; L: finite RF sensitivity and constrained feasibility conventions | Retain; no general indicator ranking guarantee |
| MetricMatrix indexing, selectors, reductions, report and views; 0034 | unit/test_metrics.py, test_metric_matrix_report.py, test_report_contract.py; integration/test_metrics_pipeline.py | A: tested result shape, selectors, report behavior | Retain |
| Performance comparison and semantic aliases; 0010,0039 | unit/test_stats.py, test_compare_aliases.py, test_compare_result_contract.py, test_statistical_nonrejection_issue58.py; integration/test_compare_pipeline.py | A: tested statistical/result contracts; nonrejection is not proof of equivalence; assumptions and sample sizes matter | Retain |
| Topographic comparison and spatial distributions; 0014,0039 | unit/test_stats.py, test_topo_density.py, test_compare_aliases.py, test_compare_result_contract.py; integration/test_compare_pipeline.py | A: tested distribution comparison and dispatch; L: finite sample and chosen axes/statistical method | Retain |
| Attainment and attainment gap; 0010,0014 | unit/test_stats.py, test_visual_safety.py; integration/test_attainment_pipeline.py | A: tested surface/result pipeline; L: supported dimensional and rendering cases | Retain; no universal continuous surface claim |
| Ranks, strata, tiers and structural EMD; 0007–0009,0041, #50 | unit/test_core_population.py, test_stats.py, test_constrained_population_issue50.py; integration/test_structure_pipeline.py | A: tested strict dominance, rank/strata separation and joint competition; infeasible rank zero is not a Pareto layer | Retain |
| View topology, history, spread, density, bands, gap, ranks, strata, tiers and styles; 0013,0014,0040 | unit/test_view_perf.py, test_topo_density.py, test_style_palette.py, test_visual_safety.py; integration/test_view_dispatch_pipeline.py, test_topology_gt_protocol.py, test_display_cleanup.py | A: tested canonical result inputs and dispatch; L: backend/display-dependent appearance | Retain; no exhaustive browser/notebook rendering guarantee |
| Reportable rich results, show/Markdown behavior; 0010,0038 | unit/test_report_contract.py, test_metric_matrix_report.py, test_compare_result_contract.py, test_system.py; integration/test_display_cleanup.py | A: tested output and return conventions | Retain |
| Save/load all/config/data, ZIP, scientific metadata, RF/RS and constrained history; 0011,0032,0050,0061,0062 | unit/test_selective_persistence_contracts.py, test_rf_rs_persistence_contract.py, test_constrained_population_issue50.py; integration/test_persistence_pipeline.py | A: tested selective roundtrip and metadata; L: historical archive compatibility is not universal, no untrusted archive execution guarantee | Retain |
| system.version/info/output/check_dependencies and read-only verification; 0050,0056 | unit/test_system.py, test_release_version_consistency_issue119.py, test_environment_verification.py, test_certification_lifecycle.py, test_stability_separation_contract.py | A: tested diagnostics, provenance and version; L: MATCH is environment/evidence-specific, not universal verification | Retain; dependency classification #55 and final install #248 remain separate |
| system.export_objectives/export_variables: Experiment, Run, Population, ndarray CSV | unit/test_system.py (general utilities), integration/test_full_walkthrough_smoke.py; current system.py inspected | L: implemented dispatch and NumPy import before ndarray branch; direct isolated ndarray CSV behavior not established by system tests | Minimal remaining check: installed-wheel smoke in #248, both exports with known 2x2 arrays, read CSV and assert headers/values. No code change here |
| FAIR/Closeness/Headway and removed pre-release interfaces; 0061,0062, #78/#81 | unit/test_api_breakage_expected.py, test_api_surface.py; [RF historical boundaries](../rf.md#105-historical-faircloseness-calibration-boundary-for-100-81) | A: tested absence of experimental interfaces; historical results explicitly unavailable/not certified | Retain boundaries; no restoration or research |
| Numerical/performance verification lifecycle and evidence integrity; 0050,0056,0060,0063 | unit/test_certification_lifecycle.py, test_performance_certification_contract.py, test_performance_numeric_prerequisite.py, test_performance_numeric_provenance_issue65.py, test_source_identity.py; integration/test_performance_measurement_adapter.py | A: tested workflow contracts; U: final release-specific formal certificates until actual gates pass | #248 mandatory release verification, not undertaken by #247 |

## 6. Remaining checks and scope boundary

No incompatible API or policy change is authorized by this matrix.
Documentation inconsistencies are corrected only to match existing
accepted behavior. F1 does not confer a 1.0.0 release certificate.
The final installed-wheel smoke must include the two CSV exports
described above, as part of #248, and verify public import/version,
packaged resources and required certification gates there. The dependency
classification and its acceptance remain #55. Neither issue is performed
or closed by this review. No existing regression, baseline, certificate
or ADR has been modified.

## 7. Review and freeze

This finite matrix consolidates #175 and #247 at the reviewed source.
The explicit limited and unverified scientific claims remain so.
No new quantitative tolerances, research experiments, public methods,
removals or certificate renewals are required for this documentary
consolidation. Freeze this inventory on merge; reopen only for a
concrete invalidation (changed relevant source, evidence, mandatory
claim or an actual failing required verification). Final publication
remains conditional on #55/#248 and the governing ADRs.
