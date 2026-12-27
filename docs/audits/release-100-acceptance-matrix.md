# MoeaBench 1.0.0 — release acceptance matrix

**Review date: December 8, 2026.** This document records what was known
about the native Pareto references and the public API at that review. It
does not certify a distribution or claim that later changes have been
retested. The main conclusion is that a sample can contain correct
Pareto points and still miss important parts of the front. This matters
especially for the original DTLZ5 and DTLZ6 with four or more objectives.

## 1. How to read the matrix

The **Pareto set (PS)** consists of feasible decisions for which no
other feasible decision improves one objective without worsening another.
The **Pareto front (PF)** is their image in objective space. These are
the mathematical ground truth. A **reference front (RF)** is a finite
set of objective vectors used to represent the PF; a **reference set
(RS)** stores the corresponding decision vectors when available. An
objective-only RF can be useful, but it does not by itself establish
that particular decision vectors are feasible or aligned with its rows.

### What each column asks and how it is assessed

| Column | Question | How the evidence is obtained |
|---|---|---|
| **Membership** | Does an RF point lie on the true front? Does its paired RS row represent a feasible Pareto-optimal decision? | Use an independent derivation, analytic invariant, rigorous dominance check, or suitable independent numerical oracle. For example, DTLZ1's front lies on the nonnegative simplex with objective sum 0.5. When decision rows are available, check their feasibility and whether independent evaluation reproduces the paired objectives within the stated tolerance. Nondominance *within the sample* is not evidence of global Pareto optimality. |
| **Component support** | Are known disconnected pieces, branches, or required extreme points represented? | Where the geometry provides independent labels, assign rows to each named part and count them; for required extrema, test their presence at eligible budgets. A component with no rows is missing from the sample, not at zero distance from it. A nonzero count establishes presence, not adequate coverage. Here “component” can mean a named geometric part even when two parts touch. |
| **Coverage / regularity** | Are there holes between the sample and the front, and is the sample unevenly spaced? | Where independent front probes are available, find the closest distinct RF point to each probe by Euclidean distance in the original objective coordinates; report mean and maximum gaps. For named components, also measure against rows in the same component. For regularity, find each distinct RF point's nearest *other* point and report the mean, maximum and coefficient of variation (standard deviation divided by the mean), within each named component where supported. Separate rigorous covering bounds from probe measurements: the largest observed gap is not an upper bound over the continuous front. |
| **Indicator applicability** | What conclusions can a metric support with this reference? | Where studied, keep the approximation being evaluated, objective scale and normalization fixed and vary the finite reference, then measure whether the indicator changes. This measures sensitivity, not universal adequacy. An independently proved continuous hypervolume denominator is a separate, conditional result. |
| **Evidence / disposition** | What supports the claim, and what was accepted for the release? | The evidence codes refer to the summaries in §3. The disposition is a reviewed decision, not a calculated score: **retain** keeps the stated implementation and scope; **provisional integration** permits use without asserting complete coverage or certification. |

For example, a sample containing points from only one disconnected part
of DTLZ7 could pass membership and show even spacing within that part,
while failing to represent the other parts. The columns intentionally
do not collapse into a single pass/fail score. In particular, spacing is
not a license to combine components of different intrinsic dimensions
with an assumed common weight.

To inspect one candidate without changing a calibrated reference:

```python
import moeabench as mb

mop = mb.mops.DTLZ7(M=3)
assessment = mop.assess_rf(n_points=512, probes=128, seed=0)
```

Here `n_points` is the requested reference budget, not the number of
independent probes. Read the membership and component checks separately
from the gap and spacing diagnostics. The call does not install, save or
certify the sample.

**A** means an established mathematical statement or a tested invariant,
within the stated scope. **L** means limited evidence, for example an
observation on a particular sample or runtime. **U** means unverified,
not disproved. A mathematical **A** does not automatically apply to
every floating-point output. No row certifies overall finite adequacy.

### What certification would require

The certification policy requires three separate checks on the same
software, environment and artifact:

1. **Mathematics:** show that an independent oracle or proof supports the
   claimed property. The routine being checked cannot be its own oracle.
2. **Environment:** record the execution environment and pass the approved
   numerical stability checks in that environment.
3. **Result and provenance:** identify the configuration, reference
   origin, budgets, seeds, numerical settings and output; independently
   check representative results against justified tolerances.

Missing evidence blocks certification of the corresponding claim; it does
not, by itself, prohibit ordinary use. This matrix does not introduce a
new acceptance threshold, reference artifact or certificate.

In the tables, **M** is the number of objectives, **D** the number of
essential objectives in DPF, **N** the number of decision variables,
**K** a size parameter for distance variables, and **n** the requested
number of reference points. The distance function **g** is the one
defined by each DTLZ model. The reviewed classes include M=3,5 at n=128,512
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

| Problem and configuration | Membership (PF/PS) | Component support | Coverage / regularity | Indicator applicability | Evidence / disposition |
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
U unless separately evidenced. When native calibration retains aligned RS
rows, each decision is paired with the objectives it generated; that
alignment is not an independent feasibility proof. An external RF may
contain objectives only. Extracting feasible populations from constrained
runs was tested separately from the adequacy of their references. The
experimental FAIR/Closeness and historical Headway interfaces are not
available in this release.

## 3. Evidence register and three-gate disposition

The summaries below explain what was done and what it establishes. Links
to in-tree reports and tests are provided for readers who want the methods
or reproducible details, not as prerequisites for reading the verdict.

| ID | What was assessed | Mathematical/oracle gate | Environment gate | Result gate / applicability |
|---|---|---|---|---|
| E1 | [Quantitative sampler study](../research/gt-issue119/gt-postfix-quantitative-evidence.md): 72 combinations (12 problems × two objective counts × three budgets). Recorded point counts, uniqueness and repeatability; checked geometric residuals where an independent formula was available. | L: not a membership test for every case | U: no same-artifact certificate established here | L: historical measurements only |
| E2 | The same study used independent sets of 512 probes with seeds 11941–11943 for eight problems and measured IGD+ on fixed populations in 48 comparisons. | L: finite probes and measured sensitivity | U | L: historical results, no adequacy threshold |
| E3 | [Independent geometry study](../research/gt-issue119/gt-independent-oracles-evidence.md): 96 scenarios and 38 component groups across M=3,4,5,10. Separate proofs established global membership results for [DPF3](../research/gt-issue119/gt-dpf3-global-pareto-proof-issue119.md) and [DPF5](../research/gt-issue119/gt-dpf5-global-pareto-proof-issue119.md); conditional grid covering bounds apply to [DPF3](../research/gt-issue119/gt-dpf3-nd-cover-and-acceptance-issue119.md) and [DPF5](../research/gt-issue119/gt-dpf5-angular-cover-candidate-issue119.md). A [paired study](../research/gt-issue119/gt-dpf5-paired-indicator-impact-issue119.md) measured indicator sensitivity. | A: scoped proofs; L: measured numerical geometry | U | L: historical results; grid bounds are in exact real arithmetic, not floating-point enclosures |
| E4 | [Hypervolume policy tests](../../tests/unit/test_hv_absolute_reference_policy_issue89.py) check when the denominator may be the exact continuous volume rather than a sampled volume. See §4 for the conditions. | A: exact formulas under those conditions | U for a new release certificate | L: established formula contract, not applicable to arbitrary RFs |
| E5 | Independent arguments characterize the [low-dimensional curve](../../tests/scientific/test_scientific_dtlz56_lowdim_curve.py) and the [four-objective geometry](../research/dtlz56-m4-exact-pf.md); separate [coverage experiments](../research/dtlz56-m4-coverage-bracket.md) examine finite samples. | A: exact-real geometry; L: finite experiments | U for whole-reference acceptance | L: reusable mathematical proofs, not a portable result certificate |
| E6 | An [independent proof test](../../tests/scientific/test_scientific_gt_dtlz56_m4_constructive_production.py) checked 16 actual decisions for each four-objective problem at K=1. | A: global membership of those exact inputs | L: historical hosted run; U for a new portable certificate | L: the sampler was unchanged at review, but the full dispatch path was not established identical |
| E7 | [Higher-dimensional candidate study](../research/experiments/2026-12-06-dtlz56-default-budget-results.md): two local attempts, 30 configurations and 22,560 row occurrences per attempt, all classified as globally Pareto-optimal. | L: exact-input classification of sampled rows, not a complete-domain proof | L: 41/41 stability checks in the first attempt; U for independent portability | L: same-platform comparison and replay evidence; not a replay of all 824 manifest entries, nor proof that the production path is identical |
| E8 | A [review of analytical sources](../rf.md#104-release-disposition-of-historical-fair-analytical-sources-78) distinguished the repaired native geometry from old experimental FAIR reference data. | L: independent evidence for the particular implementations | U for full certification | L: applies to the five unchanged problem implementations, not to historical FAIR baselines |
| E9 | Tests independently checked [DTLZ8 geometry](../../tests/unit/test_dtlz8_published_geometry_issue119.py), [DTLZ9 arc-length sampling](../../tests/scientific/test_scientific_dtlz9_arc_length_issue119.py), and [feasible-history extraction](../../tests/unit/test_constrained_adapter_matrix.py) in 12 problem–solver combinations. | L: scoped geometry, quadrature and functional checks | L: historical BASIC verification | L: no whole-reference certificate |
| E10 | [Assessment contract](../../tests/unit/test_gt_assessment_contract.py), [paired references](../../tests/unit/test_paired_reference_contract.py), [RF/RS persistence](../../tests/unit/test_rf_rs_persistence_contract.py), [adaptive](../../tests/unit/test_rf_adaptive_calibration.py), [manifest tool](../../scripts/audit/gt_evidence_manifest.py) | L: diagnostic and integrity contracts | U for scientific output | L: read-only assessment, provenance and alignment; manifest integrity is not certification |

The review checked which parts of the tested implementation were still
unchanged. The 12 other native problem classes, the DPF base class, the
DTLZ7 and DTLZ8 geometry routines and the four-objective sampler were
unchanged relative to E6 and E7. The E7 study procedure was unchanged,
but the DTLZ5/6 classes, their dispatch, the shared MOP base class and
the assessor differed; the higher-dimensional implementation helper and
relocated proof modules were new relative to E7. The results therefore
support the proofs and bounded observations, not an identical execution
of the entire production pipeline. Historical artifacts were not fully
replayed; no new certificate was issued.

## 4. Release disposition and remaining verification

No known unresolved current false-Pareto example was identified in this
bounded review. The four-objective sampler was corrected, and the older
search based on scalarizing the higher-dimensional problem was replaced
by a generator based on sufficient membership conditions. The integration
explicitly remains provisional regarding full higher-dimensional
support. Preserve original mathematical evaluators, fixed budgets,
baselines, tests and ADRs. Do not promote unverified properties.

For fixed RF comparisons, hold RF identity, scale and normalization
constant. GD/GD+ distance to a finite RF is not automatically distance
to the continuum; IGD/IGD+ depend on the finite reference distribution.
Absolute hypervolume uses an exact continuous denominator only for the
verified original DTLZ1–4 geometries and the eligible original DPF1 case
with M=3 and D=2. This requires an unmodified built-in model, analytical
calibration owned by the problem, normalization bounds equal to the
proved ideal and nadir, and a normalized reference point of 1.1 in
each objective. In other cases, the denominator is the hypervolume of
the finite RF; the ratio can exceed 1 and is not clipped. Uncertainty
from a Monte Carlo numerator is a separate matter.

The mandatory release claim is the documented reference/diagnostic
contract and scoped evidence, not universal certified finite adequacy.
A stronger claim remains uncertified if any of the three checks in §1
is missing. No compatible study needs rerunning solely for this inventory.
Release environment and distribution verification remain separate from
this review. Broader mathematical completeness, adaptive reference
quality and indicator sensitivity remain open scientific questions. No
new study, tolerance, certificate or baseline is authorized here.


## 5. Public API acceptance

This section assesses behavior promised in the [API reference](../reference.md),
[API map](../api_sheet.md) and [user guide](../userguide.md). It does not
turn internal helpers or experimental endpoints into public promises.

**F1** is the ordinary BASIC test execution inspected for this review:
757 unit, 16 integration and 41 numerical-stability checks passed
(814 of 814). Only documentation changed between the execution and the
source reviewed here; production code, tests, runner, dependencies and
workflows were identical. The results are evidence for those functional
and numerical-regression cases at the time of review, not a formal
numerical, performance or scientific certificate.
Unless stated otherwise the test files below were observed passing in F1;
paths are relative to tests/unit or tests/integration respectively.
Evidence is scoped to executed cases, not universal input/backend support.

| Public contract | Existing evidence (F1 unless noted) | Assured quality / limits | Disposition / minimal missing verification |
|---|---|---|---|
| Canonical namespaces, experiment constructor, Run, defaults | unit/test_api_surface.py, test_api_breakage_expected.py, test_experiment.py; integration/test_full_walkthrough_smoke.py | A: canonical facade and experiment workflows; L: exercised configurations | Retain; no new universal promise |
| Experiment run/repeat/append, stop criteria, silent execution, metadata and seeds | unit/test_experiment.py, test_nsga2_seed_issue75.py, test_nsga3_seeding.py, test_pymoo_behavioral_oracle_issue63.py, test_pymoo_mutation_policy.py; integration/test_full_walkthrough_smoke.py | A: tested behavior, deterministic component seed allocation; L: stochastic results are not bitwise portable in arbitrary environments | Retain |
| Native MOP and MOEA selection, configuration and extensibility | unit/test_moead_config.py, test_unsga3.py, test_nsga2_constraints.py, test_pymoo_behavioral_oracle_issue63.py; E1–E10 | A: tested native cases; L: custom plugins depend on their implementation and backend contracts | Retain, scientific RF limits in sections 1–4 |
| Custom MOP evaluation, optional ps/pf and custom MOEA protocol | unit/test_paired_reference_contract.py, test_gt_source_protocol_contracts.py, test_experiment.py; integration/test_gt_empirical_search_contract.py | A: tested reference-source behavior; no automatic certificate for subclasses or arbitrary plugin solvers | Retain; user-defined plugin validity remains user responsibility |
| Experiment/Run/Population/SmartArray indexing, history, objectives/variables, cloud delegation and optimal references | unit/test_core_population.py, test_experiment.py, test_consistency_regression.py; integration/test_structure_pipeline.py, test_full_walkthrough_smoke.py | A: tested hierarchy and array extraction; finite optimal reference is not mathematical truth | Retain |
| Feasible/infeasible and ND/dominated filters; rank zero sentinel, aligned history, old constrained archives | unit/test_constrained_population_issue50.py, test_constrained_adapter_matrix.py; integration/test_structure_pipeline.py | A: 12 native combinations DTLZ8/9 x six MOEAs, M3, population40, generations4, seed7; true F/G reconstruction and persistence. L: deterministic reevaluation assumption, no convergence certification | Retain; historical constrained archives without aligned constraints explicitly restricted |
| RF/RS calibration, assessment, snapshots, empirical and adaptive references | E1–E10; unit/test_gt_calibration_independent.py, test_reference_front_properties.py, test_rf_adaptive_calibration.py, test_rf_rs_persistence_contract.py; integration/test_gt_empirical_search_contract.py | A: tested read-only, provenance and alignment contracts; L/U: membership/coverage/indicator limits above | Retain; no duplicate scientific matrix |
| Conventional HV raw/rel/abs, reference geometry, exact/MC selection and diagnostics | unit/test_independent_metric_oracles.py, test_hypervolume_reference.py, test_mc_hypervolume.py, test_absolute_hv_contract_guard.py, test_hv_absolute_reference_policy_issue89.py; E4 | A: hand-computed geometry, fixed final denominator and conditional exact formula; L: MC and finite RF error, sampled abs can exceed 1 | Retain; no universal upper bound |
| Ordinal HV raw/rel | unit/test_ordinal_hypervolume.py | A: tested ordinal semantics, relative denominator, prefix invariance; abs unsupported | Retain |
| GD/GD+/IGD/IGD+/EMD/front_ratio | unit/test_independent_metric_oracles.py, test_metrics.py, test_dpf3_emd_regression.py, test_constrained_population_issue50.py; integration/test_metrics_pipeline.py | A: tested scalar metric contracts and small independent examples; L: finite RF sensitivity and constrained feasibility conventions | Retain; no general indicator ranking guarantee |
| MetricMatrix indexing, selectors, reductions, report and views | unit/test_metrics.py, test_metric_matrix_report.py, test_report_contract.py; integration/test_metrics_pipeline.py | A: tested result shape, selectors, report behavior | Retain |
| Performance comparison and semantic aliases | unit/test_stats.py, test_compare_aliases.py, test_compare_result_contract.py, test_statistical_nonrejection_issue58.py; integration/test_compare_pipeline.py | A: tested statistical/result contracts; nonrejection is not proof of equivalence; assumptions and sample sizes matter | Retain |
| Topographic comparison and spatial distributions | unit/test_stats.py, test_topo_density.py, test_compare_aliases.py, test_compare_result_contract.py; integration/test_compare_pipeline.py | A: tested distribution comparison and dispatch; L: finite sample and chosen axes/statistical method | Retain |
| Attainment and attainment gap | unit/test_stats.py, test_visual_safety.py; integration/test_attainment_pipeline.py | A: tested surface/result pipeline; L: supported dimensional and rendering cases | Retain; no universal continuous surface claim |
| Ranks, strata, tiers and structural EMD | unit/test_core_population.py, test_stats.py, test_constrained_population_issue50.py; integration/test_structure_pipeline.py | A: tested strict dominance, rank/strata separation and joint competition; infeasible rank zero is not a Pareto layer | Retain |
| View topology, history, spread, density, bands, gap, ranks, strata, tiers and styles | unit/test_view_perf.py, test_topo_density.py, test_style_palette.py, test_visual_safety.py; integration/test_view_dispatch_pipeline.py, test_topology_gt_protocol.py, test_display_cleanup.py | A: tested canonical result inputs and dispatch; L: backend/display-dependent appearance | Retain; no exhaustive browser/notebook rendering guarantee |
| Reportable rich results, show/Markdown behavior | unit/test_report_contract.py, test_metric_matrix_report.py, test_compare_result_contract.py, test_system.py; integration/test_display_cleanup.py | A: tested output and return conventions | Retain |
| Save/load all/config/data, ZIP, scientific metadata, RF/RS and constrained history | unit/test_selective_persistence_contracts.py, test_rf_rs_persistence_contract.py, test_constrained_population_issue50.py; integration/test_persistence_pipeline.py | A: tested selective roundtrip and metadata; L: historical archive compatibility is not universal. Load serialized archives only from trusted sources. | Retain |
| system.version/info/output/check_dependencies and read-only verification | unit/test_system.py, test_release_version_consistency_issue119.py, test_environment_verification.py, test_certification_lifecycle.py, test_stability_separation_contract.py | A: tested diagnostics, provenance and version; L: MATCH is environment/evidence-specific, not universal verification | Retain; dependency classification and isolated installation remain separate |
| system.export_objectives/export_variables: Experiment, Run, Population, ndarray CSV | unit/test_system.py (general utilities), integration/test_full_walkthrough_smoke.py; current system.py inspected | L: implemented dispatch and NumPy import before ndarray branch; direct isolated ndarray CSV behavior not established by system tests | Minimal remaining check: installed-wheel smoke test, both exports with known 2x2 arrays, read CSV and assert headers/values. No code change here |
| FAIR/Closeness/Headway and removed pre-release interfaces | unit/test_api_breakage_expected.py, test_api_surface.py; [RF historical boundaries](../rf.md#105-historical-faircloseness-calibration-boundary-for-100-81) | A: tested absence of experimental interfaces; historical results explicitly unavailable/not certified | Retain boundaries; no restoration or research |
| Numerical/performance verification lifecycle and evidence integrity | unit/test_certification_lifecycle.py, test_performance_certification_contract.py, test_performance_numeric_prerequisite.py, test_performance_numeric_provenance_issue65.py, test_source_identity.py; integration/test_performance_measurement_adapter.py | A: tested workflow contracts; U: final release-specific formal certificates until actual gates pass | Formal release verification remains mandatory and was not part of this review |

## 6. Remaining checks and scope boundary

No incompatible API or policy change is authorized by this matrix.
Documentation inconsistencies are corrected only to match existing
accepted behavior. F1 does not confer a 1.0.0 release certificate.
The final smoke test on the installed wheel must include both CSV exports
described above and verify public import, version and packaged resources.
Isolated dependency installation and the required certification checks
are separate release gates. This review did not perform those checks or
modify existing regressions, baselines, certificates or policies.

## 7. Review and freeze

This is a record of the December 8 review. Reassess a conclusion when
its implementation, evidence or required claim changes, or when a
required check fails. Later test results and publication decisions are
recorded separately in the [release qualification record](release-100-qualification.md).

## Appendix: provenance for reproducing the historical review

These identifiers locate historical material; they do not explain or
establish acceptance. The RF/RS review snapshot was
`1d04b3abc5adb50fa4361b7935d96930cf6b4d5a`, and the API inventory snapshot was
`e9a4fd1e5bcbc169041fd8b4f7e4bf2670d231df`. The BASIC result F1 is the
[hosted run 48144816901](https://github.com/monacofj/moeabench/actions/runs/48144816901)
on the test tree `5ce9e131`. The E6 proof execution is
[hosted run 46773022083](https://github.com/monacofj/moeabench/actions/runs/46773022083).

| Evidence | Historical reproduction identifier |
|---|---|
| E1, quantitative sampler study | `a7d837314803f2f82137290d508d0654a0c8db88` |
| E2, finite-probe and sensitivity study | `1a796041490cb518bcfe266bbe3fcf90eec29b25` |
| E6, four-objective proof execution | `5a7a7fe198a97938d9f8c8e7b55b889fcb4b73f4`, job `143091194805` |
| E7, higher-dimensional candidate study | `1be1c844608724e5a597b24868a9435295d120ba` |
