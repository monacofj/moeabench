# Original DTLZ5/DTLZ6 GT certification: research status and evidence index

Status: 2026-12-03. PR [#212](https://github.com/monacofj/moeabench/pull/212), issues #65 and #175. This is a research status record, not acceptance under ADR 0059. The permanent explanation of the GT architecture is [gt.md](../gt.md).

## Current generator and historical context

The original objective functions are preserved. For M<=3 the historical unit-radius sampler is retained. For M=4 the current branch replaces the historical scalarized candidate-pool construction with a direct geometric sampler covering the unit-radius curve and both positive-radius surfaces in the exact-real characterization. For M>4 bounded Chebyshev scalarization remains provisional; a complete constructive parameterization is not yet implemented. Historical dominated-row findings concern the archived source revisions, not automatically the current sampler.

### Mathematical and experimental reading order

| Research document | Purpose and status |
| --- | --- |
| [M4 exact PF](dtlz56-m4-exact-pf.md) | Exact-real characterization for four objectives; basis of current constructive sampler |
| [M4 constructive reference domain](dtlz56-m4-constructive-reference-domain.md) | Construction domain and discretization |
| [M4 continuous coverage bound](dtlz56-m4-continuous-coverage-bound.md) | Rigorous finite-reference coverage methodology |
| [M4 continuous coverage results](dtlz56-m4-continuous-coverage-results.md) | Source-bound numerical evidence |
| [M4 adaptive coverage results](dtlz56-m4-adaptive-coverage-results.md) | Adaptive coverage experiments |
| [M4 coverage bracket](dtlz56-m4-coverage-bracket.md) | Upper and lower coverage bounds |
| [M4 coverage resolution](dtlz56-m4-coverage-resolution.md) | Resolution of coverage estimates |
| [General constraint expansion](dtlz56-general-constraint-expansion.md) | Exact fixed-radius predicate; exponential expansion |
| [General radial interval union](dtlz56-general-radial-interval-union.md) | Global criterion via concave violations |
| [General outer-angle threshold](dtlz56-general-outer-angle-threshold.md) | Separation of the first angle from the inner shape |
| [General source-local criterion](dtlz56-general-source-local-criterion.md) | Necessary derivative condition and local radial exclusion |
| [Covering optimality](gt-covering-optimality.md) | Distinction between coverage quality and optimal finite covering |
| [Visual atlas](gt-visual-atlas.md) | Geometric visualization |
| [CI execution policy](dtlz56_ci_execution_policy.md) | Consolidation and bounded experiments |

## Implicit radial capacity

For squared inner objective caps a_i and W(r)=csc^2(pi/(4r)), the
fixed-radius capacity is obtained by the recurrence

    C_1=a_1
    C_j=min(C_(j-1)+a_j, W C_(j-1), W a_j).

Every fixed path is a nonnegative-coefficient polynomial in W.
The minimum of the paths is the exact capacity. For a proposed smaller
radius, feasibility is equivalent to r^2-c^2 <= C_(M-1).
The path recurrence takes O(M) arithmetic operations, independently of
the number of expanded constraints; rational bit complexity is not linear.

The [implicit verifier](../../scripts/audit/dtlz56_implicit_radial_cover.py)
uses outward rational endpoint bounds and concavity of the violation of
each fixed path. A positive bound at two endpoints excludes their
interval. A source-active path permits an exact zero at the open source
endpoint. A certificate may be replayed; failure to establish a complete
cover remains unverified, never a positive certificate.

Independent expanded-capacity comparisons and exact source-image tests
were added in [capacity tests](../../tests/unit/test_dtlz56_implicit_radial_capacity_issue175.py)
and [cross-check tests](../../tests/unit/test_dtlz56_implicit_original_crosscheck_issue175.py).

### Confirmed synthetic dimensional experiment

Source 3bdd26233c6d9791a40c41b15dce5ba6ebccf10a,
[CI run 46679048850](https://github.com/monacofj/moeabench/actions/runs/46679048850),
job 142754958390. Four exact-input decisions per problem/dimension;
26 globally PF, 30 dominated, zero inconclusive in 56 decisions.
Times include replay, not production sampling.

| M | DTLZ5 seconds | DTLZ6 seconds |
| ---: | ---: | ---: |
| 3 | 0.029 | 0.025 |
| 4 | 0.060 | 0.058 |
| 5 | 0.110 | 0.106 |
| 6 | 0.183 | 0.178 |
| 10 | 0.726 | 0.731 |
| 20 | 4.900 | 4.845 |
| 40 | 34.107 | 33.811 |

These timings describe one bounded CI experiment and do not establish
general worst-case complexity or cross-platform performance.

### Confirmed actual production samples and refinement

Source 2ba5d66ac3014cb4364a9f957dce4ed42c0bf512,
[CI run 46706785025](https://github.com/monacofj/moeabench/actions/runs/46706785025),
job 142855003614. Each configuration uses K=1 and eight actual PS rows.
Independent objective alignment precedes exact membership classification.
The [batch audit](../../scripts/audit/dtlz56_implicit_batch_audit.py)
preserves exact binary decision inputs, rational records, objective rows,
matrix digests, source SHA and environment metadata.

| Problem | M | Globally PF | Dominated | Unverified | Initial audit seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| DTLZ5 | 5 | 8 | 0 | 0 | 0.479 |
| DTLZ5 | 6 | 7 | 0 | 1 | 2.279 |
| DTLZ6 | 5 | 8 | 0 | 0 | 0.888 |
| DTLZ6 | 6 | 8 | 0 | 0 | 1.047 |

The only unresolved row is DTLZ5 M=6, zero-based index 2.
Both refinement attempts (depth 8, root bits 48, pi terms 12;
depth 12, root bits 64, pi terms 16) returned
source_suffix_unresolved. The final counts remain 31/32 globally PF,
zero proved dominated, one unverified. This is not proof that the
unverified row is dominated or that any larger sample is valid.
The reported initial timings exclude refinement and sampling.

## Source-local derivative

At the exact source radius, the left derivative of the minimum
capacity is the largest derivative among its active paths.
A derivative of unnormalized capacity <=1 implies dominance;
a derivative >1 excludes competing radii only locally.
The [rational implementation](../../scripts/audit/dtlz56_source_local_derivative.py)
was introduced at 2ba5d66. Dedicated independent validation and
integration into the global classifier remain pending. A successful
general CI run alone does not establish that this new module was tested.

## Subsequent evidence (2026-12-01)

The source-local derivative oracle and integration passed the seven
workflows at e21e953. The actual M6 DTLZ5 sample contained one proved
dominated member; see [follow-up](experiments/2026-12-01-dtlz56-derivative-followup.md).
The earlier table is retained as historical evidence, not the current
membership outcome. Exact cross-run input identity remains pending.

The [constructive outer-angle prototype](dtlz56-general-outer-brackets.md)
and [survey protocol](experiments/2026-12-01-dtlz56-outer-survey.md)
exploit the monotone interval theorem. They do not yet replace the
production generator.

## Outstanding scientific obligations

- Recover and compare the exact captured M6 row and its certificate across
  runs; the new audit has already proved one dominated member.
- Characterize the complete positive-radius inner-shape domain for M>4
  and its angular thresholds, or establish an equivalent constructive method.
- Validate the resulting production reference across supported configurations
  and meaningful budgets; demonstrate finite coverage and regularity.
- Establish numerical fidelity, provenance, reproducibility and indicator
  suitability according to ADR 0059, separately from membership proofs.
- Reconcile the current architecture and evidence with the accepted ADRs
  before production acceptance. Do not silently rewrite historical
  regression baselines.

No percentage estimate is an acceptance criterion. No research result
in this index changes the current ADRs or the release status.

## Active experimental follow-up

[Fast construction](dtlz56-scalable-sufficient-condition.md) and [hybrid refinement protocol](dtlz56-hybrid-refinement.md) document the current proposals. The [matched comparison CSV](data/2026-12-01-dtlz56-fast-coverage.csv) records 128/128 certified fast rows in four small references. Higher-dimensional MaOP quality experiments pending; public higher-M scalarization remains provisional and must be replaced only after review of coverage and membership evidence.

### Confirmed higher-dimensional research reference (2026-12-03)

The experimental sufficient-condition proposal generator is separate from the public GT generator. At bd34dcb, [CI run 47019658622](https://github.com/monacofj/moeabench/actions/runs/47019658622), all 768 selected decisions (128 per configuration, K=1, M=10,20,40 for both problems) passed global membership and independent objective alignment. All 30 rational coverage checkpoints at 64 through 1024 splits matched the preceding grouped-root run. Continuous upper bounds remain substantially above the certified lower bounds; this is not a complete coverage or regularity acceptance. The [grouped-root comparison](data/2026-12-02-dtlz56-grouped-roots.csv), [exact convergence checkpoints](data/2026-12-02-dtlz56-exact-convergence.csv), and [dyadic witness performance replay](data/2026-12-03-dtlz56-dyadic-witness.csv) provide evidence, with figures in the corresponding research figure directory. The optimized witness check reduced the observed M40 DTLZ5 bound runtime from 1199.49 to 36.09 seconds; the separate runner timings are not a controlled benchmark. Endpoint-pattern pruning excluded no additional cells in that run. Source digest comparison between runs is still pending. At 2380994 the experimental budget was extended to 4096 splits, with explicit source digest logging. The public M>4 generator remains provisional, and the previously proved dominated production row remains an open defect. No acceptance or ADR change.
