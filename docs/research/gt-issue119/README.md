<!--
SPDX-FileCopyrightText: 2026 Monaco F. J. <monaco@usp.br>
SPDX-License-Identifier: GPL-3.0-or-later
-->

# Ground Truth Scientific Audit: Issue #119

This directory contains the specialized, reproducible scientific evidence produced by the DPF3/DPF5 Ground Truth investigation, [issue #119](https://github.com/monacofj/moeabench/issues/119), [PR #139](https://github.com/monacofj/moeabench/pull/139).

For the **permanent, self-contained scientific reference**, consult [docs/rf.md](../../rf.md). The annotated report inventory is below; see [docs/index.md](../../index.md) for general documentation.

These reports preserve independent mathematical proofs, numerical experiments, reproducibility artifacts, negative results, dated hypotheses, and migration planning. Early provisional observations are part of the research record, not competing final specifications.

## Current post-correction status

- [gt-independent-oracles-evidence.md](gt-independent-oracles-evidence.md) —
  independent DTLZ8 and DPF3/4/5 analytical probes, component-wise
  finite covering and published-equation evaluator crosschecks.
- [gt-fixed-moea-reference-sensitivity.md](gt-fixed-moea-reference-sensitivity.md) —
  preregistered real NSGA-II/SPEA2 fixed-front IGD/IGD+/HV reference
  resolution study, with JSON evidence and explicit scientific limits.
- [gt-postfix-quantitative-evidence.md](gt-postfix-quantitative-evidence.md) —\n  executed finite-sample cardinality, independent covering gaps and\n  fixed-population raw IGD/IGD+ reference sensitivity for issue #119.\n- [gt-postfix-status-matrix.md](gt-postfix-status-matrix.md) — per-MOP
  scientific status after PRs #140/#143/#146/#148/#149/#150, with
  explicit remaining acceptance/certification gates.
- [gt-dtlz8-exact-budget-candidate.md](gt-dtlz8-exact-budget-candidate.md)
  — historical independent DTLZ8 mathematical and sampling evidence.
- [dtlz8-production-migration-proposal.md](dtlz8-production-migration-proposal.md)
  — archived migration rationale and approval boundaries.
- [adr-0057-historical-decisions.md](adr-0057-historical-decisions.md)
  — superseded ADR history; the active ADR records current policy.

## Archived pre-correction inventories

- [gt-remaining-mop-inventory-issue119.md](gt-remaining-mop-inventory-issue119.md) — pre-correction independent proof and audit matrix from closed PR #141.
- [gt-remaining-mops-inventory-issue119.md](gt-remaining-mops-inventory-issue119.md) — pre-correction ten-MOP sampling diagnostics and candidate comparisons from closed PR #142.

## General validation protocol

- [Analytical GT validation protocol](gt-validation-protocol.md) — original research-only validation protocol and sampling experiments.

## Mathematical Foundations and Proofs

| Document | Scope |
|---|---|
| [DPF3 global Pareto set/front proof](gt-dpf3-global-pareto-proof-issue119.md) | Ordered chaotic thresholds, projection-order preservation, and proof that published PS equals the set where g=0 |
| [DPF5 global Pareto set/front proof](gt-dpf5-global-pareto-proof-issue119.md) | Hyperspherical P/D branches, global membership, completeness, and cross-branch nondominance |
| [DPF5 componentwise angular covering](gt-dpf5-angular-cover-candidate-issue119.md) | Conditional real-arithmetic continuous covering bounds for complete P/D grids and explicit float64/cost limitations |
| [DPF3 angular covering at D=2](gt-dpf3-d2-angular-cover-proof-issue119.md) | Finite angular construction, exact-real-arithmetic Hausdorff bound, and float64 distinctions |
| [DPF3 general-dimensional angular covering](gt-dpf3-nd-cover-and-acceptance-issue119.md) | Higher-D proof, sample degeneracies, tensor cost, roundoff measurements, and scientific quality criteria |

## Equation and Numerical Audits

| Document | Scope |
|---|---|
| [Initial PS/PF diagnostic](gt-dpf3-dpf5-audit-issue119.md) | Requested/actual counts, duplicates, and sample-relative dominance in audited evaluators |
| [Published-formula triage](gt-dpf-published-formula-triage-issue119.md) | Initial identification of DPF3 threshold ordering and the DPF5 P/D equality-boundary discrepancy |
| [General-D DPF5 reconstruction](gt-dpf-general-d-evidence-issue119.md) | Independent P/beta and D/gamma reconstruction for higher intrinsic dimensions, g=0 and g>0 |
| [DPF3/DPF5 numerical kernels](gt-dpf-numeric-kernel-evidence-issue119.md) | 1−cos cancellation, stable trigonometric expressions, spherical invariants, and evaluator differences |
| [High-precision numerical sweep](gt-dpf-high-precision-sweep-issue119.md) | High-precision reference values, underflow, representability limits, and dimensional checks |
| [DPF5 off-front audit](gt-dpf5-offpareto-issue119.md) | g>0 evaluations, scaled published equations, and optional research dependency isolation |

## Finite Sampling, Sampler Comparisons, and Metrics

| Document | Scope |
|---|---|
| [DPF5 branchwise finite coverage](gt-dpf5-finite-sampler-coverage-issue119.md) | Independent P/D coverage probes, effective counts, and differences between implemented and published boundaries |
| [Fixed-unique-budget Sobol comparison](gt-dpf5-branch-sobol-comparison-issue119.md) | Controlled branchwise experiment, showing both improvements and degradations |
| [P/D point-budget allocation](gt-dpf5-branch-allocation-issue119.md) | Incumbent versus 50%/approximately 67% P allocation, across seeds with equal total effective budgets |
| [Impact on IGD, IGD+, and HV](gt-dpf5-paired-indicator-impact-issue119.md) | Isolation of evaluator and GT-reference effects on indicators with fixed populations |

## Change Management and Reproducibility

| Document | Scope |
|---|---|
| [Production impact inventory](gt-dpf-production-impact-inventory-issue119.md) | Source files, consumers, tests, historical references, and potential correction impact |
| [Correction and versioned migration proposal](gt-dpf-correction-migration-proposal-issue119.md) | Proposed sequence and approval requirements for evaluator fixes, samplers, frozen references, and calibration budgets |
| [DPF3/DPF5 historical regression migration review](gt-correction-test-migration-issue119.md) | Exact pre-existing negative-diagnostic test failures, unchanged DPF5 frozen baseline, and explicit test-approval gates |
| [PR #139 pre-merge review](gt-dpf-premerge-review-issue119.md) | Research-only scope, safeguards, changed-file inventory, and CI verification |

Earlier reports may contain a historical statement such as "global membership has not yet been established." **The consolidated results are given in [rf.md](../../rf.md) and the subsequent mathematical proofs.** Preliminary observations must not be mistaken for the final conclusions.

The independent research scripts are in `scripts/audit/`, with new tests under `tests/unit/`. The reports' relocation changes **no production source, accepted ADR, existing regression test, or historical reference**.
