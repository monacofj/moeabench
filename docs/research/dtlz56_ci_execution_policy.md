# DTLZ5/6 research CI execution policy

The original selected-source audit remains automatic and retains its independent negative dominance gates and its coverage checks. Within that job both original paired decision/objective artifacts are generated once and reused for subsequent audits. No change to ADR 0059, numerical tolerances, regression tests, or frozen baselines is implied.

The adaptive scalar workflow now runs the six independent fast mathematical checks in a single environment: scalar interval, x2 zero exclusion, general interval recurrence, integrated general classification, M4 exact classification, and adaptive scalar search. Their standalone workflow definitions remain available for manual replay.

Standalone historical experiments, including source-ray traces, proof-reach studies, old n16 alternatives, restricted support demonstrations and older coverage comparisons, are manual-only. Replay against the intended source revision: historical assertions of known dominated rows describe that revision, not the corrected production sampler. Existing unit regressions remain in the ordinary unit suite. Historical reports and scripts are unchanged. GitHub Actions manual dispatch availability depends on the workflow being registered on the default branch.

The constructive sampler check and the covering-optimality experiment remain automatic during the ongoing investigation. The latter is not a full scientific GT certificate. The existing #65 production verification, general unit/integration and stability checks remain unchanged. All ADR 0059 scientific acceptance obligations remain in force.

This scheduling change avoids repeated regeneration of historical source pools on every PR update; it does not introduce a cache or claim cross-environment equivalence. Independent audits must validate the exact source-bound artifact they inspect. Measure runner time after CI has executed before making a quantitative compute savings claim.
