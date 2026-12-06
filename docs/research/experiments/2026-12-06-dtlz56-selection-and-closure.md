# Bounded GT selection comparison and closure plan

2026-12-06, PR #212; next step after the
[diversification results](2026-12-06-dtlz56-diversification-results.md).

## Research question and stop rule

Does a bounded coverage-directed replacement of the maximin reference
improve held-out positive-radius coverage without worsening observed
spacing regularity? Compare B (the already evaluated 64n+8n pool,
maximin) and E (same pool, same 22 unit anchors, up to 16 replacements).
Both original problems, K=1, M=10,20,40, n=128.
Steering seed 17711, budget 192; validation seeds 17831,17903,
budget 128 each, disjoint positive decision rows from steering and one
another. These are finite independent probes, not continuous coverage
certificates. No validation target participates in selection.

At every step only the four closest pool candidates of up to eight
worst-covered steering targets are considered. Preserve cardinality,
anchors, unique objective images and both steering max/mean; stop at
16 swaps or when no acceptable swap exists. Admit a selected new row
only after exact rational membership and independent replay. Compare
against archived B decision digest; reuse its previously published
membership reports only when exact identity matches; otherwise audit
the regenerated B and E union. Final evidence review still requires
independent replay and provenance under ADR 0059. Recompute the new
validation metrics for both arms, without repeating old target studies.

Predeclared choice: E only if maximum and mean are no worse on both
held-out sets, at least one improves, and within-positive-radius
nearest-neighbor CV is no worse. Otherwise retain B for that
configuration. This is a research choice rule, NOT an acceptance
tolerance. End this comparative investigation after this round.
Do not add new variants merely because there may be a better result.

Local command:
```bash
make certify-gt GT_PLAN=selection
```
The other plans and their resume identities remain unchanged.

## Fixed closure sequence

1. Complete the above single selection comparison. Freeze a candidate
   method; do not pursue optimal finite covering.
2. Resolve the known M>4 public-generator membership defect using the
   chosen method and independently verified decision witnesses; do not
   promote a sampler that omits a mandatory PF component. Use explicit
   provisional status for unsupported configurations.
3. Submit a bounded configuration/budget acceptance matrix for maintainer
   review before applying absolute coverage or regularity thresholds.
   ADR 0059 requires scientifically justified and approved criteria,
   not thresholds copied from the present measurements. Include original
   DTLZ5/6 low-dimensional, four-dimensional, higher-dimensional and
   relevant K configurations at the DTLZ default 2,000 points; check
   other native families against the already established independent
   geometry oracles and DPF default 10,000 points. Reuse applicable
   previous evidence. No claim of certification outside the reviewed
   matrix.
4. Perform the required mathematical, reference environment and
   independent artifact/result checks, including indicator sensitivity
   and reproducibility. Only mandatory failed/unverified properties
   justify new corrective work. Document nonblocking refinements as
   future work.
5. Final draft-to-ready verification and maintainer approval under ADR
   0060. No merge, baseline replacement, or release certification is
   authorized by this experiment.

The prior 71% managerial estimate is retained until new scientific
evidence changes a milestone. All numerical tolerances and historical
regressions remain unchanged.
