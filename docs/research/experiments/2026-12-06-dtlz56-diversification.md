# DTLZ5/6 factorial diversification and angular extension

Research plan, 2026-12-06, PR #212. New bounded experiment, not a
production generator change or scientific acceptance under ADR 0059.

The earlier matched dimensional study found zero dominated or unresolved
rows in the constructive references but worse finite coverage for DTLZ6.
See [matched scaling](2026-12-03-dtlz56-matched-scaling.md).
We separate two interventions in a 2x2 factorial design, keeping cardinality,
curve anchors, objective units and farthest-first selection fixed:

| Treatment | Proposal pool | Angular extension |
| --- | --- | --- |
| A | Original 8n pool | None |
| B | Union of original and 64n pools | None |
| C | Original pool | Same independently certified extension as D |
| D | Union | Same independently certified extension as C |

Both problems, K=1, M=10,20,40, n=128. At 32 deterministically sampled
inner shapes, try two outer angles between the numerically estimated
sufficient-condition boundary and the last-axis exclusion cap. The
numerical boundary does not prove exclusion from the exact sufficient
domain. Accept only replayed global PF certificates; retain rejected and
unresolved proposals. This investigates angle extension at existing
shapes, not the whole missing shape domain. A null extension is a result.

Freeze all references before constructing two target sets (original seed
17581 and independent seed 17603, budget 64 each); remove positive decision
overlaps from the latter, preserving shared unit targets. Report raw finite
Euclidean nearest-distance maximum/mean/median per stratum, cardinality,
uniqueness, spacing mean and CV, independent alignment and all-row membership.
Audit identical selected rows only once across the four treatments.
Persist exact certificates, paired matrices, selection indices, hashes,
target records and summary. Retain previous archived evidence; the matched
control is necessary under the new runtime and validation protocol.
No claim of continuous coverage or uniform density.

Run in the reference executor:
```bash
make certify-gt GT_PLAN=diversification
```
The default dimensional plan remains unchanged. This local-only selector
runs six independent tasks and uses the existing bounded publication.
Resume with the same revision, image, plan and RUN directory; completed
tasks are reused. No full performance equivalence study is triggered.

Do not choose a production algorithm solely from finite target metrics.
Investigate membership failures, missing positive-radius targets, poor
generalization and regularity trade-offs. Generate plots from published
results before advancing to n=2000 or continuous coverage certification.
