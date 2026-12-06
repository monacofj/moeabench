# Bounded default-budget candidate qualification

The selection comparison is closed: B for DTLZ5 and for DTLZ6 M20/M40;
E for DTLZ6 M10. Two published attempts on source 57b9b32
(gt-57b9b326cb3a-FaRShqwV-attempt-OOkcV6TY and
gt-57b9b326cb3a-ApT6uy9f-attempt-NRvUbnVh) have identical six summaries.
All 768 original B decision rows were reused by exact digest; 46 new
selected rows passed rational replay. This is same-environment
reproducibility, not cross-platform certification.

| Problem | M | Choice | New rows | B CV | E CV |
|---|---:|---|---:|---:|---:|
| DTLZ5 | 10 | B | 11 | .085206 | .219101 |
| DTLZ5 | 20 | B | 6 | .164717 | .272615 |
| DTLZ5 | 40 | B | 7 | .193732 | .201237 |
| DTLZ6 | 10 | E | 14 | .188081 | .173707 |
| DTLZ6 | 20 | B | 2 | .151879 | .202005 |
| DTLZ6 | 40 | B | 6 | .253726 | .340936 |

DTLZ6 M10 E reduces the first held-out maximum from .395036 to .377025
and mean from .194847 to .190704; the second maximum is unchanged
(.565880), mean decreases from .222901 to .207849. The remaining
configurations fail the predeclared noninferiority rule. No more
selection variants will be studied.

The next local run qualifies the same chosen candidate policy, not the
current public scalarizer: both problems, M=5,6,10,20,40, K=1 at n=2000;
K=5,10 at n=128. For previously untested M5/M6 retain the simpler B
policy; no new optimization comparison. This is a representative matrix
for candidate evaluation, not a reviewed release acceptance matrix.
Ten independent tasks, checkpointed and published through the existing
runner. Audit every selected row, preserve exact rational records in
chunks, independently align decisions and objectives, check cardinality,
deterministic replay, held-out coverage and spacing. Record finite
IGD/IGD+ sensitivity to half-density subsampling, not a release threshold.
No repeated earlier scalarization study.

```bash
make certify-gt GT_PLAN=qualification
```

The sufficient-condition construction still has an unverified complete
component-support claim. The production dispatch remains unchanged until
the evidence and required ADR0057/0059 acceptance conditions are met.
No new comparison experiments, acceptance tolerances or baseline changes
are authorized by this plan. In particular a failed mandatory property
requires a correction; optional quality improvements are future work.
