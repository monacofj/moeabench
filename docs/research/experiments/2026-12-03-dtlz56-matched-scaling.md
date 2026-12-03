# Matched dimensional scaling — completed and partial evidence (2026-12-03)

Source a37decbaab7f408a263c06cd6d2694deb25ac921; [run 47117737849](https://github.com/monacofj/moeabench/actions/runs/47117737849). K=1. Values transcribed from matched-scaling job logs; artifact bytes not independently replayed here. Maximum distances use common finite certified targets per configuration, not a continuous covering radius. Constructive rows have zero dominated and zero unverified in all completed samples.

| Problem | M | n | Public PF | Public dominated | Public unverified | Constructive PF | Public max | Constructive max | Job |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DTLZ5 | 10 | 128 | 107 | 20 | 1 | 128 | 0.1094853329 | 0.1043561169 | 144293185383 |
| DTLZ5 | 20 | 128 | 106 | 22 | 0 | 128 | 0.1061091189 | 0.0989445611 | 144293185131 |
| DTLZ5 | 40 | 128 | 101 | 26 | 1 | 128 | 0.0886162551 | 0.1093107739 | 144293184716 |
| DTLZ6 | 10 | 128 | 85 | 42 | 1 | 128 | 0.3420352592 | 0.4265071129 | 144293185189 |
| DTLZ6 | 20 | 128 | 89 | 39 | 0 | 128 | 0.374025604 | 0.4607820149 | 144293185311 |
| DTLZ6 | 40 | 128 | 84 | 43 | 1 | 128 | 0.3837055868 | 0.5203420321 | 144293185088 |
| DTLZ5 | 10 | 2000 | 1493 | 496 | 11 | 2000 | 0.0698888627 | 0.0617445278 | 144293185383 |
| DTLZ5 | 20 | 2000 | 1579 | 415 | 6 | 2000 | 0.0626340023 | 0.0589538309 | 144293185131 |
| DTLZ6 | 10 | 2000 | 1333 | 659 | 8 | 2000 | 0.2585873045 | 0.2800088045 | 144293185189 |
| DTLZ6 | 20 | 2000 | 1330 | 658 | 12 | 2000 | 0.2840995974 | 0.3530952327 | 144293185311 |
| DTLZ6 | 40 | 2000 | error | error | error | 2000 | NA | 0.4064110237 | 144293185088 |

![Matched membership and finite coverage](../figures/2026-12-03-dtlz56-matched-scaling.svg)

DTLZ5 M40 timed out at 120 minutes during the n=2000 public audit; its n=128 comparison and membership records are retained in artifact 15743697879. No completed n=2000 constructive result for this case. DTLZ6 M40 public n=2000 generation raised RuntimeError('Global scalarization bound not certified within max_nodes'); its constructive counterpart completed. All six constructive n=128 samples and five n=2000 samples passed membership classification (10,768 rows across these experiments; not necessarily unique across budgets). A successful workflow is not acceptance of the public reference.

The constructive reference improves finite maximum coverage distance at n=2000 for DTLZ5 M10/M20 but worsens it for DTLZ6 M10/M20; it also worsens DTLZ5 M40 at n=128. The proposal filter is sufficient rather than necessary, so incomplete shape support and pool sampling are distinct candidate explanations. Next: compare diversified proposal pools and independently verified outer-angle extensions at a fixed budget, freezing the original challenge and adding disjoint validation targets; retain exact membership replay, per-stratum coverage and regularity. Do not tune on held-out targets. Run the missing expensive public M40 audit locally rather than repeating the entire matrix. No ADR, regression, baseline or production change is implied.

Artifact IDs (M10/M20/M40): DTLZ5 15730235550/15734614837/15743697879; DTLZ6 15727767297/15734934412/15732016636.
