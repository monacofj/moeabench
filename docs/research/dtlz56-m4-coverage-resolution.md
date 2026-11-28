# M4 constructive sampler: resolution sensitivity

Research evidence, not a production sampling policy or continuous coverage certificate.

GitHub Actions run [46197814205](https://github.com/monacofj/moeabench/actions/runs/46197814205), source SHA reported by the job: `66182f84f9e02fc1628d685b0742abdee32d8cc1`. Both problems use M=4, K=1, N=16. Candidate decisions are individually checked by the exact M4 classifier. The independent analytical reference grid uses resolutions 24 and 48. Distances are raw objective-space Euclidean distances; IGD+ uses the minimization convention.

## Results (reference grid 48)

| Problem | Candidate grid | Certified pool | Maximum sampled distance | IGD | IGD+ |
|---|---:|---:|---:|---:|---:|
| DTLZ5 | original | — | .19244488 | .10412625 | .03567268 |
| DTLZ5 | 4 | 37 | .24813588 | .10131194 | .03220718 |
| DTLZ5 | 8 | 137 | .21555429 | .09852438 | .02876628 |
| DTLZ5 | 12 | 301 | .19603428 | .09137981 | .02956405 |
| DTLZ5 | 16 | 529 | .17563253 | .09130016 | .03110538 |
| DTLZ6 | original | — | .43701696 | .18612201 | .05093978 |
| DTLZ6 | 4 | 37 | .37267640 | .17650246 | .04469633 |
| DTLZ6 | 8 | 137 | .36754953 | .17291644 | .04795053 |
| DTLZ6 | 12 | 301 | .35455638 | .15643541 | .05046533 |
| DTLZ6 | 16 | 529 | .38985286 | .17369910 | .04542491 |

Prioritizing maximum sampled distance, grids 16 and 12 respectively improve all three diagnostics relative to the original sets. The same ordering of maximum distance holds on reference grid 24. Improvement is not monotonic in candidate resolution, and these choices are not validated defaults for other K or N. The original sets contain dominated points; the comparison is descriptive, not a comparison between two certified reference sets.

## Remaining obligations

Establish coverage bounds over the continuous PF closure, independently review the exact membership proof, validate additional K and N, and derive or certify a construction for higher M. Do not promote this experimental sampler or replace regression baselines on the strength of sampled diagnostics alone.
