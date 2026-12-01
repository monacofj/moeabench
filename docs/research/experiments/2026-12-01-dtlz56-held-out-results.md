# Held-out coverage results: eight-point constructive references

2026-12-01. Source 5f28f3251aa95221edfa371c237968556418505a.
[CI run 46740308639](https://github.com/monacofj/moeabench/actions/runs/46740308639),
job 142975330353, successful. See [protocol](2026-12-01-dtlz56-held-out-coverage.md).

[CSV summary](../data/2026-12-01-dtlz56-held-out-coverage.csv) transcribes
the observed logs. It is not the full raw target/certificate artifact.
All distances are observed raw Euclidean objective distances, not
outward-rounded certificates. The four challenge sets contain 70
certified PF targets in total. The M6 DTLZ6 held-out maximum exceeds
the within-pool maximum substantially (0.75161 versus 0.53669).
This directly illustrates the inadequacy of assessing only the
selection pool. Eight points are a smoke-test budget, not an
acceptance reference. No coverage tolerance is chosen.

The next controlled comparison should retain the same frozen
candidate pool and challenge inputs, varying only selected
cardinality (8, 16, 32). The deterministic farthest-first prefix
makes the resulting reference sets nested; maximum and mean
nearest distances cannot increase in exact arithmetic. This isolates
selection budget from pool-generation quality. A second comparison
must increase the pool resolution, because a fixed pool cannot
establish convergence to the entire continuous PF.

Continuous upper-bound results are pending. Do not interpret the
observed challenge maxima as rigorous upper bounds.
