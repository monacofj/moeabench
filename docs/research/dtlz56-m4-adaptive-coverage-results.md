# M4 adaptive continuous coverage

Source: [CI run 46204244876](https://github.com/monacofj/moeabench/actions/runs/46204244876), job 141163149844, commit c2dc58af8bc06c6d3b20fada98e9dcddcfd610a4. All monotonicity checks passed. Same constructive N=16, K=1 references, sampler grids 16 (DTLZ5) and 12 (DTLZ6).

For each cell B and enclosed reference vectors A_i, let U(B)=min_i max_{b in B,a in A_i} ||b-a||². The cell bound is conservative. A child is contained in its parent domain, so min(U(child), U(parent)) remains valid. Replacing the highest-bound cell with its children, excluding only proved infeasible cells, cannot increase the global maximum. The square root is rounded upward using dyadic arithmetic.

| Problem | Method | Budget | Retained cells | Upper radius (approx.) | Seconds |
|---|---|---:|---:|---:|---:|
| DTLZ5 | Uniform | 4 | — | .5300667155274894 | 15.296 |
| DTLZ5 | Uniform | 8 | — | .40397545480158215 | 61.229 |
| DTLZ5 | Adaptive | 16 | 19 | .546304766885914 | 12.911 |
| DTLZ5 | Adaptive | 32 | 35 | .4313900087476199 | 26.503 |
| DTLZ5 | Adaptive | 64 | 57 | .3391412523430084 | 50.656 |
| DTLZ5 | Adaptive | 128 | 97 | .28188758270364644 | 98.231 |
| DTLZ6 | Uniform | 4 | — | .7341066197950781 | 15.582 |
| DTLZ6 | Uniform | 8 | — | .6428789306063258 | 63.007 |
| DTLZ6 | Adaptive | 16 | 19 | .7233896999221301 | 13.363 |
| DTLZ6 | Adaptive | 32 | 35 | .6084176305877378 | 27.040 |
| DTLZ6 | Adaptive | 64 | 57 | .49748039996694615 | 51.533 |
| DTLZ6 | Adaptive | 128 | 95 | .41147853096758524 | 100.193 |

Exact squared rational bounds are stored in the CI artifact adaptive-coverage.json. Timings include decision enclosure and independent restart for each budget.

```mermaid
xychart-beta
    title "Adaptive coverage upper radius"
    x-axis ["16", "32", "64", "128"]
    y-axis "Radius" 0 --> 0.8
    line [0.5463047669, 0.4313900087, 0.3391412523, 0.2818875827]
    line [0.7233896999, 0.6084176306, 0.4974804000, 0.4114785310]
```

```mermaid
xychart-beta
    title "Adaptive coverage runtime"
    x-axis ["16", "32", "64", "128"]
    y-axis "Seconds" 0 --> 110
    line [12.911, 26.503, 50.656, 98.231]
    line [13.363, 27.040, 51.533, 100.193]
```

First line DTLZ5, second DTLZ6 in both plots. These are upper bounds, not exact covering radii. A certified lower witness and an adequacy criterion remain outstanding. Independent mathematical review remains necessary.
