# M4 continuous coverage: first experiment

See [mathematical specification](dtlz56-m4-continuous-coverage-bound.md) and [constructive domain](dtlz56-m4-constructive-reference-domain.md).

Run [46199135276](https://github.com/monacofj/moeabench/actions/runs/46199135276), tested merge SHA `31cdd0dc49a1b7bbc3394d543767e49cb4e31ba3`. [Exact rational artifact](https://github.com/monacofj/moeabench/actions/runs/46199135276/artifacts/15285386385).

For M=4, K=1, N=16, the directed coverage radius is

$$
\rho(S)=\sup_{y\in PF}\min_{s\in S}\|y-s\|_2.
$$

The interval algorithm computes an upper bound on its square:

$$
\rho(S)^2\leq\max_B\min_{s\in S}\sum_j\max(|B_j^- - A_{s,j}^+|,|B_j^+ - A_{s,j}^-|)^2.
$$

Here B covers a portion of the PF closure and A encloses the objective image of a certified decision.

| Grid | DTLZ5 upper radius (approx.) | DTLZ6 upper radius (approx.) | DTLZ5 seconds | DTLZ6 seconds |
|---:|---:|---:|---:|---:|
| 2 | 0.6469392457545418 | 1.0929678577318214 | 2.885955167 | 2.916699272 |
| 4 | 0.5300667155274894 | 0.7341066197950781 | 11.263775243 | 11.594345312 |
| 8 | 0.40397545480158215 | 0.6428789306063258 | 44.063693419 | 46.3463383 |

```mermaid
xychart-beta
    title "Continuous coverage upper radius (DTLZ5, DTLZ6)"
    x-axis "Grid" [2, 4, 8]
    y-axis "Upper radius" 0 --> 1.2
    line [0.646939, 0.530067, 0.403975]
    line [1.092968, 0.734107, 0.642879]
```

```mermaid
xychart-beta
    title "Runtime in seconds (DTLZ5, DTLZ6)"
    x-axis "Grid" [2, 4, 8]
    y-axis "Seconds" 0 --> 50
    line [2.886, 11.264, 44.064]
    line [2.917, 11.594, 46.346]
```

Both series are ordered DTLZ5 then DTLZ6. All workflow assertions passed. The bounds decrease under refinement, while runtime grows approximately quadratically. The sampled maxima (0.17563253 and 0.35455638) are diagnostics, not rigorous lower bounds. Adaptive subdivision and independent proof review remain necessary.

## Extended sampled resolution experiment

Run [46198801507](https://github.com/monacofj/moeabench/actions/runs/46198801507), [full results artifact](https://github.com/monacofj/moeabench/actions/runs/46198801507/artifacts/15284507434).

| Problem | K | N | Best tested grid by sampled maximum | Sampled maximum |
|---|---:|---:|---:|---:|
| DTLZ5 | 1 | 16 | 16 | .1756325293 |
| DTLZ5 | 1 | 32 | 8 | .1269551777 |
| DTLZ5 | 5 | 16 | 16 | .3763790062 |
| DTLZ5 | 5 | 32 | 12 | .2514499731 |
| DTLZ6 | 1 | 16 | 12 | .3545563784 |
| DTLZ6 | 1 | 32 | 12 | .2561913766 |
| DTLZ6 | 5 | 16 | 16 | .8174461966 |
| DTLZ6 | 5 | 32 | 16 | .5370999106 |

No universal resolution or acceptance threshold follows from these experiments. No production or regression policy is changed.
