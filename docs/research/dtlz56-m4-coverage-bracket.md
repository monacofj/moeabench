# Certified bilateral M4 coverage bounds

Source: [CI run 46205307507](https://github.com/monacofj/moeabench/actions/runs/46205307507), job 141166509786, commit c94f4a59b55dcd6b785d2d582c27a31054de7d0d.

For the finite certified reference A and continuous Pareto front P, the directed covering radius is rho = sup_{p in P} min_{a in A} ||p-a||_2. For a certified witness w with objective enclosure B_w and reference enclosures B_i, the squared lower bound is min_i inf_{b in B_w,a in B_i} ||b-a||². Maximizing over certified witnesses preserves the lower-bound property. The adaptive upper bound is described in [adaptive coverage results](dtlz56-m4-adaptive-coverage-results.md).

M=4, K=1, N=16; constructive sampler grids 16 (DTLZ5) and 12 (DTLZ6), witness sampler N=64 grid=8, 128 adaptive splits.

| Problem | Lower (approx.) | Upper (approx.) | Exact lower dyadic | Exact upper dyadic |
|---|---:|---:|---|---|
| DTLZ5 | 0.17187838911594966 | 0.28188758270364644 | 48379465573477/281474976710656 | 19836075194133/70368744177664 |
| DTLZ6 | 0.3256866465725281 | 0.41147853096758524 | 45836320629487/140737488355328 | 28955227480259/70368744177664 |

Witness decisions (zero-based indices; decimal representations of stored floating-point decisions):
- DTLZ5 index 47: (0.04632093959375291, 1.0, 1.0, 0.8535533905932737).
- DTLZ6 index 50: (0.0, 1.0, 0.0, 9.5367431640625e-07).

```mermaid
xychart-beta
    title "Certified covering radius brackets"
    x-axis ["DTLZ5", "DTLZ6"]
    y-axis "Raw L2 radius" 0 --> 0.5
    bar [0.17187838911594966, 0.3256866465725281]
    bar [0.28188758270364644, 0.41147853096758524]
```

First series lower, second upper. Exact squared rational bounds and witness provenance are in coverage-bracket.json from the CI artifact. The bounds are conditional on the mathematical enclosure and PF theorems, pending independent review. No adequacy threshold or general-M coverage certification is claimed.


## Refinement to 512 splits

[CI run 46206286469](https://github.com/monacofj/moeabench/actions/runs/46206286469), job 141169618160, commit 61e1b46f119e2291fccb34ece428f22dec9e59df, succeeded. The reference sets are unchanged; 192 witness candidates include the previous 64. The maximizing witnesses and lower dyadics are unchanged.

| Problem | Lower | Refined upper | Exact upper dyadic | Width reduction |
|---|---:|---:|---|---:|
| DTLZ5 | .17187838911594966 | .195888723920163 | 13784443500827/70368744177664 | 78.2% |
| DTLZ6 | .3256866465725281 | .37368059193092407 | 105181735910981/281474976710656 | 44.1% |

```mermaid
xychart-beta
    title "Certified bracket width versus subdivision budget"
    x-axis ["128", "512"]
    y-axis "Raw L2 width" 0 --> 0.12
    line [0.1100091936, 0.0240103348]
    line [0.0857918844, 0.0479939454]
```

First line DTLZ5, second DTLZ6.

## Proposed adequacy decision rule (research, not API contract)

For a specified covering tolerance epsilon > 0 in a declared metric and scaling, accept a reference only if all members are certified PF and U <= epsilon. If L > epsilon, inadequacy is proved. Otherwise adequacy has not been demonstrated and the reference is not accepted under this rule. Refinement can reduce uncertainty but cannot repair an inadequate reference. A fixed raw tolerance across problems with different objective ranges is not justified by these experiments. A relative tolerance requires an independently defined scale, and a cardinality-dependent tolerance requires a justified target or lower bound on achievable covering radius. No numerical acceptance threshold is adopted here.
