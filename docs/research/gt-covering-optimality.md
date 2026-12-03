# Cardinality-aware covering optimality

Research proposal; no API or ADR change.

Let P be the Pareto front in a declared metric d, and let r_N* be the infimum of the directed covering radius over subsets of P of cardinality N. For any N+1 certified PF witnesses with pairwise distances at least delta, r_N* >= delta/2: assigning each witness to its nearest reference point forces two witnesses to share a reference point, and the triangle inequality gives delta <= 2 rho. This also holds for centers outside P. The proof does not require compactness or existence of an optimal reference.

With interval objective enclosures, define delta² as the minimum pairwise squared distance lower bound. A strictly positive rational delta² certifies distinct witnesses. A greedy farthest-first witness selection can improve the bound but need not maximize it; its result is still valid. Use the same metric and scaling for both covering and packing.

For a certified candidate with radius upper bound U and packing lower bound B=delta/2>0, its approximation ratio satisfies rho/r_N* <= U/B. A declared factor alpha>=1 permits acceptance when U<=alpha B, in addition to certified PF membership. Failure of this inequality does not prove the candidate is suboptimal by alpha; it means this sufficient certificate has not been established. If an independently certified competing reference has upper bound V and candidate lower bound L>alpha V, the candidate is proved worse than alpha times optimum.

Farthest-first on the exact full metric space has a classical factor-two guarantee when each selected point maximizes distance to the current centers (or an appropriately bounded approximate maximizer). A finite candidate pool alone does not establish that guarantee for the continuous front. Continuous interval coverage can instead bound the missing maximization error.

No universal alpha is adopted. This ratio is a dimensionless measure of cardinality-constrained geometric efficiency, not a guarantee of absolute resolution or accuracy of every downstream indicator. An absolute coverage requirement may still be necessary. For nonclosed fronts the supremum and infimum formulations remain appropriate.


## Initial M4 results

[CI run 46208237140](https://github.com/monacofj/moeabench/actions/runs/46208237140), job 141175767708, commit b2d37b95d6c306f70f659025ba0bc6af92af886e. M=4, K=1, N=16, 192 witness candidates, 512 adaptive splits. All 136 pairwise distances among the 17 selected witnesses were independently replayed using the same interval arithmetic.

| Problem | Optimal lower B | Candidate upper U | Ratio upper | Exact ratio upper dyadic |
|---|---:|---:|---:|---|
| DTLZ5 | .09240840407407802 | .195888723920163 | 2.1198150307100256 | 596674886400003/281474976710656 |
| DTLZ6 | .15996486972702328 | .37368059193092407 | 2.3360166051995854 | 657530219544259/281474976710656 |

Witness indices: DTLZ5 [0,1,11,135,12,41,5,6,187,74,93,108,14,4,13,66,55]; DTLZ6 [0,1,66,3,68,69,70,71,72,8,52,11,124,155,77,121,81]. Exact squared bounds and witness decisions are in covering-optimality.json.

```mermaid
xychart-beta
    title "Certified approximation ratio upper bounds"
    x-axis ["DTLZ5", "DTLZ6"]
    y-axis "Ratio" 0 --> 2.5
    bar [2.1198150307, 2.3360166052]
    line [2, 2]
```

Factor two is an exploratory target, not an adopted acceptance threshold. A stronger packing certificate can improve the ratio without changing the reference. Multi-start greedy packing is valid because every resulting packing independently supplies a lower bound; taking their maximum preserves validity.
