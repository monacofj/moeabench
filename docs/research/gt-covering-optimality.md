# Cardinality-aware covering optimality

Research proposal; no API or ADR change.

Let P be the Pareto front in a declared metric d, and let r_N* be the infimum of the directed covering radius over subsets of P of cardinality N. For any N+1 certified PF witnesses with pairwise distances at least delta, r_N* >= delta/2: assigning each witness to its nearest reference point forces two witnesses to share a reference point, and the triangle inequality gives delta <= 2 rho. This also holds for centers outside P. The proof does not require compactness or existence of an optimal reference.

With interval objective enclosures, define delta² as the minimum pairwise squared distance lower bound. A strictly positive rational delta² certifies distinct witnesses. A greedy farthest-first witness selection can improve the bound but need not maximize it; its result is still valid. Use the same metric and scaling for both covering and packing.

For a certified candidate with radius upper bound U and packing lower bound B=delta/2>0, its approximation ratio satisfies rho/r_N* <= U/B. A declared factor alpha>=1 permits acceptance when U<=alpha B, in addition to certified PF membership. Failure of this inequality does not prove the candidate is suboptimal by alpha; it means this sufficient certificate has not been established. If an independently certified competing reference has upper bound V and candidate lower bound L>alpha V, the candidate is proved worse than alpha times optimum.

Farthest-first on the exact full metric space has a classical factor-two guarantee when each selected point maximizes distance to the current centers (or an appropriately bounded approximate maximizer). A finite candidate pool alone does not establish that guarantee for the continuous front. Continuous interval coverage can instead bound the missing maximization error.

No universal alpha is adopted. This ratio is a dimensionless measure of cardinality-constrained geometric efficiency, not a guarantee of absolute resolution or accuracy of every downstream indicator. An absolute coverage requirement may still be necessary. For nonclosed fronts the supremum and infimum formulations remain appropriate.
