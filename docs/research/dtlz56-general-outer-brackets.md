# Constructive outer-angle brackets in general dimension

2026-12-01. Research prototype, not a production sampler.

The [outer-angle threshold theorem](dtlz56-general-outer-angle-threshold.md)
implies an exact monotone membership interval in x1 for every fixed
inner decision and positive radial tail. In particular, dominance
at x1=0 proves the entire stratum empty; membership at x1=b proves
membership for every x1 in [0,b]. The last axis x1=1 is dominated.
For g=0 the entire outer interval is Pareto-optimal.

The prototype scripts/audit/dtlz56_outer_bracket.py bisects the
certified interval endpoints using exact rational input decisions
and the implicit global verifier. Unverified trials cannot move
either endpoint. Every trial and its certificate are recorded.
This is a constructive method for certified subsets, rather than
a scalar optimization followed by approximate reconstruction.

The next experimental question is how many boundary shapes admit
nonempty certified intervals across M and K, and how wide the
unresolved brackets remain. Exact active faces must be preserved.
Sampling a finite set of boundary shapes does not prove complete
coverage, and the current production sampler remains provisional.
The new independent test file checks the unit curve, empty interior
shape and a known M4 positive-radius surface. CI results are pending.
