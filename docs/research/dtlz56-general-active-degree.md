# General-dimensional active-path sparsity and necessary shape exclusion

2026-12-01. Research theorem; no production change.

At a positive-radius source with nonzero inner norm, write U=R^2,
W=csc^2(pi/(4 sqrt(U))), and a_j for unnormalized inner squared caps,
ordered from innermost objective to outermost inner objective.
All a_j are strictly positive because all inner angles are strictly
between zero and pi/2. Let B_j=sum_{i<=j} a_i.

The active-path recurrence has three operations: sum (always active),
multiply by W (active at the upper angular endpoint), and reset to
a_j W (active at the lower angular endpoint). The latter two activity
conditions follow from exact source feasibility; no floating equality
test is necessary. See the source-local criterion.

## Necessary bound on angular patterns

Define an integer degree d, initially zero. Process the inner angular
positions in reverse order. An upper endpoint increments d; a lower
endpoint replaces d by max(d,1); an interior position leaves d unchanged.
This is the maximum degree of any active capacity polynomial, because
sum preserves degree, multiply increments it, and reset has degree one.

If d<=1, the source is dominated for every outer angle at every
positive radius. Proof: any active polynomial has form b0+b1 W with
nonnegative coefficients and source value A=U cos^2(theta1).
Consequently its derivative at U is bounded by
    A W'/W = (A/U) t cot(t) <= t cot(t) < 1,
where t=pi/(4 sqrt(U))>0. The strict inequality follows from tan(t)>t.
The source-local dominance theorem applies. If the inner norm is
zero, the unit last-axis point dominates instead. QED.

More generally, the same coefficient argument yields
    max_active P'(U) <= d (A/U) t cot(t).
Therefore a necessary condition for positive-radius global membership
is d cos^2(theta1) t cot(t)>1. In particular, an exact symbolic degree
test rejects all shapes of degree zero or one, independently of
radius, K, arithmetic precision, and outer angle. This is a necessary
condition only: degree>=2 does not imply a nonempty PF stratum.

This explains the M4 support patterns: the two inner coordinates
must have an outer upper endpoint and an inner endpoint of either kind.
For M>4 it permits interior coordinates and earlier lower endpoints
when sufficient active multiplicative structure survives. It does not
assert that every such pattern occurs on the global PF.

## Computational consequence

The degree recurrence needs O(M) symbolic operations and no
transcendental computation. It can be used as a prefilter in boundary
shape enumeration, followed by the exact outer-angle bracket method.
This result does not establish continuous coverage or a production
generator. A stronger global shape characterization is still needed.
