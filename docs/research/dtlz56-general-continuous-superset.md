# Rigorous continuous covering bound by a Pareto superset

2026-12-01. Research implementation, pending CI validation.

The symbolic active-degree obstruction implies that every positive-radius
PF image (except the already dominated last-axis case) has at least one
outer inner angle at its upper endpoint and a strictly more internal
angle at either endpoint. Indeed, degree starts at zero; only an upper
endpoint increments it and a lower endpoint can establish degree one.
Degree at least two therefore requires the stated ordered pair.

Cover the whole PF by the unit-radius curve and the union of these
ordered-pair strata. Each stratum fixes two inner decision coordinates,
leaves the remaining angular coordinates free, and uses the entire
feasible original radial interval [1,1+K/4] or [1,1+K]. There are
(M-2)(M-3) positive-radius root cells. This superset includes dominated
images, so the resulting covering bound can be conservative.

For every radial/angular cell, bound the original spherical coordinates
using outward rational trigonometric intervals. The extrema of the
inner angle parameter (1+2(r-1)x)/(4r) occur at rectangle corners:
it is monotone in x and, for fixed x, monotone in r. Nonnegative
sine/cosine factors give interval products. For each exact reference
image use rational square-root enclosures of its original squared
objectives. The maximum coordinatewise endpoint difference gives
an upper bound on squared distance to that reference throughout
the cell. Minimize over reference images, then maximize over cells.
This upper-bounds the continuous PF covering radius in raw Euclidean
objective units. Subdividing a cell preserves the complete cover.
A finite split budget cannot invalidate the bound; it may leave it loose.

The implementation uses a priority queue on the largest squared
upper bound, splits the widest parameter coordinate, and returns
an outward rational square-root upper bound. It does not require
assuming a sampled target is representative. It also does not prove
the reference itself Pareto-optimal; membership remains a separate gate.
The metric concerns exact-real objective images of binary input
decisions, rather than numerical evaluator roundoff. No acceptance
tolerance or indicator-fitness conclusion is imposed.

The next experiment must measure the bound on actual constructive
references, examine convergence, and remove provably dominated
subcells when tighter bounds are required. A superset bound may not
converge to the true PF covering radius without such exclusions.
