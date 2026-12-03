# Exact source-local radial criterion in arbitrary dimension

Research extension of [the outer-angle threshold](dtlz56-general-outer-angle-threshold.md).
No production or acceptance change.

Write U=R^2, u=r^2 and A=R^2 cos^2(theta_1)>0.
For normalized inner squared caps v_i, capacity C(u) is the
minimum of a finite family of polynomials P_j(W(u)) with
nonnegative coefficients, where W(u)=csc^2(pi/(4 sqrt(u))).
At the source C(U)=1. Call a path active if P_j(W(U))=1.
All other paths have strictly positive slack at U and, since
there are finitely many, cannot minimize in a sufficiently
small left neighborhood of U.

Let D=max of d[P_j(W(u))]/du at U over active paths.
The left derivative of C at U is D: by Taylor expansion,
the largest derivative gives the smallest value to the left.
Every path is convex in u by the interval-union theorem.

**Theorem (exact local obstruction).** If A D<=1, then the
source is dominated by some feasible smaller radius. If
A D>1, there is an open left neighborhood of U containing
no feasible competing radius. The latter is only a local
exclusion, not a global membership certificate.

Proof: for each active path convexity gives
P_j(W(u)) >= 1 + P'_j(U)(u-U).
Hence A(1-P_j(W(u))) <= A D (U-u) <= U-u.
In a sufficiently small left neighborhood only active paths
can minimize, so the fixed-radius feasibility inequality
A(1-C(u))<=U-u holds there. The original radial range
contains such radii. Conversely, if A D>1, choose an active
path attaining D. Differentiability gives
A(1-P_j(W(u))) > U-u for all sufficiently close u<U.
Since C(u)<=P_j(W(u)), feasibility fails there. QED.
The case c>=1 is already dominated by the unit last axis.

## Linear-step derivative recurrence

At U, let B be the exact capacity of a prefix of inner caps
and E its left derivative. Start with B=v_1 and E=0.
For each subsequent cap a, compute the three pairs
    (B+a, E),
    (B W, E W+B W'),
    (a W, a W').
Choose the minimum first component; among exactly tied first
components choose the maximum second component. This yields
the next B and E by the same finite-minimum left derivative
argument. At the final stage B=1 and E=D.

Here, with t=pi/(4 sqrt(U)),
    W'(U)=t cos(t)/(U sin(t)^3).
The recurrence uses O(M) arithmetic steps, not an expanded
list of paths. Exact source activity can also be tracked
symbolically from the boundary angular positions, avoiding
numerical equality tests. Rigorous interval arithmetic is
required to decide the sign of A D-1; equality must not be
treated as a positive margin.

This establishes a necessary condition for every positive-g
Pareto point and a sufficient condition for source-local
radial exclusion. A separate global prefix exclusion remains
mandatory. No claim of complete constructive parametrization
or continuous coverage is made.
