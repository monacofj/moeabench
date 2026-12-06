# Finite critical-radius characterization in arbitrary dimension

2026-12-01. Exact-real research theorem, pending independent review.

For a fixed positive-radius inner shape, let C0(r) be the inner
capacity at outer coordinate zero, U=R², and z=cos²(theta1).
The capacity is the lower envelope of finitely many polynomials
P_i(W(r)), W(r)=csc²(pi/(4r)), with nonnegative coefficients.
Merge identical polynomials. Each distinct pair has finitely many
intersections on the compact W interval [2,W(R)].

Partition [1,R] by all interior intersections of these polynomials,
or only the intersections at which the lower envelope changes.
On each closed segment the same polynomial attains the minimum,
including the segment endpoints. For that segment the violation

    F(u)=z(U-P_i(W(sqrt(u))))-(U-u),  u=r²,

is concave, by the earlier convexity theorem. At the source R,
F(U)=0 exactly. Hence global membership holds if and only if F is
strictly positive at r=1 and every interior partition point.
Necessity follows from the fixed-radius feasibility criterion.
Sufficiency follows by concavity on every segment, including the
last half-open segment ending in the exact zero at R. The argument
does not assume a single globally minimizing active path.

For any required radius q, if C0(q)=U the entire fixed shape is
dominated because U-q²>0. Otherwise C0(q)<U and the corresponding
strict threshold is (U-q²)/(U-C0(q)). The maximum of these finitely
many values is the exact outer threshold. If it is at least one
the fixed shape is empty; otherwise the complete outer interval
is 0<=x1<(2/pi) arccos(sqrt(T)). This generalizes the two-branch
upper-prefix theorem, without assuming endpoint angular patterns.

This is a finite exact characterization, not yet a computationally
efficient certified implementation: expanded polynomial counts may
grow exponentially, and coefficients and switch radii for original
decisions need rigorous enclosures. In particular, uncertain or
multiple roots must not be discarded. The implicit interval-cover
algorithm remains the validated numerical route.

## Symmetry reduction for shape experiments

Reflecting the last inner decision coordinate x_(M-1) to 1-x_(M-1)
exchanges its sine and cosine and thus interchanges only f1 and f2.
The original feasible objective image is invariant under this
permutation, which preserves dominance. Consequently the two endpoint
choices for this coordinate have exactly the same membership and
outer threshold at fixed radius and remaining coordinates. The centered
coordinate is fixed. This halves the terminal-endpoint alternatives in
a ternary shape survey without dropping a distinct membership class.

A ternary survey samples representative fixed coordinates {0,1/2,1},
not entire continuous strata; an empty sampled representative does not
prove its whole stratum empty.
