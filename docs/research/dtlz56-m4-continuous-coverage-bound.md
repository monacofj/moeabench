# Continuous M4 coverage enclosure

Research specification; implementation and independent proof review pending.

Let S be a finite set of feasible objective vectors. The directed coverage radius is sup over the PF of min over s in S of ||y-s||_2. Since distance to a finite set is continuous, taking the closure of the PF does not change this supremum.

Use the constructive M4 domain described in dtlz56-m4-constructive-reference-domain.md. For positive g, let r=1+g, c=y4, t=pi/(4r), q=sqrt(r^2-c^2). The two branches are (q sin(t) cos(v), q sin(t) sin(v), q cos(t), c), where v=t or pi/2-t. The g=0 curve is treated separately.

## Conservative enclosure

Partition the rectangle [1,R] x [0,1] into closed cells. Discard a cell only when a rigorous interval predicate proves that it cannot intersect the closure of the constructive domain. In particular the domain condition can be written without division as c^2(1-4 beta^2) <= 1-4 r^2 beta^2, beta=sin(t)^2. At r=1 this predicate degenerates; retaining extra cells there is safe but may prevent convergence. Use the continuous extension of C(r)^2 at r=1 (1-2/pi), with a rigorously bounded extension near that endpoint, to remove the spurious strip.

For each retained cell, interval evaluation of the branch formula gives an objective box B. Clamp the radicand lower bound to zero only because feasible points have nonnegative radicand. Enclose each selected objective vector s in a box A_s using its actual decision provenance. For each coordinate j, the largest possible absolute difference between B_j and A_s,j is max(|lower(B_j)-upper(A_s,j)|, |upper(B_j)-lower(A_s,j)|). Sum the squares of these bounds to obtain U_s^2. The minimum over selected points of U_s^2 bounds the squared nearest-neighbor distance throughout the cell. The maximum of these minima across all retained cells and both branches, including a separate interval partition of the g=0 curve, is a rigorous upper bound.

A lower bound can be obtained from any certified PF witness using the minimum over selected points of interval lower distance bounds. Refine cells with largest upper bounds until the desired gap is reached, or report the achieved interval and budget exhaustion. Never equate a sampled maximum with a certified upper bound.

All transcendental and square-root operations must use outward enclosures. A finite upper bound is valid even if some cells cannot be discarded; convergence and tightness require a sound endpoint treatment and shrinking objective enclosures. This specification does not set a production acceptance threshold or change existing regression policy.
