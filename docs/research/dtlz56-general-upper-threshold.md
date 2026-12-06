# Constructive threshold for the upper-prefix continuous family

2026-12-01. Extension of [the two-branch criterion](dtlz56-general-upper-prefix.md).
Research only; M>=4, K>=1.

Fix the inner angles and tail, with R>1, and evaluate the corresponding
inner squared caps at outer coordinate x1=0. Write U=R². At any other
outer coordinate x1, all inner caps are scaled by z=cos²(pi*x1/2),
and c²=U(1-z). Let C0(r) be the capacity at outer coordinate zero.
The fixed-radius violation is

    F(r) = z (U-C0(r)) - (U-r²).

For the upper-prefix family, the preceding theorem reduces the radial
checks to r=1 and, if the terminal inner coordinate is neither an
endpoint nor centered, the unique interior branch switch r*. The
switch is independent of z because S/h is homogeneous of degree zero.
At each of these radii C0(r)<U: the d-1 outer upper endpoints supply
at least one factor W(r)/W(R)<1, since M>=4. Therefore the exact outer
threshold is

    T=max over required radii of (U-r²)/(U-C0(r)).

Membership holds precisely when z>T. Equality is dominated. If T>=1,
the fixed inner configuration has no Pareto outer coordinate. If T<1,
its complete Pareto outer interval is
    0 <= x1 < (2/pi) arccos(sqrt(T)).
The strict boundary must not be rounded into the reference.

This provides a reusable constructive threshold for a continuum of
outer coordinates, without running a radial search per candidate.
It does not establish that the upper-prefix family is the complete
front. For g=0 the entire unit curve is Pareto-optimal separately.

The research implementation bounds T using rational intervals for
the source radius, inner caps, and monotone switch. It returns no
threshold when a positive denominator cannot be separated. A binary
outer coordinate is accepted only if an outward lower bound on its
squared cosine strictly exceeds the upper threshold bound.
