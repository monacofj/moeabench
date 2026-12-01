# Exact radial reduction for an upper-endpoint angular prefix

2026-12-01. Research theorem, pending independent validation.

Let R>1 be the source radius, W_s=W(R), W(r)=csc²(pi/(4r)).
At each prefix in the inner capacity recurrence, let B be the sum of
the corresponding source squared objective caps and V the capacity at
a competitor radius 1<=r<=R. Always V<=B, because the sum path is
available. If the next angular coordinate is exactly its upper endpoint,
the new cap is a=(W_s-1)B. Since 2<=W(r)<=W_s, we have
(W-1)V<=a and V<=a. Therefore W V<=V+a and W V<=W a:
the multiply branch is a global minimizer of this recurrence step
throughout the entire lower radial domain, not just at the source.

Consequently any outermost run of l upper inner angles factors exactly
as W(r)^l times the remaining inner capacity. This identity does not
require the remaining angles to be endpoints.

## Complete criterion for a particular continuous family

Let d=M-2 and suppose x_2,...,x_(M-2) are all one, leaving
x_(M-1) arbitrary. Denote the first two squared objective caps
by a,b, put S=a+b, h=min(a,b), and c²=y_M². The exact capacity is

    C(r) = min(S W(r)^(d-1), h W(r)^d).

For c<1, global membership is equivalent to strict positivity
of F(r)=r²-c²-C(r) at every r in [1,R).

There is at most one branch switch, at W*=S/h. For nonzero inner
norm, 2<=W*<=W_s. If the last angle is an endpoint, W*=W_s
and the h W^d branch applies everywhere below R. If the last angle
is centered, W*=2 and the S W^(d-1) branch applies everywhere.
In both cases F(1)>0 is necessary and sufficient by concavity in
squared radius and F(R)=0.

Otherwise the unique switch r* is strictly between 1 and R.
The h W^d branch applies before the switch and S W^(d-1)
afterwards. Both corresponding violations are concave in squared
radius. Thus F(1)>0 and F(r*)>0 are jointly necessary and sufficient:
necessity follows from feasibility at these radii; sufficiency follows
from concavity on each segment and the exact zero at R. Equality at
either tested radius proves dominance. The unit-radius case is PF and
c>=1 is dominated by the last-axis unit point.

This is a complete exact-real membership criterion for the declared
family, including continuous interior terminal angles. It is not a
characterization of all inner shapes. In particular it does not imply
that all members of this family have a nonempty outer-angle interval.

The implementation encloses the two violations with exact rational
arithmetic. For the interior switch it bisects the monotone W function
against an outward interval for S/h; an ambiguous comparison retains
the existing enclosure. Any unresolved sign remains unverified.
No numerical inverse trigonometric evaluation is trusted.
