# Constructive M4 reference domain for original DTLZ5/6

Research specification, not an accepted production sampling policy.

Using the exact M4 theorem, let R=1+K/4 for DTLZ5 and R=1+K
for DTLZ6. The positive-g PF has two symmetric branches indexed
by x3=0 or 1, with x2=1, 1<r<=R and

    0 <= c < C(r),
    C(r)=sqrt((1-4*r²*beta²)/(1-4*beta²)),
    beta=sin²(pi/(4*r)).

Set x1=2*asin(c/r)/pi. For DTLZ5 choose all K tail coordinates
equal to 1/2+sqrt((r-1)/K); for DTLZ6 choose all equal to
((r-1)/K)^10. These are feasible and realize the prescribed
radius in exact real arithmetic. The g=0 curve is separately
parametrized by x1 in [0,1], arbitrary inner angles in decision
space, and the original zero-distance tail.

The limit of C(r)^2 as r approaches 1 from above is
1-2/pi, by differentiating numerator and denominator.
The positive-g boundary c=C(r) is dominated, so a sampler
must not silently include it as PF. The closure may be used
for supremum-distance coverage bounds, but not as a set of
certified PF members.

A finite precision implementation must reclassify the actual
stored decision, not the intended exact parametrization.
Use strict interior nodes, then independently certify each
stored decision. Include g=0 anchors and both symmetric
branches. The allocation of samples across the curve and
surfaces, reference measure, and normalization remain
explicit design decisions; uniform parameter spacing does
not imply uniform objective-space spacing. Compare coverage
and indicator error before selecting a production policy.

No change to production, ADR0059, or frozen regression
baselines is authorized by this research specification.
