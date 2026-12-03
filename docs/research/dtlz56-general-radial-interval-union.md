# General-dimensional radial dominance as an interval-union problem

Research theorem extending dtlz56-general-constraint-expansion.md.

For a feasible source y with c=y_M<1 and r_y>1, put u=r²,
t=pi/(4 sqrt(u)), beta=sin²(t). Each expanded inequality
can be written as

    (u-c²) beta^p - sum_i a_i beta^e_i <= b,

with a_i,b>=0 and 0<=e_i<=p. Dividing by beta^p>0 gives
the equivalent condition F(u)<=0, where

    F(u)=u-c²-sum_i a_i W(u)^(p-e_i)-b W(u)^p,
    W(u)=csc²(pi/(4 sqrt(u))).

**Theorem.** Every F is concave on u>=1. Consequently the
strict violation set F(u)>0 is an interval (possibly empty),
and global Pareto membership is equivalent to the union of
these violation intervals covering [1,r_y²).

Proof: the classical partial fraction identity
csc²(t)=sum_{n in Z}(t-n*pi)^(-2) gives, by pairing positive
and negative n and expanding their geometric derivatives,

    csc²(t)=1/t² + sum_{m>=0} d_m t^(2m),
    d_m=2(2m+1) sum_{n>=1}(n*pi)^(-2m-2)>0.

The expansion converges absolutely for |t|<pi. Substitution
t=pi/(4 sqrt(u)) gives W(u)=16u/pi² + d_0 +
sum_{m>=1} d_m (pi/4)^(2m) u^(-m).
Each term is convex on u>=1; the convergent sum is convex.
W is positive, so each nonnegative integer power of W is
convex by the convex nondecreasing composition rule (power
zero is constant). Thus F is concave. Its strict positive
superlevel set is an interval by concavity. The expanded
fixed-radius predicate is feasible exactly when every F<=0.
The norm-order theorem excludes every smaller radius exactly
when at least one F>0 at every u in [1,r_y²). QED.

If c>=1 the unit last-axis point dominates, and g=0 is
globally PF by the norm identity. This covers all cases.

This is an exact global criterion in arbitrary dimension,
not yet a constructive complete geometric parametrization.
It reduces the open-endpoint problem to finitely many
interval endpoints and their overlap. Touching open
intervals alone do not cover their common endpoint.
A validated implementation must prove coverage including
u=1 and arbitrarily close to r_y², or produce a feasible
smaller radius. No finite mesh or tolerance may replace
these obligations. Independent review and implementation
remain pending. No production changes.
