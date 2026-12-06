# General-dimensional separation of outer angle and radial membership

Research extension of [the interval-union theorem](dtlz56-general-radial-interval-union.md).
No production or acceptance change.

## Exact scalar threshold for a fixed inner shape

Fix a source radius R>1 in the admissible original radial range and
inner angles theta_2,...,theta_(M-1) in their admissible intervals
at R. Let v_i (i=1,...,M-1) be the nonnegative squared coordinates
of the corresponding unit inner spherical image, so sum(v_i)=1.
For outer angle theta_1 define A=R^2 cos^2(theta_1). The source
squared caps are a_i=A v_i and c^2=R^2-A.

Define C(r) by the implicit capacity recurrence on v:
C_1=v_1 and C_j=min(C_(j-1)+v_j, W(r) C_(j-1), W(r) v_j),
where W(r)=csc^2(pi/(4r)). Induction shows that capacity is
positively homogeneous in the caps. It is nondecreasing in r,
and C(R)=1: the actual inner source is feasible, and the
sum branch gives the upper bound sum(v_i)=1.
Consequently 0<=C(r)<=1 for 1<=r<R.

If c>=1 the source is dominated by the unit last-axis point.
Otherwise the exact fixed-radius criterion is
    r^2 - c^2 <= A C(r),
or equivalently
    A (1-C(r)) <= R^2-r^2.

Therefore the source is globally Pareto-optimal exactly when
    A > (R^2-r^2)/(1-C(r))  for every 1<=r<R.
A zero denominator means that no outer angle can be Pareto-optimal
for this fixed radius and inner shape. This formulation also
excludes c>=1 automatically: A<=R^2-1 cannot satisfy the strict
inequality at r=1 because C(1)>=0.

Define T as the supremum of the displayed ratio, assigning +infinity
to zero denominators. A>T is sufficient and A<T is impossible.
At A=T membership holds precisely when the supremum is not attained
at any r in [1,R). The strict endpoint convention is essential.

Thus for any fixed positive radius and inner shape the admissible
Pareto outer angles form an initial interval, possibly empty, with
one endpoint whose inclusion must be proved. If T<R^2, all
theta_1 with cos^2(theta_1)>T/R^2 are Pareto-optimal; if T>R^2
none are. At equality use the nonattainment rule. No monotonicity
of the ratio itself is assumed.

## Consequence for a constructive generator

This separates the outer-angle degree of freedom from the
higher-dimensional inner shape. A generator can enumerate or
sample admissible inner shapes and radial values, then use a
certified threshold bracket to construct the outer interval.
Sampling just a finite collection of shapes does not establish
coverage. The open-inner-angle theorem restricts nonempty
positive-radius shapes to the boundary of the inner decision box.

The remaining obligations are to bound the supremum rigorously
(including its open endpoint), characterize which boundary shapes
have nonempty intervals, and prove a finite reference coverage
criterion. The implicit capacity evaluator avoids enumerating
exponentially many expanded paths, but exact rational bit complexity
and subdivision costs remain separate from its O(M) recurrence.
