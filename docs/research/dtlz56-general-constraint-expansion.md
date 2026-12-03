# General-dimensional exact fixed-radius constraint expansion

Research note; not a complete M>4 Pareto characterization.

For a feasible nonnegative objective cap y with M>=3, set
r=1+g, c=y_M, beta=sin²(pi/(4r)), q=r²-c².
For positive source g, c>=1 is dominated by the unit last axis.
Otherwise q>0 on the entire competitor interval.

The exact squared-energy greedy recurrence starts with Q=q.
For j=M-1,...,2 require Q beta<=y_j² and replace
Q by max(Q-y_j²,Q beta). Finally require Q<=y_1².

A finite symbolic expansion follows by maintaining a set S of
expressions, initially {q}. At step j impose s beta<=y_j²
for every s in S, then replace S by
{s-y_j² : s in S} union {s beta : s in S}.
At the end impose s<=y_1² for every s in S.

Proof: multiplication by beta>0 and subtraction of a constant
commute with finite maxima. Induction gives Q=max(S) at every
step. Hence the expanded inequalities are exactly equivalent
to the greedy predicate, including negative individual terms.
No angular discretization or floating-point approximation is
required for this algebraic equivalence.

Each expression has form q beta^p - sum_i y_i² beta^e_i,
where 0<=e_i<=p. Expressions with p=0 or p=1 are strictly
increasing in r (for q beta use the strict decrease of sin(t)/t
with t=pi/(4r); each subtracted term is nondecreasing).
Those constraints, satisfied at the feasible source radius,
can therefore be dropped for every smaller competitor radius.
For M=3 all constraints have p<=1, so every positive-g point
is dominated by a unit-radius feasible point. For M=4 the
remaining constraints reduce to q beta²<=min(y_1²,y_2²),
recovering the exact M4 theorem.

For M>4, mixed higher-power expressions remain. Their
monotonicity or endpoint-minimum properties must be proved
before any analogous full-front theorem is claimed.
The expansion may be exponential in M; the original O(M)
greedy recurrence remains preferable for fixed-radius evaluation.
No production or regression changes are proposed here.
