# Exact global Pareto front of original DTLZ5 and DTLZ6 for M=4

Research proof, pending independent review. Applies to every K>=1.

Let y be a feasible objective vector, r_y=1+g_y>1, c=y4,
A=y3², B=y2², C=y1². Define q=r²-c², beta=sin²(pi/(4r)),
H(r)=q beta² and L=min(B,C).

**Theorem.** y is globally Pareto optimal iff c<1 and
H(r_y)=L<H(1)=(1-c²)/4.

If c>=1, the feasible unit last-axis point dominates y.
Otherwise q>0 for all r>=1. The exact fixed-radius squared-energy
recurrence in docs/gt.md gives seven necessary and sufficient
inequalities for a feasible vector bounded componentwise by y:

- q beta <= A
- (q-A) beta <= B
- q beta² <= B
- q-A-B <= C
- q beta-B <= C
- (q-A) beta <= C
- q beta² <= C

Indeed, the first constrained allocation leaves Q=max(q-A,q beta).
The next requires Q beta<=B and leaves max(Q-B,Q beta)<=C.
Expanding these maxima gives precisely the seven inequalities.

Five left sides are strictly increasing in r>=1. In particular,
q beta is strictly increasing because r² sin²(pi/(4r)) increases
strictly (sin(t)/t decreases strictly on 0<t<=pi/4), and
-c² beta is nondecreasing. Subtracting A beta or a constant
preserves strict increase. Thus these five inequalities, satisfied
at the feasible source radius, hold at every smaller radius.
Only H(r)<=L remains to be checked.

With t=pi/(4r), the logarithmic derivative of H has the sign of
r²/(r²-c²)-2t cot(t). The first term is nonincreasing in r;
the second is strictly increasing, since the derivative of
t cot(t) with respect to t is (sin(t)cos(t)-t)/sin²(t)<0.
The sign expression is strictly decreasing. Therefore H is
strictly monotone or strictly increases then strictly decreases.
In particular, every interior value on a nontrivial closed
interval exceeds the smaller endpoint value.

If H(r_y)<L, continuity provides a smaller feasible radius.
If H(1)<=L, the unit radius is feasible. Either implies strict
dominance by nonnegative norm ordering. Conversely if
H(r_y)=L<H(1), every smaller radius has H(r)>L, excluding
all strict dominators. QED.

## Geometry

At the source radius, y1²=q cos²(theta2) cos²(theta3) and
y2²=q cos²(theta2) sin²(theta3). Each factor is at least beta,
so equality L=q beta² holds exactly when x2=1 and x3 in {0,1}.
Consequently the full M=4 PF is the g=0 curve plus precisely
the portions of these two surfaces satisfying H(r)<H(1).
Equivalently, on these surfaces,

c² < (1-4 r² beta²)/(1-4 beta²).

The denominator is positive for r>1. Equality is dominated,
not Pareto optimal. The numerator is positive because
r sin²(pi/(4r)) strictly decreases for r>=1: its derivative
has the sign of 1-2t cot(t)<0 on 0<t<=pi/4.

## Scope

This is an exact-real analytical result, not a floating-point
certificate or a production change. Independent review, directed
interval implementation, M>4 generalization, reference measure,
coverage and indicator fitness remain pending. Existing negative
scientific gates and regression tests are unchanged.
