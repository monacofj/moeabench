# A global g=0 dominance exclusion for the x2=0 face of original DTLZ5/6

Research theorem, 2026-11-29. Scope: original DTLZ5 and DTLZ6, **M=4, K=1**, exact mathematical decision-image objectives. This is an analytic result; it is not a certificate of stored floating-point objectives, finite GT coverage, or indicator quality.

## Statement

For every feasible original decision with **g>0 and x2=0**, regardless of x1 and x3, its objective image is **strictly Pareto dominated** by the objective image of a feasible **g=0** decision. Thus no positive-g point on the closed angular face x2=0 belongs to the global Pareto front.

The claim holds uniformly over the original g ranges: 0<g<=1/4 (DTLZ5, K=1) and 0<g<=1 (DTLZ6, K=1). In fact, the objective-space argument below works for every g>0 for which the original angles and a g=0 tail are feasible.

## Proof

Write R=1+g>1, alpha=pi*x1/2 in [0,pi/2], a=pi/(4R), and b=pi/2-a. The original DTLZ5/6 angle definitions give theta2=a when x2=0 and theta3 in [a,b] for any x3 in [0,1]. The first three objectives are

    (F1,F2,F3) = R*cos(alpha) * v,
    v=(cos(a)*cos(theta3), cos(a)*sin(theta3), sin(a)),

and F4=R*sin(alpha). At g=0, both inner angles equal pi/4, giving the three-component direction c=(1/2,1/2,1/sqrt(2)) and unit radius.

**Componentwise angular bound: R*v >= c.** Since theta3 lies in [a,b], with 0<a<pi/4 and b=pi/2-a,

    v1 >= cos(a)*cos(b) = cos(a)*sin(a),
    v2 >= cos(a)*sin(a).

Concavity of sine on [0,pi/2] yields sin(z) >= 2*z/pi, with strict inequality for z in (0,pi/2). Consequently, for g>0,

    R*cos(a)*sin(a) = (R/2)*sin(pi/(2R)) > 1/2.

For the third component, h(R)=R*sin(pi/(4R)) is strictly increasing on R>=1: putting z=pi/(4R), its derivative equals sin(z)-z*cos(z)>0 for z>0, since the derivative of sin(z)-z*cos(z) with respect to z is z*sin(z)>0 and its value at z=0 is zero. Hence

    R*v3=R*sin(pi/(4R)) > sin(pi/4)=1/sqrt(2).

Thus **R*v_i>c_i for all three components**.

**Global feasible dominator.** Let L=R*sin(alpha).

* If L>=1, choose the feasible g=0 decision with first angle alpha'=pi/2 (x1'=1). Its objective vector is (0,0,0,1), which componentwise dominates (F1,F2,F3,L). Dominance is strict: when L>1 the last objective is strictly smaller, and when L=1 the candidate has cos(alpha)>0 because R>1, hence its first three objectives are positive.
* If 0<=L<1, choose a feasible g=0 decision with first angle alpha'=arcsin(L), equivalently x1'=2*arcsin(L)/pi; the original tail can always be set to g=0 (DTLZ5: x4'=1/2; DTLZ6: x4'=0). The dominator has objectives (sqrt(1-L^2)*c1, sqrt(1-L^2)*c2, sqrt(1-L^2)*c3, L). Because R>=1,

    sqrt(1-R^2*sin(alpha)^2) <= cos(alpha).

Therefore, for each i=1,2,3,

    sqrt(1-L^2)*c_i <= cos(alpha)*c_i < R*cos(alpha)*v_i=F_i

whenever cos(alpha)>0. The condition L<1 ensures cos(alpha)>0. The fourth objectives are equal. This is strict Pareto dominance.

No candidate on the stated face is globally Pareto optimal. QED.

## Consequences and limits

The existing exact same-ray exclusion proves that every positive-g global PF candidate must have x2 or x3 equal to a boundary value 0 or 1. The present independent g=0 comparison **eliminates the entire x2=0 face**, including x3=0, x3=1 and their intersections. Therefore a **necessary** (not sufficient) condition for positive-g PF membership in original M4/K1 DTLZ5/6 is now:

    x2=1 OR x3=0 OR x3=1, with x2>0 whenever x2 is not 1.

The exact x2=0 exclusion also applies at all x1 endpoints and for arbitrarily small strictly positive g; there is no tolerance cutoff. It does **not** exclude the g=0 curve, prove any other boundary face globally PF, characterize the whole positive-g PF, or establish coverage/fitness of any 16-point or higher-budget GT.

**Follow-up:** add a proof-aware fail-closed classifier/replay and additive research tests on this theorem. Do not change production, accepted ADRs, existing regression tests, frozen baselines, or the required negative original GT gates.
