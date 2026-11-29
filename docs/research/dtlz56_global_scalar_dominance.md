# Exact scalar reduction of global dominance in original DTLZ5/6

Scope: original DTLZ5/6, M=4, K=1, exact real objective images. This theorem applies to all angular faces simultaneously, not just the previously certified support surfaces.

## Bounded two-component norm lemma

For nonnegative caps A,B and angle t in [a,pi/2-a], with 0<a<=pi/4, the maximum squared feasible length of (s cos(t),s sin(t)) under the componentwise caps is

    C(A²,B²;q) = min(A²+B²,A²/q,B²/q), q=sin²(a).

Necessity follows from the squared norm and the lower bound sin(a) on both direction components. For sufficiency, for any squared length z>0 below this minimum, choose the squared first component in the intersection [q z,(1-q)z] intersect [z-B²,A²]. This intersection is nonempty by the three inequalities and q<=1/2. The zero-length case is immediate. Every smaller length is feasible by scaling.

## Exact global dominance criterion

Let y=(y1,y2,y3,y4) be a feasible original objective vector, with radius R0=||y||2. A competing radius R=1+g has inner angles in [a,pi/2-a], a=pi/(4R), and unrestricted first angle in [0,pi/2]. Define q(R)=sin²(pi/(4R)) and

    U(R) = C(y1²,y2²;q(R))
    V(R) = C(U(R),y3²;q(R))
    W(R) = V(R)+y4².

The first application of the lemma gives the maximum squared length of the first two objectives under their caps. Every length from zero to that maximum is attainable. The second application gives the maximum squared length of the first three objectives under their caps and the second-angle restriction. The unrestricted first angle then permits every squared total length from zero to W(R), with all four objective caps satisfied. Thus a feasible original competitor of radius R satisfying F_i<=y_i for every i exists **if and only if R²<=W(R)**. All original radial magnitudes in [1,Rmax] are feasible; Rmax=5/4 for DTLZ5 and 2 for DTLZ6.

Strict dominance necessarily reduces radius because all objectives are nonnegative and at least one decreases strictly. Conversely, a cap-feasible competitor with smaller radius necessarily decreases at least one objective strictly. Therefore:

    y is globally dominated iff there exists R in [1,R0) with R²<=W(R).

This is an exact necessary-and-sufficient scalar criterion, including equality cases, g=0, all angular faces, and all cross-face competitors. It does not require numerical multiobjective optimization. A feasible competitor can be reconstructed by the interval intersections in the lemma, then the original angles and a feasible tail.

## Further simplification

Expanding the nested minima gives

    W(R)=y4²+min(
      y1²+y2²+y3²,
      y1²/q+y3²,
      y2²/q+y3²,
      (y1²+y2²)/q,
      y1²/q²,
      y2²/q²,
      y3²/q).

Consequently the scalar condition is the conjunction of seven explicit inequalities. The first is automatically satisfied for R<R0. The remaining inequalities must be solved on the half-open interval [1,R0), preserving equality and endpoints. This is not yet a certified scalar root isolation algorithm or a complete explicit partition of the Pareto front.

## Scope

No production sampler, stored floating objective alignment, finite GT coverage, indicator adequacy or scientific certification is established by this theorem alone. Next implement exact/outward interval evaluation and rigorous scalar feasibility, including tangencies and the open upper endpoint. Existing negative GT gates remain mandatory.
