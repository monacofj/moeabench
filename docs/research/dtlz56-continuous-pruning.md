# Uniform dominance pruning for continuous covering cells

2026-12-01. Research extension of [the superset bound](dtlz56-general-continuous-superset.md).

Let a closed parameter cell have minimum radius strictly greater than
one. Let l_i>=0 be outward lower objective bounds valid throughout
the cell. If a unit-radius feasible image is componentwise bounded
by l, it strictly dominates every image in the cell, since all
cell radii exceed one. In squared coordinates the exact fixed-radius
capacity test at W=2 decides this sufficient condition:
if l_M>=1 the unit last-axis point suffices; otherwise require
1-l_M² <= C(l_1²,...,l_(M-1)²; W=2).
All computations use rational lower bounds. A failed test is not
evidence of membership. Cells touching radius one are retained,
including all unit-curve cells. This exclusion preserves a cover
of the entire PF and hence preserves the rigorous upper bound.

The bounded experiment uses the frozen eight-point references,
with split budgets 0,32,128, logs the outward upper radius, pruning
counts and elapsed time, and saves exact rational bounds with the
reference digest. These budgets are exploratory, not an acceptance
criterion. No result is yet available. Pruning only unit-dominated
cells need not remove every dominated region; tightness remains
an open obligation.
