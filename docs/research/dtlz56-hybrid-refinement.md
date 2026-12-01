# Targeted hybrid refinement of original DTLZ5/6 references

2026-12-01. PR #212, issue #175. Research protocol for the existing
native benchmark certification, not the general adaptive architecture of
#215. The production higher-dimensional generator is unchanged.

## Motivation and mathematical scope

A constructive sufficient condition gives exact-real Pareto membership
but need not describe every PF stratum. The fast sampler has strong
observed mean coverage; its finite-target maximum was worse than the
previous constructive pool for every M5/M6 K1 comparison. Neither
finite-target comparison certifies the entire continuous PF.

For a reference R and independent steering targets T, define
d(t,R)=min_{r in R} ||t-r||_2 in raw objective units. Select the largest
remaining gap and use that target's objective direction as positive
Chebyshev weights (explicit relative floor 1.01e-7). The scalar solver
is bounded and approximate. Its scalar gap does not imply global
Pareto membership; every proposal must pass the rational original
decision verifier and replay before inclusion. The candidate is
evaluated from its actual stored decision, not from scalarized
objectives.

At fixed cardinality, consider replacing each non-unit reference row
with the new candidate. Accept only a strict lexicographic improvement
of (maximum, mean) steering distance. This protects the unit curve
anchors and ensures non-increasing steering maximum; it does not
guarantee improvement on unseen targets or continuous coverage.
No candidate may be added on an inconclusive certificate.

## Reproducible pilot

Source implementation: [hybrid experiment](../../scripts/audit/dtlz56_hybrid_experiment.py).
Both problems, M5/M6, K1, 32 reference points, 12 scalar attempts,
absolute scalar tolerance 1e-5 and at most 12000 nodes per attempt.
Steering seed 17541, budget 32; held-out seed 17543, budget 48.
The held-out targets are generated after selection and never used by
the replacement criterion. Both target families use the same
mathematical oracle, but independent deterministic proposal seeds.
They are finite structured challenges, not independent uniform
samples of the complete PF. Preserve rejected attempts and solver
failures, all final decisions/objectives and membership evidence.
Run: python -m scripts.audit.dtlz56_hybrid_experiment.

## Quality dimensions and dimensional extension

The follow-up [MaOP audit](../../scripts/audit/dtlz56_maop_quality.py)
uses M20/M40, K1, n=128 and 2000. It measures generation time,
actual matrix storage, cardinality, uniqueness, local nearest-neighbor
spacing (density proxy), coefficient of variation of spacing
(regularity proxy), and finite coverage per unit/positive-radius
stratum. It audits a deterministic subset of selected decisions
with the rational verifier; it does not call the large RF fully
certified. No universal intrinsic density is defined for a mixed
dimensional PF: report spacing separately for each known stratum.
Use the same fixed challenge for both cardinalities of each
configuration, without selecting against it. A lack of certified
positive-radius targets is explicitly inconclusive, not zero error.

The exact-real recurrence is general in M, but the numerical
implementation, the rational oracle cost and the distribution of
the proposal pool require separate dimensional validation.
No arbitrary acceptance thresholds or change to ADR 0059 are made.
Continuous coverage, reference equivalence and final integration
remain separate gates. The experiment is bounded to avoid
indefinitely expensive CI work.
