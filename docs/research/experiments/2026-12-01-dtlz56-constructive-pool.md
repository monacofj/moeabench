# Constructive certified-subset experiment

2026-12-01. Research prototype; not the public GT generator.

Generate unit-radius anchors and a bounded set of dyadic inner/radial
shapes, using the symbolic degree obstruction to skip impossible
patterns. For each fixed shape use the general outer-scale bracket
to propose three outer coordinates, and restore terminal reflection.
Every actual binary64 decision must independently receive a globally
PF certificate from the implicit radial classifier, with replay.
Dominated and unresolved proposals are counted and rejected. Select
distinct objective images by deterministic normalized farthest-first
selection with both unit-curve endpoints retained. Fail rather than
pad when the certified pool is insufficient.

The first bounded experiment uses both original problems, M=5,6,
K=1, six inner shapes, two tails and eight selected decisions. The
existing selected-reference workflow executes the experiment, with an
eight-minute limit and exact input/certificate JSON artifacts.
Independent objective alignment, environment, source SHA and selected
matrix digests are recorded. No claim of coverage, regularity,
indicator suitability or production acceptance is made.

The enumeration order and finite budget are explicit experimental
choices, not a proposed canonical sampling measure. The next work
must test larger and more varied shape/radial budgets and compare
coverage with a separately constructed reference domain. All
numerical results are pending CI. Run:
    python -m scripts.audit.dtlz56_constructive_experiment
