# Constructive outer-angle interval survey

Date: 2026-12-01. Research experiment; results pending.

## Question

Which selected inner shapes at fixed positive radius have provably
nonempty Pareto outer-angle intervals, and how narrow are the
certified brackets at a small computational budget?

## Method

The [outer-angle theorem](../dtlz56-general-outer-angle-threshold.md)
establishes monotonicity. The [bracket method](../dtlz56-general-outer-brackets.md)
uses exact binary-representable decision parameters. For each DTLZ5
and DTLZ6, M=4,5,6, K=1, five inner patterns and two positive tails
yield 60 configurations. Patterns: all upper, last lower, first
lower, first upper with remaining interior, and all-interior negative
control. DTLZ5 tails are 3/4 and 1; DTLZ6 tails 1/1024 and 1.
Use four outer bisections, radial depth 4, root bits 32, pi terms 8.
Replay each conclusive certificate; assert the negative controls.
No outcome is assumed for other shapes.

Run from repository root:

    python -m scripts.audit.dtlz56_outer_survey

The existing adaptive workflow runs this with an eight-minute step
limit, records source SHA, Python and platform, exact rational trials,
CSV summary, and elapsed time including certificate replay. JSON and
CSV are uploaded temporarily; permanent archival of observed evidence
is a subsequent explicit task.

## Interpretation

An empty result is a proof for one fixed shape and tail, not for a
neighborhood. An unresolved shape is not empty. A bracket proves only
the stated lower interval and upper dominated interval. The survey
does not establish the complete shape domain, continuous coverage,
or indicator suitability. The original production sampler is untouched.
