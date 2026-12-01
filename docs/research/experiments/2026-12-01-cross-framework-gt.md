# Cross-framework GT comparison

Compare original equations, M, K, requested and effective cardinality,
source versions, decision/objective correspondence, global membership
when decisions are supplied, bidirectional nearest distances, held-out
certified targets by stratum, continuous bounds where available, spacing,
runtime and memory. Use fixed raw objective units first; normalized
comparisons must use one shared scale. Do not infer membership from
objective-only data or finite nondominance. Archive inputs and results,
including failures and missing configurations. Compare native references
and equal-cardinality references separately; do not silently resample.

The initial script scripts/audit/compare_external_gt.py accepts explicit
NPY objective arrays, reports directional GD1/IGD1/IGD+ and finite
max distances and spacing, and records hashes and effective cardinality.
It also accepts named externally exported arrays (PlatEMO, jMetal,
MOEA Framework) without requiring those runtimes. An optional pymoo
adapter generates a reference using the installed version, records
version, M, K, cardinality and source-file hash. It is a quantitative
comparison utility, not a mathematical certificate. No cross-framework
numerical experiment has yet been run. Pin external revisions before
publication and add independent held-out PF targets for all comparisons.

### First automated comparison

Run `python -m scripts.audit.dtlz56_external_experiment` after the existing resolution experiment. It uses the installed pymoo native API, records effective cardinality rather than silently correcting it, compares the frozen enriched selection at 32 points, and generates a fresh challenge (seed 17519, budget 48). Per-stratum nearest distances, GD1, IGD1 and IGD+ relative to this finite challenge, raw paired arrays and provenance are retained. The new challenge is independent of prior pool tuning, but uses the same membership oracle. Results pending.
