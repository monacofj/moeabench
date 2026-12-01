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
