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


#### First quantitative comparison: native pymoo versus constructive MoeaBench

[CI run 46749379741](https://github.com/monacofj/moeabench/actions/runs/46749379741),
job 143007937565, source 4edfc9938ede1d65bf9ea1e9be4a3fb283769dec,
completed successfully on 2026-12-01. Both references returned 32
points, K=1, M=5 or 6. The constructive reference is experimental,
not the public higher-dimensional sampler. Targets were generated
using a new seed (17519), budget 48, and certified by the existing
membership oracle; this is independent input selection, not a separate
membership oracle. No framework-specific normalization was applied.

| Problem | M | Maximum constructive | Maximum pymoo | IGD1 constructive | IGD1 pymoo | Positive-radius IGD1 constructive | Positive-radius IGD1 pymoo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DTLZ5 | 5 | 0.131849 | 0.194640 | 0.055233 | 0.090964 | 0.058210 | 0.101764 |
| DTLZ5 | 6 | 0.171955 | 0.200239 | 0.100650 | 0.100047 | 0.103147 | 0.110969 |
| DTLZ6 | 5 | 0.365069 | 0.934805 | 0.215455 | 0.704953 | 0.218229 | 0.803851 |
| DTLZ6 | 6 | 0.369049 | 0.941139 | 0.222546 | 0.723343 | 0.225760 | 0.809485 |

The constructive reference improves the observed maximum in every
configuration. DTLZ6 mean distance decreases by approximately 69%
in both dimensions; DTLZ5 M6 mean distance is slightly worse despite
improved maximum and positive-radius mean. These observations are not
continuous covering certificates, nor a ranking study of actual MOEAs.
The native pymoo arrays were not individually certified by this
experiment. The comparison measures the references against the same
finite certified target set, not against one another as presumed truth.

[Log-derived CSV](../data/2026-12-01-dtlz56-pymoo-comparison.csv),
[figure](../figures/2026-12-01-dtlz56-pymoo-comparison.svg),
[reproduction code](../../../scripts/audit/dtlz56_external_experiment.py).
Full arrays, GD1/IGD+/spacing and metadata are in the CI artifact;
the CSV summarizes only the values printed to the log. Preserve full
artifacts before expiration. No claim of exhaustive framework superiority.
