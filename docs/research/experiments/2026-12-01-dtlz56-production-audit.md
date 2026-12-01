# Higher-dimensional actual production reference membership audit

Date: 2026-12-01. Source:
[2ba5d66](https://github.com/monacofj/moeabench/commit/2ba5d66ac3014cb4364a9f957dce4ed42c0bf512).
[CI run 46706785025](https://github.com/monacofj/moeabench/actions/runs/46706785025),
job 142855003614.

## Protocol

For DTLZ5 and DTLZ6, M=5 and 6, K=1, sample eight decisions from the
actual public PS generator once per configuration. Independently check
the objective alignment and apply the implicit radial certificate.
Initial depth=4, root_bits=32, pi_terms=8. Refine unresolved inputs
without replacing them, using (8,48,12) and (12,64,16). The audit code
is scripts/audit/dtlz56_implicit_batch_audit.py; the workflow is
.github/workflows/gt-dtlz56-final-small-selected-175.yml at the cited source.

## Observations

[Machine-readable summary](../data/2026-12-01-dtlz56-production-audit.csv)
and [membership figure](../figures/2026-12-01-dtlz56-production-membership.svg).

31 of 32 decisions globally PF, zero proved dominated, one unresolved.
DTLZ5 M6 zero-based row 2 remained source_suffix_unresolved after both
refinements. Initial audit times in the CSV are rounded to milliseconds,
exclude refinement and sampling, and are not portable performance claims.

## Evidence and reproducibility limitations

The CSV is a transcription of observed CI summary counts and timings,
not the raw decision matrix or the exact rational certificate records.
The original workflow writes gt175-implicit-*.json with exact decision
inputs, certificates, source/environment metadata and matrix digests.
The original raw artifacts have not yet been copied into a permanent
archive. Environment versions must be obtained from those records.
The result does not certify full-front coverage or indicator suitability.

The SVG is a derived rendering of the CSV, not an independent experiment.
Recreate it using scripts/audit/plot_research_membership.py from the
repository root. The script is intended for this summary schema.
