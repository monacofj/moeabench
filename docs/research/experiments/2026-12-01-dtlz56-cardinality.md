# Controlled cardinality comparison

2026-12-01. Research experiment, pending CI.

Freeze the exact candidate pool and the separately proposed challenge set
from the preceding experiments. Run farthest-first selection once to 32
points and evaluate its nested prefixes of size 8, 16 and 32. Check that
the first eight indices exactly equal the previously selected reference.
Record raw Euclidean maximum and mean distances on the pool and on each
certified held-out stratum, reference digests and input-file digests.
Nested reference sets must not increase nearest distances, apart from
the explicit numerical comparison tolerance of 1e-12.

This isolates selection cardinality from the candidate generation budget.
It cannot establish convergence of the pool itself, or continuous PF
coverage. No acceptance threshold is selected.
