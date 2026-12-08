# ADR 0062: Remove obsolete pre-release persistence and execution interfaces

## Status
Accepted by maintainer, 2026-12-08 (#245).

## Decision
Supersede only the compatibility requirement for `workers` in ADR 0005 and the `problem.txt` manifest requirement in ADR 0011. Experiment execution remains serial; `workers` is removed from the signature and explicitly rejected rather than silently swallowed by MOEA overrides. New ZIP exports use the existing README.md as the sole human-readable manifest, preserving the information previously in problem.txt, and metadata.json as the structured manifest. The binary payload, CSV names, selective save/load modes, execution provenance, and scientific acceptance remain unchanged. Existing archives are not rewritten. This decision supplements ADR 0032 and does not relax its metadata requirements.

Deprecated report and aggregate/metric selector aliases may be removed in favor of the canonical interfaces already established by ADRs 0012 and 0034. No numerical behavior changes are authorized.
