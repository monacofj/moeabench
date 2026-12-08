# Research laboratory notebook

This directory preserves the scientific investigation behind MoeaBench's
ground-truth generators. The normative decisions remain in ../adr/ and
the consolidated mathematical specification in ../rf.md.

## Reading and evidence

- [Chronological laboratory notebook](lab-notebook.md)
- [DTLZ5/6 certification status and mathematical index](dtlz56-certification-status.md)
- [Historical visual atlas](gt-visual-atlas.md)
- [Experimental record: higher-dimensional production audit](experiments/2026-12-01-dtlz56-production-audit.md)
- [Machine-readable summary data](data/2026-12-01-dtlz56-production-audit.csv)
- [Figure: higher-dimensional production membership](figures/2026-12-01-dtlz56-production-membership.svg)

Existing mathematical notes remain at their original paths to preserve
incoming links. New experiments should record the question, mathematical
assumptions, exact source revision, configuration, environment, method,
observations, negative results, uncertainty, and reproduction instructions.
Distinguish exact certificates, interval bounds, finite numerical observations,
and hypotheses. Keep original evidence immutable; corrections are dated
and cross-referenced. A CI success is not itself scientific acceptance.

Store compact derived data and reproducible figures in Git. Large raw
artifacts require a durable archive, checksum and explicit retrieval
instructions; a temporary Actions URL alone does not meet that requirement.
Do not describe a recovered summary as raw data. Where original evidence
has not been recovered, mark that fact explicitly.

The notebook is an evolving index, not a claim that historical evidence
recovery or publication-ready reproducibility is complete.


## Historical investigative replays

See [replay/README.md](replay/README.md) for reproducible historical experiments formerly collected as unit tests. Current independent scientific conformity checks are in [tests/scientific](../../tests/scientific/README.md).
