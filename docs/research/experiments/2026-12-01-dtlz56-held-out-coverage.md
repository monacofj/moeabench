# Held-out finite coverage diagnostics for constructive references

2026-12-01. Research experiment; results pending.

The selected eight-point reference is frozen before challenge generation.
The challenge proposes four unit-radius coordinates absent from the
selection pool and up to 24 mixed angular configurations using a
fixed Python random seed (17503), quarter-grid inner angles, and
distinct positive radial tails (5/8,7/8 for DTLZ5; 1/16,1/256 for DTLZ6).
It does not use candidate objective distances to generate the challenges.
Every challenge is independently classified using the same rigorous
membership verifier, so this is a separate input set, not an independent
mathematical oracle. Dominated and unresolved proposals are retained
as evidence and excluded from PF distance summaries.

Measure raw Euclidean nearest-reference distances within the selection
pool and in the certified held-out set, reporting maximum, mean, median,
and per-row distances, separately for unit and positive radius.
An absent certified stratum is reported explicitly, never scored zero.
The observed finite-set maximum is not a rigorously rounded bound and
does not certify continuous coverage. In exact arithmetic the maximum
over a PF subset is a lower bound on the whole-front covering radius,
not an upper bound.

The next obligation is a provable upper bound across continuous radial
and angular cells, with a stated metric and acceptance tolerance.
The present experiment does not choose that tolerance or change ADRs.
