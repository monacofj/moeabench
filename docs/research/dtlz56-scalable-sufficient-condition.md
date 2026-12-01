# Scalable sufficient-condition construction

2026-12-01. Research prototype, pending CI.

At fixed inner shape and radius R>1 let U=R² and C_active(1)
be the minimum of the source-active capacity polynomials evaluated
at unit radius, with outer coordinate zero. Each source-active
polynomial equals U at R. By concavity of the violation in squared
radius, any one such path having strictly positive unit-radius
violation excludes every smaller radius. Thus a sufficient condition
is z>(U-1)/(U-C_active(1)), where z=cos²(pi*x1/2), provided the
denominator is positive. This is a subset criterion, not a complete
parameterization. Other source shapes can require multiple paths.

The recurrence uses exact active-set decisions (endpoint equality),
vectorized floating-point arithmetic, and a positive proposal margin.
This margin is not a proven interval error bound. The numerical
prototype must not be advertised as a certified production sampler.
A deterministic Sobol proposal pool explores ordered endpoint pairs,
additional endpoints and the full feasible radius range; raw objective
farthest-first selection is used with unit-curve anchors.

The experiment tests 32, 128 and 2000 points, M5/6/10 and K1/10,
with exact rational auditing of up to 16 selected rows per configuration.
All rows are archived. This is a scalability and falsification test,
not all-row certification; unresolved results remain explicit.
No production dispatch changes or acceptance threshold.

## 2026-12-01 — Fast proposal falsification and correction

CI 46756058608 job 143031779418 failed at DTLZ5 M5 K1 n32: 9 PF, 7 dominated of 16 audited, generation 0.016846039 s. Inspection identified a concrete implementation error: initialization filled the entire DTLZ5 decision matrix with 0.5, including the outer angle, although the threshold derivation requires x1=0 and unscaled inner caps. Explicitly reset x1=0 before evaluating caps and check last objective zero and inner squared norm U. Added a new regression test reproducing the audit selection for both problems. The mathematical sufficient condition is unchanged; CI must confirm whether this correction resolves all discrepancies. No production changes.


## 2026-12-01 — Scalable sufficient-condition results and coverage follow-up

CI 46761881934 job 143052340099 passed all eight configurations, with 128/128 audited rows globally PF and no unresolved or dominated rows. Generation of 2000 points took 0.523–0.565 s (excluding audit). [CSV](data/2026-12-01-dtlz56-fast-scaling.csv) transcribes logs. Added a matched 32-point comparison with the frozen external challenge, previous rational constructive reference and native pymoo; all 32 fast points per configuration are audited rather than sampled. This does not establish all-row membership for large references or continuous completeness. Production dispatch remains unchanged.
