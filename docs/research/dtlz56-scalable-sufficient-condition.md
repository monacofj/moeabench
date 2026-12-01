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
