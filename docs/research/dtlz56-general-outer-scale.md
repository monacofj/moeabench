# Reusable outer-scale interval verifier

2026-12-01. Research implementation. For fixed inner decisions and tail,
evaluate squared caps once at x1=0. Write z=cos²(theta1). The exact
violation at smaller radius r is r²-(1-z)U-z C0(r). For rational z
the verifier can evaluate this directly without inverse trigonometry.
All paths, radial W enclosures and capacities are independent of z
and can be cached across probes. Source-active paths still vanish
exactly at the source; their concavity gives an open suffix
certificate. The local derivative obstruction scales by z.

The implementation brackets the monotone strict threshold using
certified dominated and globally PF probes. Unverified probes cannot
advance the bounds. The result bounds a conceptual exact-real outer
scale; a binary decision returned by any future sampler must be
checked separately using an outward cosine enclosure. No production
change or coverage guarantee is implied.

The reflection-reduced ternary survey actually evaluated 156 fixed
inputs (78 per problem), 53 globally PF and 103 dominated, zero
unverified. Source 0a043e7f14760ae7a17518f0e486bfcfc5993251,
CI 46734884161, job 142955926323. The archived CSV transcribes the
observed logs, not raw rational certificates. See
[data](data/2026-12-01-dtlz56-ternary-survey.csv).
