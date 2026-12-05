# ADR 0060: Evidence-driven distributed verification

## Status

Accepted architecture — maintainer decision 2026-12-04, issue #216, PR #217.
Implementation and deployment qualification remain pending.

## Decision

Local and hosted execution use the same qualified Podman reference executor.
Automatic development CI is adaptive: reuse authenticated, applicable,
successful evidence from local or hosted execution; execute only missing
ordinary required checks. Explicit Make targets ending in -ci and equivalent
workflow dispatch controls always execute their requested scope on CI,
without an additional FORCE flag.

Before merge, require a fresh independent full basic suite in CI for the
actual merge candidate and valid evidence of all applicable scientific
certifications. Missing, stale, failed or untrusted mandatory certification
evidence blocks merge; the merge gate does not automatically launch expensive
certification. Explicit remote requests remain available. Branch protection
must enforce this gate before merge; a post-merge run is not a substitute.

Scientific certification stays separately authorized and scoped. Numeric
success never triggers performance certification, baseline recording or GT
calibration. The approved scientific acceptance matrix determines applicable
certifications. Unknown requirements must not be treated as satisfied.

## Evidence protocol

An execution attestation is a trusted issuer's assertion of observed execution,
not a mathematical proof. Bind a versioned scope, exact command and selection,
both ADR 0056 content digests, the qualified execution contract (runner, lock,
immutable image and runtime checks), applicable reference/input hashes, exit
status, complete outcomes, artifact digests and UTC execution time. Content
identities, rather than file modification times, govern invalidation.
Timestamps are provenance; explicit expiry/revocation may further restrict
reuse. Initially use the whole scientific source and verification digests for
every scope. Finer dependency graphs require independent qualification.

Only complete passing evidence is reusable. Partial, skipped mandatory,
negative and unknown outcomes do not satisfy required checks. Authenticate
the exact attestation and artifact hashes. A hash, successful publication,
Git author string or self-asserted JSON alone is not authentication. Trust
roots and acceptance policy are maintained independently of candidate source.
Do not expose signing credentials to candidate code or fork PRs. Reject
untrusted, malformed, revoked or mismatching evidence; ordinary adaptive
checks fall back to execution. Do not enable skipping until the independent
verifier and trust boundary are qualified.

The operational execution contract is distinct from scientific identity.
Changes to execution semantics invalidate execution attestations, while
documentation and runner-only changes do not alter ADR 0056 content digests.
Pin image and wheel bytes and verify actual numerical kernels. Kernel and CPU
variation remains possible. Frozen performance and GT inputs are separately
bound. Evidence is immutable per attempt and published outside candidate
source. Local and hosted producers use the same protocol. An attestation
does not automatically promote a release certificate.

## Compatibility

ADRs 0050, 0056 and 0059 remain normative for scientific acceptance.
This decision changes execution scheduling, not existing test assertions,
numerical tolerances, statistical design, historical references, or independent
mathematical/environment/result gates. No regression modification, calibration,
baseline replacement, release promotion or merge is authorized by this ADR.

## Deployment gates

1. Qualify evidence production, authenticity, completeness and invalidation.
2. Qualify the independent verifier, including adversarial negative cases.
3. Qualify explicit remote dispatch and adaptive fallback.
4. Enforce independent basic and applicable certification gates before merge.
5. Only then retire redundant automatic workflows. Maintain full execution
   capability for independent review and troubleshooting.

Until these gates pass, retain existing required verification without skips.
