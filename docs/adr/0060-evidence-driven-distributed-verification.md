# ADR 0060: Distributed reference verification

## Status

Accepted — original decision 2026-12-04 (issue #216, PR #217); revised
by maintainer authorization on 2026-12-05 to simplify deployment.
The dedicated protected-gate architecture is superseded;
its implementation and qualification evidence remain in Git history,
issue #216 and closed PR #218.

## Decision

Use the rootless Podman reference executor on local and hosted Linux
x86_64. Preserve the existing test.py scopes, digest-pinned base,
wheel-hashed dependencies, runtime checks, exact committed source,
bounded per-attempt evidence, publication and checkpoint/resume.
Independent audit tasks may be parallelized subject to scientific
qualification of worker-count equivalence.

Make targets without -ci execute locally. Targets ending in -ci
explicitly dispatch their complete selected scope on GitHub Actions
for the exact pushed revision. Numeric, performance and GT
certifications remain separate explicit operations. Performance
requires its applicable successful numeric evidence; numeric success
never triggers performance, baseline recording or GT calibration.
Historical long-running scientific research and calibration workflows
are explicitly dispatched, not triggered by ordinary PR updates.
Keep existing focused regression checks and independent scientific
contracts; changing scheduling does not change their assertions.

Ordinary development CI is adaptive for unit, integration and numerical
basic scopes: reuse complete matching trusted execution evidence and run
only missing scopes. No evidence or any verification/transport uncertainty
means execute. Explicit local and remote requests always execute their scope.
Draft PRs use adaptive scheduling. Marking a PR ready for review, and
subsequent updates while ready, execute the fresh full basic suite in
Podman and the existing conventional native regression workflows. The
native checks retain their assertions and explicit dispatch; they do not
repeat automatically on draft PRs to main. No required check is retired
before qualification. Other branch targets retain their original policy. Use conventional GitHub checks and branch
protection rather than a dedicated GitHub App, privileged
pull_request_target workflow, custom status issuer or per-identity
administrative approval registry. Before integrating a candidate,
the maintainer must confirm a fresh complete basic CI execution
for the current merge candidate and review all applicable
scientific certification evidence under ADRs 0050, 0056 and 0059.
Unknown applicability, missing, stale, failed or untrusted mandatory
evidence blocks maintainer approval. Expensive certification is not
automatically triggered by a merge request. Conventional protection
should require the existing basic checks and an up-to-date candidate;
until configured, the maintainer applies these checks explicitly.
No custom automated scientific acceptance gate is required. Routine CI
reports changed scientific identities, environment, certification records
and basic failures as review signals, not automatic recertification orders.
The maintainer decides which scientific scope is affected and whether valid
prior evidence suffices. Prefer explicit local certification; remote remains
available. Neither an unchanged base nor a passing basic suite certifies a
release or resolves an existing scientific obligation.

## Evidence and trust

Bind evidence to exact source and verification identities under ADR
0056, execution environment and contract, selection, applicable
inputs, observed outcomes and artifact digests. Preserve per-attempt
provenance and distinguish publication failure from execution failure.
An optional signed attestation is an assertion of observed execution,
not a mathematical proof or release certificate. Independently
validate its authenticity, applicability and completeness when relied
upon. Do not expose signing credentials to candidate code or fork PRs.
For routine scheduling only, trust the stable maintainer signing key from
the base checkout or successful same-repository GitHub Actions execution
with matching workflow provenance and actual complete receipts. The
trusted issuer asserts the observed image and complete inventory; compare
the candidate runner contract to the base, both scientific digests and the
reference environment. No per-source administrative inventory is required.
This cooperative maintainer trust model is not adversarial verification.
No ordinary result substitutes for fresh final CI or promotes a certificate. Kernel and CPU variation remain possible.

## Compatibility

ADRs 0050, 0056 and 0059 remain normative. Existing test assertions,
numerical tolerances, statistical design, historical references,
independent mathematical/environment/result gates and release
acceptance requirements are unchanged. This decision does not
authorize regression modification, calibration, baseline replacement,
release promotion or scientific PR merge.

## Operational scope and closure

Retain local execution, explicit hosted execution, publication,
checkpoint/resume, the pinned reference environment and conventional
regression workflows. Preserve historical qualification evidence and
optional offline evidence tooling. Qualify adaptive reuse and fallback in
the ordinary workflow before relying on them to avoid redundant execution.
Retire the experimental protected issuer, protected diagnostic,
shadow policy and policy-dependent image-publication workflows.
Preserve the already published OCI image and its historical provenance;
ordinary reference execution builds from the pinned base and hashed
wheel lock, so it does not require the experimental registry policy.
Remove the dedicated App, its credentials and special Actions policy,
and obsolete repository policy variables. No new custom security
infrastructure is needed. Further scientific qualification takes place
on the scientific branch under the applicable ADRs.
