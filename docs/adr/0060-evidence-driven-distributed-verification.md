# ADR 0060: Distributed reference verification

## Status

Accepted — original decision 2026-12-04 (issue #216, PR #217); revised
by maintainer authorization on 2026-12-05 to simplify deployment.
The previous adaptive and protected-gate architecture is superseded;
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

Ordinary PR CI executes its existing regression checks without
attestation-based skipping. Use conventional GitHub checks and branch
protection rather than a dedicated GitHub App, privileged
pull_request_target workflow, custom status issuer or per-identity
administrative approval registry. Before integrating a candidate,
the maintainer must confirm the complete applicable basic checks
passed for the current merge candidate and review all applicable
scientific certification evidence under ADRs 0050, 0056 and 0059.
Unknown applicability, missing, stale, failed or untrusted mandatory
evidence blocks maintainer approval. Expensive certification is not
automatically triggered by a merge request. Conventional protection
should require the existing basic checks and an up-to-date candidate;
until configured, the maintainer applies these checks explicitly.
No custom automated scientific acceptance gate is required.

## Evidence and trust

Bind evidence to exact source and verification identities under ADR
0056, execution environment and contract, selection, applicable
inputs, observed outcomes and artifact digests. Preserve per-attempt
provenance and distinguish publication failure from execution failure.
An optional signed attestation is an assertion of observed execution,
not a mathematical proof or release certificate. Independently
validate its authenticity, applicability and completeness when relied
upon. Do not expose signing credentials to candidate code or fork PRs.
No local result automatically substitutes for ordinary CI or promotes
a scientific certificate. Kernel and CPU variation remain possible.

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
optional offline evidence tooling without deploying adaptive skipping.
Retire the experimental protected issuer, protected diagnostic,
shadow policy and policy-dependent image-publication workflows.
Preserve the already published OCI image and its historical provenance;
ordinary reference execution builds from the pinned base and hashed
wheel lock, so it does not require the experimental registry policy.
Remove the dedicated App, its credentials and special Actions policy,
and obsolete repository policy variables. No new custom security
infrastructure is needed. Further scientific qualification takes place
on the scientific branch under the applicable ADRs.
