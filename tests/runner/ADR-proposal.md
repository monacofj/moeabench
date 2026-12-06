# Proposed ADR: rootless Podman reference testing

Status: proposed; not accepted. Related issue #216 and PR #217.

## Context

Long-running scientific verification should be executable locally without depending on the availability or execution budget of hosted CI. The existing test runner and historical numerical contracts remain authoritative.

## Proposed decision

Use rootless Podman for local and CI reference execution on Linux amd64, with a digest-pinned base and wheel-hashed dependency lock after qualification. Expose the existing tests and independent scientific audit plans through Make. The committed source, effective numerical kernel, image identity, dependency versions, test exit status and evidence digests must remain distinguishable.

Parallelize independent audit tasks, not floating-point reductions. Preserve existing seeds and single-thread numerical library settings. Checkpoint reuse requires matching source, image, command and output digests. Incomplete tasks restart. Worker-count equivalence must be verified for each scientific plan before treating parallel execution as interchangeable.

Keep GitHub authentication outside containers. Publish bounded, allowlisted evidence using separate per-attempt refs without overwriting earlier evidence. Publication failure must remain distinguishable from scientific failure. Keep raw logs local unless reviewed.

## Compatibility

This proposal does not supersede ADR 0050 (environment provenance), 0056 (versioned certification), or 0059 (separate mathematical, environmental and result gates). A successful container build or test exit does not establish global Pareto membership or certify a release. No baseline regeneration is authorized by this proposal.

## Alternatives

Native execution has low overhead but makes environment reconstruction harder. Docker can provide similar isolation but adds a second engine to maintain. Hosted CI alone limits long-running work and local resource control.

## Acceptance gates

- Immutable base and wheel lock rebuilt successfully.
- Existing unit, integration and numerical regression contracts pass unchanged.
- Host-level resume and corruption rejection validated.
- Publication and retry validated with non-sensitive evidence.
- Scientific worker-count equivalence and native/container overhead measured.
- Performance certification interface assessed separately from basic qualification.
- Maintainer review and explicit approval before merge.

The infrastructure branch may be evaluated before the scientific audit branch is integrated; missing scientific implementation is not silently substituted.
