<!--
SPDX-FileCopyrightText: 2026 Monaco F. J. <monaco@usp.br>
SPDX-License-Identifier: GPL-3.0-or-later
-->

# ADR 0064 — Reuse qualified evidence in ready pull requests

Status: Accepted
Date: 2026-12-24

## Context

ADR 0060 limited adaptive reuse to draft pull requests (and strictly
documentation-only ready ones), and ADR 0063 retained a fresh complete Podman
BASIC run on every ready executable change. Marking a pull request ready
therefore repeated executions whose evidence was still valid.

## Decision

Maintainer authorization on 2026-12-24 (issue #310):

**The transition from draft to ready does not, by itself, invalidate
previously qualified evidence.**

- Draft and ready pull requests from this repository to `main` share the same
  adaptive policy: each basic scope (unit, integration, numerical stability)
  with complete, applicable, independently validated evidence is reused; only
  the other scopes are executed.
- Validation is unchanged: signature or hosted provenance, artifact integrity,
  completeness, scientific source and verification identities, reference
  environment and execution contract, all checked by the base-owned verifier.
  Missing, invalid, incompatible or unverifiable evidence means execution.
- Fork pull requests do not reuse evidence.
- The native portability job, applicable infrastructure checks, explicit
  dispatches, certification procedures, regression tests and repository
  protections are unchanged.

## Supersession

This ADR partially supersedes:

- ADR 0060, only where it restricts adaptive scheduling to draft pull requests
  and documentation-only candidates, and requires a fresh basic execution for
  ready pull requests or before integration (*Final verification before
  integration*, *Decision* and *Evidence and trust*). Before integrating, the
  maintainer confirms that each basic scope of the current merge candidate was
  either executed or covered by validated applicable evidence.
- ADR 0063, only its retention of the fresh complete Podman BASIC run on ready
  executable changes.

All other provisions remain in force.

## Consequences

A ready executable change may be integrated without a new Podman execution.
This relies on the cooperative maintainer trust model of ADR 0060, which is not
adversarial verification. The native portability job still runs its own suites
on ready executable changes, because it covers a different environment.

Changing a trusted hosted workflow invalidates the hosted receipts produced by
its previous version, as before.
