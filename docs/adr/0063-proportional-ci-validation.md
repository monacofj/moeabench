# ADR 0063 — Proportional CI validation

Status: Accepted
Date: 2026-12-08

## Decision

Maintainer authorization on 2026-12-08 partially supersedes ADR 0060 only where it requires every conventional native regression workflow on every ready PR. Retain the fresh complete Podman BASIC run on ready executable changes, adaptive receipt rules, independent trust, runtime preflight and scientific gates unchanged. Keep one native Python 3.12 portability job with the union of distinct native checks. Duplicate pinned native numerical runs remain explicitly dispatchable for diagnostic qualification, rather than mandatory on every PR. Preserve focused dependency checks when their actual inputs change, and retain explicit dispatch. Cancel superseded ordinary PR jobs, not explicit certification runs. Infrastructure changes still qualify applicable contracts; the full paired performance benchmark and lock collection run on explicit dispatch or changes to image/build inputs that affect their validity. No test assertions, fixtures, certification acceptance or immutable evidence change. Preserve existing historical records.

## Acceptance

Use the current final BASIC and native portability results and applicable infrastructure checks; compare measured critical-path and runner-time costs with PR #255. No unrestricted optimization cycle.
