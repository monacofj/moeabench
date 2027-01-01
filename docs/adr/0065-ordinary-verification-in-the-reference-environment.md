<!--
SPDX-FileCopyrightText: 2026 Monaco F. J. <monaco@usp.br>
SPDX-License-Identifier: GPL-3.0-or-later
-->

# ADR 0065 — Ordinary verification in the reference environment

## Status

Accepted — 2026-12-29, with explicit maintainer approval for issue #339.

## Decision

- The pinned Podman executor is the sole mandatory environment for **ordinary developer software verification** on `main`, locally and in CI. BASIC and its independently executable scopes remain unit, integration and numerical stability. The unit scope (including full BASIC) also runs source/test/script compilation and the independent standard-library geometry check of the frozen conventional metric references. Either check failing fails the scope; neither changes a frozen value. The existing execution-contract identity binds this change, so old receipts cannot stand in for this coverage.
- Native portability and the focused native dependency-behavior workflow remain explicitly dispatchable diagnostics. Failures remain failures against their tested references; diagnostic output is neither an official receipt nor certification. Existing dependency behavior assertions remain covered by the ordinary unit and numerical scopes. This decision neither changes supported dependencies nor adopts a new reference image.
- The base-owned classifier may omit ordinary reference execution for a same-repository candidate whose exact tree diff contains only allowed documentation or regular non-executable JOSS manuscript text and bibliography. The exception does not cover entire directories, Makefiles, workflows, packaging/licensing configuration, forks, or unclassifiable diffs. Mixed changes retain normal verification. Editorial compilation and applicable infrastructure validation remain independent. A skipped execution is not new evidence; confirm applicable evidence before integration and request missing scopes explicitly.
- Preserve per-scope receipt reuse, independent validation and execution on missing or invalid evidence under ADR 0064. Explicit scientific conformity, release certification, focused research and infrastructure contracts remain separate. This decision neither authorizes baseline or certificate changes nor changes repository protections.

## Supersession

This partially supersedes ADR 0060 (*Final verification before integration* and *Decision*) and ADR 0063 (*Decision*) where they require mandatory native regression/portability, and ADR 0064 (*Decision*, *Supersession* and *Consequences*) where it preserves that requirement. It adds the narrow editorial exception above without expanding ADR 0060's Markdown-only trigger suppression. Focused native dependency checks move to explicit dispatch; all other applicable provisions remain in force.

## Workflow boundaries

| Workflow family | Role after this decision |
| --- | --- |
| `reference-adaptive`, `reference-execution` | Ordinary reference execution and explicit reference scopes; hosted ordinary scopes use the same Make targets as local execution. |
| `unit-contract-tests`, `dependency-behavior-verification-63`, `stability-separation` | Native diagnostics on demand. The #63 battery's three selected tests also belong to the regular unit and numerical scopes. |
| `podman-reference-candidate`, `reference-worker-policy`, `reference-scaling-benchmark`, `performance-worker-equivalence` | Operational validation and executor qualification, not ordinary portability. |
| `joss-manuscript`, `joss-cleanup` | Editorial compilation and its maintenance. |
| `release-100-*-certification`, `environment-verification` | Explicit release certification and environment qualification, not ordinary success criteria. |
| Focused DTLZ/GT audits and artifact replay, historical hotfix workflows | Independent scientific, evidence-replay or historical contracts. Their triggers and acceptance criteria are unchanged. |