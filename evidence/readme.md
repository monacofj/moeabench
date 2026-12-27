<!--
SPDX-FileCopyrightText: 2026 Monaco F. J. <monaco@usp.br>
SPDX-License-Identifier: GPL-3.0-or-later
-->

# Reading MoeaBench's execution evidence

Start here if you want to answer **what was checked, which code or package
was checked, and what the result lets you conclude**. This directory
preserves selected records of completed runs. It is not where tests are
defined, and a passing record does not automatically apply to today's code.

## Which report should I open?

| If you want to know… | Start here | What the record tells you |
| --- | --- | --- |
| Did the ordinary checks pass on a maintainer's machine? | [Local BASIC report](receipts/basic/artifacts/report.md) | `receipts/` records local runs. BASIC combines unit tests, integration tests and numerical stability checks against reviewed references. The signed receipt identifies the run and its files so a verifier can check their integrity and whether they apply to another verification request. The signature does not make the results scientifically valid. |
| Did the ordinary checks pass on the project's hosted runner? | [Hosted BASIC report](hosted/basic/artifacts/report.md) and its [provenance](hosted/basic/provenance.json) | `hosted/` preserves imported reports from the project's automated checks. Provenance identifies the run, the tested source and the downloaded report bundle. This is useful when comparing a local result with a hosted one: first check that they actually tested the same source and scope. An imported report is not a locally signed receipt. |
| What was checked before preparing a release? | [MoeaBench 1.0.0 qualification record](../docs/audits/release-100-qualification.md) | `release/` stores evidence for specific release candidates. The qualification record explains which attempts were used and which package files were checked. Passing these checks is not the same as publishing the release. |

### The 1.0.0 release records

- **Numerical certification:** the [initial attempt](release/1.0.0/certify-numeric/artifacts/report.md)
  and the [later qualification attempt](release/1.0.0/certify-numeric-current/artifacts/report.md)
  record which checks matched the approved numerical references in their
  respective execution environments. Use the later record to review that
  qualification attempt, not as evidence that the current source still
  matches it. `current` in the directory name refers to the qualification
  at the time it was recorded.
- **Performance certification:** the [performance report](release/1.0.0/certify-performance/artifacts/report.md)
  compares selected problem–algorithm combinations with the approved
  historical reference. A result of *noninferior* means the study found
  enough evidence to rule out degradation beyond its declared margin in
  the tested cases. It does not mean that outcomes were identical, or that
  every algorithm or configuration was tested.
- **Examples:** the [per-example results](release/1.0.0/examples/artifacts/examples-results.json)
  show the outcome for each script or notebook checked. Use that file to
  find a particular example; the generic runner report is not the detailed
  example inventory. Successful execution does not establish that every
  output value is correct or that a figure renders correctly in a browser.
- **Distribution:** the [qualification report](release/1.0.0/qualify-release/artifacts/report.md)
  records the checks of the wheel (the installable package) and sdist (the
  source archive). The [distribution results](release/1.0.0/qualify-release/artifacts/results.json)
  identify the checked files by their SHA-256 digests. Compare those digests
  with the files you intend to distribute; the actual packages are not
  stored here.

## How to read a record

1. **Open `artifacts/report.md`** to see the source, overall outcome, and
   what the runner reports about the checks. “BASIC passed” does not imply
   that the examples, scientific checks or package installation were tested.
2. **Check what was actually tested.** Compare the recorded source, scope
   and environment with the ones you care about. For distribution checks,
   compare the package digests. A report for a different run can still help
   diagnose a change, but do not present it as verification of the current
   revision. Reuse requires the applicability checks described in the
   [testing manual](../docs/test.md#63-adaptive-verification-and-evidence-reuse).
3. **Go to the details only when needed.** Use `results.json` to inspect
   individual outcomes and `execution.log` to understand what the runner
   reported. `manifest.json` inventories the files belonging to the run;
   `telemetry.json` records resource usage, which helps diagnose slow runs
   but does not establish correctness.

**A run record and a certificate answer different questions.** A record
shows what happened in one execution. A formal certificate states that
specified requirements were met for particular software, verification
inputs and runtime. The authoritative certificates are in the
[versioned certification registry](../moeabench/certifications/), not in
the exported report folders. To check a claim about the mathematical
validity or coverage of a Pareto reference, start with the
[release acceptance matrix](../docs/audits/release-100-acceptance-matrix.md),
not a passing BASIC or distribution report.

To run checks or export evidence, see the [testing manual](../docs/test.md)
and the [reference runner guide](../tests/runner/README.md). Raw attempts
and intermediate diagnostics are not automatically archived here.