# ADR 0060: Distributed reference verification

> **Current transport (2026-12-07):** local execution does not publish to GitHub or create evidence branches. Run `make test-publish RUN=<attempt-directory>` to export a valid signed ordinary receipt into `evidence/receipts/<scope>/`, then review and commit it normally. `PUBLISH=1` opts into local export after successful signing; the default is `PUBLISH=0`. Certification and research outputs remain in the attempt directory until reviewed and incorporated into their ordinary project locations. Historical remote-publication descriptions below are superseded; no old evidence is deleted by this change.


## Status

Accepted — original decision 2026-12-04 (issue #216, PR #217); revised
by maintainer authorization on 2026-12-05 to simplify deployment.
The dedicated protected-gate architecture is superseded;
its implementation and qualification evidence remain in Git history,
issue #216 and closed PR #218.

## Overview: how testing works in practice

The guiding principle is to **test frequently, certify when necessary, and
avoid repeating computations for which valid evidence already exists.**
GitHub Actions coordinates routine verification. Developers can use their
own computers for the same reference tests and, preferentially, for
expensive scientific certification.

### Everyday development: adaptive CI

Keep a pull request to main in draft while developing. Opening or updating
it triggers the routine CI workflow. For each basic scope — unit,
integration and numerical stability — CI looks for a complete, successful
and applicable execution receipt, either from an earlier hosted reference
run or from a trusted signed local run.

CI checks the scientific source and verification identities, reference
environment, execution contract, provenance, completeness and artifact
integrity. A documentation-only commit can preserve these identities;
changing scientific code or test inputs generally invalidates the old
receipts. A matching commit hash alone is not sufficient proof.

For example, suppose the developer has already executed the unit and
integration scopes for the applicable content:

| Basic scope | Evidence found | CI action |
|---|---|---|
| Unit | Valid | Reuse |
| Integration | Valid | Reuse |
| Numerical stability | Missing or invalid | Execute |

If all three scopes are covered, none needs recomputation. If no valid
evidence exists, CI executes the complete basic suite. Unavailable,
incomplete, failed, invalid or untrusted evidence cannot justify skipping.
Reuse applies to same-repository draft PRs to main and strictly documentation-only
ready PRs; fork PRs run the full basic suite. Existing focused checks and infrastructure checks can also
run according to their own triggers.

```text
Open or update draft PR to main
               |
               v
  Find and validate evidence per basic scope
               |
        +------+------+
        |             |
      valid      missing/invalid
        |             |
      reuse         execute
        |             |
        +------+------+
               v
 Basic results and scientific review signals
```

### Explicit tests: choose where to run them

The local and explicitly requested hosted reference executors use rootless
Podman on Linux/x86_64, a digest-pinned base, hash-pinned dependencies and
effective numerical runtime checks. They run the same committed source
and test contracts. This controls the reference environment without
claiming universal equivalence across CPUs.

An explicit command executes the entire requested scope, regardless of
existing evidence. The Make targets without a `-ci` suffix execute on
the local computer; those with `-ci` dispatch GitHub Actions.

| Operation | Local computer | GitHub Actions |
|---|---|---|
| Complete basic suite | `make test` | `make test-ci` |
| Unit tests | `make test-unit` | `make test-unit-ci` |
| Integration (basic) | `make test-integration` | `make test-integration-ci` |
| Numerical stability (basic) | `make test-numeric` | `make test-numeric-ci` |
| Numerical certification | `make certify-numeric` | `make certify-numeric-ci` |
| Performance certification | `make certify-performance NUMERIC_RUN=<artifact-dir>` | `make certify-performance-ci NUMERIC_CI_RUN=<run-id>` |
| Scheduled GT audit | `make certify-gt` | `make certify-gt-ci` |

Run the commands from the repository root in a clean, committed checkout.
Push the exact revision before publishing results or dispatching a hosted
execution. Local tests publish bounded evidence to GitHub by default
using repository write access. The Makefile uses the existing
`~/.ssh/moeabench-attestation` signing key when present;
`ATTESTATION_KEY` overrides that path. Only trusted signed local basic
receipts can be reused automatically; unsigned results remain available
for review. Hosted runs upload artifacts, currently retained for 90 days.
For a local-only execution, set `PUBLISH=0`. If publication fails, retry
with `make test-publish RUN=<attempt-directory>` without recomputing.

Performance certification requires applicable successful numerical
certification evidence from a separate run. The scheduled GT target
currently covers the DTLZ5/6 dimensional audit (M=10, 20, 40), provided
its scientific implementation is available on the selected branch.
It is not a general certification of all GTs. Independent tasks can run
in parallel using `JOBS`; interrupted GT audits can resume with
`make certify-gt RUN=<run-directory> JOBS=4`, using the same revision
and original image. See [the reference runner manual](../../tests/runner/README.md)
for setup and publication details.

### Scientific review: certify selectively

Basic regression tests and scientific certification serve different
purposes. Passing the unit, integration and numerical stability suites
provides routine evidence; it does not itself establish a new scientific
certificate. Certification establishes more specific claims under ADRs
0050, 0056 and 0059 and can require expensive computations.

CI reports failures and changes in scientific source, verification
content, the reference environment or the certification archive. These
are signals for review, not automatic recertification orders. The
current signal is conservative: it does not automatically distinguish
a harmless change to presentation from a change to a solver or GT
generator. The maintainer assesses the impact and determines which
scientific evidence, if any, needs renewal.

| Example | Next action |
|---|---|
| Documentation-only edit | No new scientific trigger if relevant identities remain unchanged. |
| Numerical regression | Investigate the cause and preserve frozen references. |
| Change to a MOEA operator | Assess numerical and performance evidence; certify affected scopes if required. |
| Change to a GT generator | Assess GT, numerical and other affected scientific claims. |
| Prior certification remains applicable | Do not repeat the certification. |

A failed basic test may require a bug fix rather than a new certification.
Conversely, a material change may invalidate a certificate even if every
basic test passes. The absence of a new alert does not clear an existing
scientific obligation. The exact content binding and other acceptance
requirements of the scientific ADRs remain mandatory.

When certification is required, the maintainer explicitly selects its
scope, preferably executes it locally, and reviews the published evidence.
Remote execution remains available on request. Neither a successful
numerical certificate nor a numerical failure automatically launches
performance certification, GT calibration or baseline renewal. Historical
long-running research and calibration workflows are also explicitly
requested.

```text
Basic results and scientific review signals
                   |
                   v
         Review changes and evidence
                   |
          +--------+--------+
          |                 |
 No new certificate    New certificate
      required             required
          |                 |
          |         Explicit execution
          |         (preferably local)
          |                 |
          |         Publish and review
          |                 |
          +--------+--------+
                   v
           Continue development
```

### Final verification before integration

When development is finished, mark the PR ready for review. CI runs a
fresh complete basic suite in Podman, irrespective of previous receipts,
plus the preserved conventional native regression workflows, except for
strictly documentation-only same-repository candidates. Those candidates
reuse independently validated applicable receipts and execute missing
basic scopes; conventional native jobs are omitted. Subsequent updates
are reclassified from the exact merge-candidate tree. Return the PR to draft to
resume adaptive development.

Before merging, the maintainer confirms that the checks apply to the
current merge candidate and reviews the applicable scientific evidence.
A new certification is required only when the applicable scientific
requirements demand it; merging does not automatically launch expensive
studies. Unresolved mandatory evidence blocks maintainer approval.
Conventional branch protection is preferred; until configured, the
maintainer applies these checks explicitly.

| Mode | Execution location | Reuses basic evidence? |
|---|---|---|
| Routine draft PR CI | GitHub | Yes, when valid |
| Explicit local execution | Developer's computer | No |
| Explicit hosted execution | GitHub | No |
| Final ready-for-review checks (executable changes) | GitHub | No |
| Final ready-for-review checks (documentation only) | GitHub | Yes, when valid |
| Scientific certification | Local preferred; remote on request | Prior certificates reviewed for applicability |

In a typical session, the developer commits a change, CI reuses or
executes the basic scopes, and the results are reviewed. If an expensive
scientific study is genuinely needed, the developer requests it explicitly,
publishes and reviews its evidence, then continues development. Final
applicable final CI checks and scientific review precede integration.

The following decision and evidence requirements specify the normative details. See also [the testing tutorial](../test.md).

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
Podman and the existing conventional native regression workflows, except
for strictly documentation-only same-repository candidates. For that
exception, compare the exact base and merge-candidate trees using the
base-owned classifier. Only regular non-executable Markdown files in
explicit documentation locations (root README/CHANGELOG and docs/) qualify.
Unknown classification, missing classifier, other paths, executable modes,
symlinks, fork PRs and explicit test dispatches do not qualify. Reuse requires
complete applicable independently verified ordinary receipts, with execution
of missing scopes. The native regression jobs may be omitted only for this
strict documentation exception. The
native checks retain their assertions and explicit dispatch; they do not
repeat automatically on draft PRs to main. No required check is retired
before qualification. Other branch targets retain their original policy. Use conventional GitHub checks and branch
protection rather than a dedicated GitHub App, privileged
pull_request_target workflow, custom status issuer or per-identity
administrative approval registry. Before integrating a candidate,
the maintainer must confirm a fresh complete basic CI execution
for the current merge candidate (or validated applicable receipts plus
execution of missing scopes for the strict documentation exception) and review all applicable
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
No ordinary result substitutes for fresh final CI outside the strict
documentation-only exception or promotes a certificate. Kernel and CPU variation remain possible.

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


## Addendum — explicit scientific conformity scope (2026-12-06)

Routine BASIC retains UNIT, INTEGRATION and numerical STABILITY. An additive
SCIENTIFIC scope physically separates independent mathematical/geometry
oracles, certificate replay and scientific conformity checks from ordinary
software contracts. Execute it explicitly with `python test.py --scientific`,
`make test-scientific` (local reference executor), or `make test-scientific-ci`
(explicit hosted reference executor). It is not an ordinary receipt scope or
an automatic PR workflow. A successful run is verification evidence, not a
new scientific certificate. The existing certification procedures, proof
obligations, baselines, tolerances, and acceptance criteria are unchanged.

Historical exploratory experiments remain reproducible under
`docs/research/replay/` with their independent audit scripts and reports.
Their archived assertions are excluded from ordinary collection and do not
become acceptance gates merely because pytest was used to reproduce them.
Mixed modules must be separated physically; preserve original test bodies,
parameterizations and fixtures. Keep routine software contracts in UNIT,
including fail-closed validation, API semantics, determinism, and adherence
to established model equations. Changes affecting a scientific claim require
review of the applicable evidence and explicit verification as needed.
Relocation changes the verification identity: never reuse incompatible
ordinary receipts or infer new scientific certification from classification.


## On-demand example validation

`make test-examples` (local Podman) and `make test-examples-ci`
(explicit workflow dispatch) validate the distributed example scripts and
notebook code cells against the exact committed candidate. This optional
smoke scope is outside BASIC, SCIENTIFIC, certification and ordinary receipt
reuse; no automatic PR, push, or merge event runs examples. The documentation
examples remain excluded from every other test scope. Each example runs in
its own private working directory and process, sharing candidate source. Notebook code cells run in
IPython in order, using a separate examples image with nbformat, without a Jupyter
frontend or browser-rendering verification. The exact upstream installation
bootstrap is skipped to avoid replacing the candidate under test. Failures
and per-file timeouts fail the scope, with individual logs retained in
`evidence/examples/` and a bounded structured verdict summary published
through the ordinary operational evidence transport. Original examples,
frozen references and certification inputs are not modified.


## Addendum — dynamic memory protection (2026-12-07)

Maintainer-authorized revision: JOBS remains the CPU concurrency ceiling.
MEM_FLOOR defaults to 2G (GiB); zero disables dynamic protection. Independent
runner tasks (examples and scheduled audits) admit work only above the floor
of host MemAvailable and visible cgroup headroom, with staggered launches.
Running tasks may finish; admission resumes when headroom recovers. This
supersedes the earlier policy of host-memory observation only, without adding
a fixed host allocation per worker. The existing explicit cgroup worker
budget is retained. All reference container executions, including performance
certification, have an emergency supervisor: sustained headroom below half
the floor for one second aborts the execution process group, with exit 75.
This is best-effort protection, not a hard guarantee against OOM or external
allocations. Completed checkpoints remain intact; an aborted execution cannot
issue a successful receipt or certificate. Performance certification retains
its existing fixed pool and is protected by the emergency supervisor, not
by dynamic admission. Scientific claims and test assertions are unchanged.


## Addendum — in-tree execution receipts (2026-12-07)

Maintainer-authorized revision: supersede per-attempt Git evidence refs and automatic remote publication. Local execution retains immutable attempt directories in the existing local state directory; it requires no GitHub authentication. An explicit export copies a complete signed ordinary receipt into the development checkout under `evidence/receipts/<scope>/`, using a bounded slot for each of basic, unit, integration and numeric. The developer reviews and commits these files with the ordinary development changes. No automatic commit, push, issue comment or evidence branch is created. CI reads candidate-tree receipts as untrusted data and applies the existing base-owned signature, content identity, environment, execution contract, inventory and completeness checks. Missing, stale or invalid receipts cause execution. Hosted receipt reuse and fresh final verification remain unchanged. Receipt paths are outside the existing scientific identity; they must not become executable inputs or change the strict documentation-only classifier.

Accepted certification files and scientifically relevant research results belong in the ordinary versioned project directories, subject to the existing independent acceptance criteria. Routine attempts and raw logs remain local or hosted artifacts; they are not permanent certification records. No new external storage service is required. Historical evidence refs must be inventoried, archived and verified before removal; do not delete the original refs until migration and live qualification are complete. Existing scientific ADRs, regression assertions, baselines and certificate acceptance are unchanged. The new transport requires qualification before reliance; until the base verifier supports in-tree receipts, CI may execute all missing scopes.


## Amendment — official operational reports (2026-12-08)

Maintainer-authorized exception to local-only routine attempt retention: the latest reviewed official operational evidence per origin and ordinary scope is versioned. Local signed evidence uses the existing `evidence/receipts/<scope>/` slots; hosted evidence uses `evidence/hosted/<scope>/`. Each contains the original `artifacts/report.md`, `results.json`, `execution.log`, manifest and associated receipt metadata. Hosted import preserves the original workflow run and artifact identity; it does not create a maintainer signature or qualify the hosted copy for adaptive receipt reuse. Replace the slot on explicit review; Git history retains previous versions. No automatic commits, pushes or evidence branches. Raw logs and intermediate attempts remain outside Git. Existing immutable scientific certification records and all acceptance and reuse rules remain unchanged. This amendment supersedes only the exclusion of official filtered operational reports from permanent versioning.

## Local numeric evidence locator — 2026-12-15 (#288)

The local performance certification command can omit NUMERIC_RUN, using the
latest successfully completed local numerical certification recorded by the
runner under its existing state root. Explicit NUMERIC_RUN remains supported.
ADR 0056 specifies the locator and fail-closed behavior. Hosted NUMERIC_CI_RUN
remains explicit. No changes to scheduling, signed receipts or evidence export.

## Amendment — suppress automated CI for Markdown-only pull requests (2026-12-09)

Maintainer-authorized exception: an automated pull-request workflow must not
start when the complete pull-request diff consists exclusively of Markdown
files with the `.md` extension, regardless of their directory. Apply
`paths-ignore: ['**.md']` to broad pull-request triggers and a final negative
`!**.md` pattern to positive path allowlists that could otherwise include
Markdown. If a pull request contains any non-Markdown change, the applicable
workflows retain their normal triggers. This exception applies to automatic
pull-request events only; explicit `workflow_dispatch`, explicitly requested
certification events, scheduled workflows and other non-pull-request events
remain available.

This is a scheduling exception, not a relaxation of verification or scientific
acceptance requirements. A Markdown-only change does not alter source or
verification identities merely by virtue of changing documentation. Before
merging such a candidate, the maintainer must still confirm that applicable
basic evidence remains valid for the unchanged executable inputs. If evidence
is missing, stale or inapplicable, the missing scope must be requested
explicitly. Scientific review obligations and certification applicability
remain governed by the relevant scientific ADRs.
