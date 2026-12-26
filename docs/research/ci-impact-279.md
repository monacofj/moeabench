<!--
SPDX-FileCopyrightText: 2026 Monaco F. J. <monaco@usp.br>
SPDX-License-Identifier: GPL-3.0-or-later
-->

# CI impact observation — issue #279

**Status: diagnostic only.** This is not an ADR or a change to required
checks. The inventory below describes `main` at `f918e176`.

## BASIC: list exceptions, not triggers

Ask which changes are known *not* to affect each BASIC scope. Treat changes
without an explicit exception as blockers to hypothetical reuse. An exception
requires a justification tied to the scope's actual inputs, not just a path
prefix. A path ruling out one blocker does not make a receipt valid.

| Change | Unit | Integration | Numeric | Rationale |
| --- | --- | --- | --- | --- |
| Edit the regular, non-executable `CHANGELOG.md` or `docs/test.md` in place | No path blocker | No path blocker | No path blocker | These exact paths describe releases and test procedures. The BASIC command, package build and pytest collection do not consume them. The JOSS check can independently inspect `CHANGELOG.md`. |
| Change a test, helper, fixture, shared configuration, package input or runner input | No exception | No exception | No exception | In particular, `test.py` passes `tests` to pytest for every BASIC scope. Collection and module imports happen before marker selection, so `tests/unit/` is not proof of isolation. |
| Add, remove, rename or change a file's mode/type; change any path without an exception | No exception | No exception | No exception | Review all changed paths. A rename appears as a deletion and an addition so neither side is silently ignored. An unclassifiable diff produces no exemption. |

`README.md` is intentionally not a pilot exception: it is copied by the
Containerfile and is package metadata. This observation is separate from the
accepted PR-wide Markdown trigger exception (#280), which remains unchanged.
An empty tree diff has no path blockers; it is not evidence of an execution.

### Observe an existing PR without changing its checks

From the workspace root, using a checkout of this diagnostic you trust,
compare the exact base commit with the exact candidate commit CI evaluated
(the PR merge candidate when comparing against the adaptive workflow):

```sh
python3 tests/runner/observe_basic_impact.py --root . \
  --base "$BASE_SHA" --candidate "$CANDIDATE_SHA"
python3 tests/runner/check_observe_basic_impact.py
```

To compare with an existing routine CI `routine-plan.json`, add
`--plan "$ROUTINE_PLAN"`. Only use a plan from the same base and candidate:
the plan format does not carry commit provenance. `no_path_blocker` lists
scopes for which all changed paths satisfy the pilot exceptions.
`scheduled_with_no_path_blocker` shows which of those scopes the current
plan still schedules. It does **not** claim those executions could safely be
skipped: evidence may be absent, stale, or unverifiable, or the PR may be
ineligible for reuse. The diagnostic does not read receipts or write to the
plan and is not connected to workflows. Bad refs or an invalid plan return
an error and no exemptions. Review the changed paths and why the current
planner scheduled the scope before proposing any broader rule.

### Historical comparison (2026-12-26)

For [PR #314](https://github.com/monacofj/moeabench/pull/314), the checkout
logs identify base `f918e176` and the exact merge candidates below. The
workflow uploads execution receipts, not `routine-plan.json`; the `execute`
and `reuse` fields were transcribed from the planner's JSON in the job
logs and passed to `--plan`. No planner was rerun to infer past availability.

| Run | Candidate | CI plan in log | Diagnostic, base to candidate |
| --- | --- | --- | --- |
| [51939050802](https://github.com/monacofj/moeabench/actions/runs/51939050802) | `44cad10570790bce7f57ff711d78cb4521c21f15` | Execute unit, integration and numeric | No scope exempt: `REUSE.toml` and `examples/example_20.ipynb` were outside the pilot exceptions. |
| [51941277423](https://github.com/monacofj/moeabench/actions/runs/51941277423) | `7c85579ea95f13790b6c2cd083f5de7909b029b7` | Reuse all three from run 51939050802 | No scope exempt: the same paths plus `AUTHORS.md`. No additional execution was scheduled. |

The two candidate trees differ only in `AUTHORS.md`. Computing both
scientific identities, the reference environment digest and the execution
contract on `git archive` snapshots of base and both candidates yielded
identical values. The result is consistent with the current planner reusing
newly available evidence. The initial run's plan does not establish why no
earlier receipt was selected. Neither run identifies an extra reuse
opportunity that needs a new path exception.

As a control, PR #313's candidate `d00c8b12` changes four Markdown files
only; no adaptive run was listed for its observed head. The pilot did not
exempt the whole diff, which is expected: the Markdown scheduling rule is
separate. Tree-only observations of merged PRs #306, #307, #308, #309 and
#311 yielded no fully exempt scope; their squash trees were compared to
their first parents and were not treated as historical CI plans.

**Implication:** base-to-candidate comparison is useful for reviewing PR
impact, but receipt applicability concerns the **receipt's execution tree
versus the candidate tree**. A path flagged by the pilot is a request for
review, not proof that the existing verifier should reject a receipt.

### Controlled historical case: one comment invalidated all of BASIC

[PR #312](https://github.com/monacofj/moeabench/pull/312) was a temporary
qualification PR for #310, not an ordinary product change. It carried a
signed `basic` receipt for execution at `666ee6243f6addf5220b6229a3159d3ca8e25121`.
The receipt in the first head `637b5e5c` is byte-for-byte identical to the one
in the second run's merge candidate `8dbf6a0c`. The only change between
those two trees was one Python comment in `moeabench/defaults.py`. Comparing
the executed revision directly with the second candidate also shows an
update to the receipt files themselves, separate from the Python change.

Using `git archive` snapshots and the unchanged `routine_ci.signed`
verifier, with historical base `9922b22f` for trust and contract checks:

- The receipt passed full validation against `637b5e5c`. The bound
  scientific identities also matched its recorded execution tree.
- Against `8dbf6a0c` the same receipt was rejected with `Changed scientific
  inputs`. The source digest changed; the verification digest, reference
  environment and execution contract did not. A comparison of the parsed
  Python AST for this file found no change; this is corroboration for the
  reviewed comment, not a general equivalence check.
- [Run 51788274572](https://github.com/monacofj/moeabench/actions/runs/51788274572)
  published a new `routine-executed` BASIC receipt for `8dbf6a0c`, reporting
  792 unit, 16 integration and 41 numeric tests passed. The Execute step took
  103 seconds in that run; this is a single observation, not a savings estimate.
  [Run 51788051732](https://github.com/monacofj/moeabench/actions/runs/51788051732)
  published no execution artifact. Its detailed planner log was not
  recovered, so the historical plan was not reconstructed from that absence.

This confirms the cost mechanism, but **does not establish a safe per-scope
path exception**: a different edit to the same Python module could affect all
three groups. Keep the pilot advisory. To justify an exception, look for an
ordinary change to an input whose isolation can be demonstrated, including
pytest collection, and compare against the receipt's recorded execution
tree. Don't add a source normalization rule or change the verifier based on
this controlled example.

### Ordinary PR: figure generation changed a verification digest, but no reusable prior receipt was demonstrated

[PR #308](https://github.com/monacofj/moeabench/pull/308), from base
`613ae419` to tested merge candidate `4fb14b3e87bde3bfb5fef744e99b3b7be6f18ada`,
updated the User Guide, eight illustrations and `scripts/generate_userguide.py`.
The script change named two experiments in the generated figures. Its only
direct invocation found in the tree was the explicit `make userguide` target;
none was found in the package, verification suites, BASIC runner or CI
workflows. Between base and candidate, the source digest, reference
environment and execution contract matched; the verification digest did not.
Of the changed paths, only the script was in the scientific identity inputs.

On archives of both trees, local `pytest --collect-only -q -m <BASIC selector> tests`
produced identical ordered node IDs for unit (792), integration (16) and
numeric (41). This confirms collection equivalence in the local environment,
not test outcome equivalence or proof of isolation for arbitrary future edits.
The workflow actually ran all three: the artifact of
[run 51686338943](https://github.com/monacofj/moeabench/actions/runs/51686338943)
contains a complete BASIC receipt for that exact merge candidate. The
Execute step took 95 seconds; that is observed execution time, **not** time
that an exception would have saved.

The preceding successful adaptive run,
[51685546924](https://github.com/monacofj/moeabench/actions/runs/51685546924),
had a complete BASIC receipt for `27af2aecea8e403f560a449cd94469bf27fd2664`.
Both hosted receipt records passed the unchanged `routine_ci.record` on
their respective execution trees and their workflow bytes matched the PR
base's. However, the earlier receipt also predated the native MOEA bounds
and attainment rendering changes. Its source digest differed even from
the #308 base, so exempting the guide script would not make that receipt
applicable. The other recent successful adaptive runs from December 24
before #308 also tested trees missing at least one of those production
changes. No otherwise applicable prior receipt was demonstrated. Also,
this run predated the ready-PR reuse policy shipped in #311.

This is a concrete candidate for future dependency review, not evidence
of a missed reuse opportunity and not a reason to exempt `scripts/**`:
tests directly import independent audit and certification helpers there.
Leave BASIC unchanged until there is evidence for an exception and the
required approval. The Podman trigger inventory can advance independently
of this result.

## Additional checks are independent of BASIC outcomes

| Check on `main` | Current trigger and overlap | What to preserve or investigate |
| --- | --- | --- |
| Adaptive BASIC (`reference-adaptive.yml`) | PR events; plan unit, integration and numeric separately. Same-repository draft and ready candidates can reuse independently validated receipts; forks cannot. | Keep the current verifier and evidence requirements. |
| Native portability (`unit-contract-tests.yml`) | Ready executable PRs and dispatch; repeats unit and integration, with numeric smoke in Python 3.12. The pinned native numeric diagnostic is dispatch-only. | Preserve the distinct environment. |
| Dependency behavior and worker policy | `dependency-behavior-verification-63.yml` and `reference-worker-policy.yml` have path triggers and dispatch. Dependency behavior exercises sensitive pymoo behavior also covered in part by routine suites. Worker policy checks allocation, advisory behavior and script syntax. | Preserve focused coverage for actual contract inputs. Identify shared checks before proposing changes. |
| Podman host checks (`podman-reference-candidate.yml`) | The workflow triggers on `tests/runner/**`, `Makefile`, `pyproject.toml`, or its own workflow, excluding Markdown-only PRs; also dispatchable. It checks Podman availability, shell syntax, host evidence contracts and operational reports. Some evidence and syntax concerns overlap with focused or adaptive checks. | Consider separate triggers for host checks and container execution; preserve what each check proves. |
| Podman full qualification and checkpoint recovery | In the same job, `make test` runs the whole BASIC suite and validates the live signed receipt. The scheduler pilot independently tests checkpoint reuse and recovery. Neither step has the benchmark's narrower condition. | Keep end-to-end coverage for changes affecting receipt production/validation or container execution, and recovery coverage for changes affecting checkpoints. Do not infer applicability from BASIC passing or failing. |
| Paired benchmark and lock collection | In the Podman job, a second filter selects `pyproject.toml`, the Containerfile, lock files, `benchmark_pair.py`, or `collect-lock.sh`; dispatch and classification failure default to running it. On `main` the benchmark consumes the image ID from the BASIC run. | Inventory benchmark and lock inputs separately before splitting triggers. For example, `benchmark_workload.py` is consumed but absent from the current inner filter. The preparation described below removes the image dependency without changing when the workflow runs. The separate scaling benchmark is dispatch-only. |
| DTLZ5/6 and editorial checks | DTLZ5/6 complete-front, scalar-adaptive, constructive-M4 and archive-replay workflows have their own path triggers. Complete-front also runs the unit suite; archive replay and independent oracles have a different purpose. The JOSS manuscript workflow is separate. | Review repeated unit execution separately from the focused scientific evidence. Do not treat it as certification or remove it here. |
| Scientific certification | Explicit procedure, not an automatic consequence of path classification or of a BASIC verdict. | Keep source-bound certification and scientific review unchanged. |

For special checks, a path with unclear impact should prompt review before
merge, not silent approval or automatic execution of every expensive check.

### Podman: separate the inputs before changing triggers

| Stage | Direct and shared inputs to account for | What it establishes |
| --- | --- | --- |
| Host-only checks | `qualify.sh`, its `check_*.py` scripts and their imports; all runner shell files are syntax-checked. `check_official_reports.py` also reads the versioned operational reports. | Host behavior and report contracts; not a container execution. |
| Signed BASIC qualification | `make test`, `run.sh`, `inside.sh`, pinned image and its runtime inputs; receipt emission, snapshot, report and verification (`attestation.py`, `reference_receipt.py`, `check_live_receipt.py`, `adaptive.py`, and `scripts/source_identity.py`). | Actual execution plus end-to-end receipt acceptance and fallback. The adaptive BASIC workflow is not a substitute for the disposable-key signature check. |
| Checkpoint pilot | `make test-scheduler`, common image/runtime, `schedule.py`, `worker_budget.py`, `memory_guard.py` and reporting/snapshot code. Its container preflight includes numeric BASIC. | Actual resume and incomplete-checkpoint recovery. Some numeric coverage overlaps with signed BASIC, but the workflow exercises different runner behavior. |
| Paired benchmark | `benchmark_pair.py`, `benchmark_workload.py`, the hashed lock and Python version on the native side; `run.sh build`, `Containerfile`, `pyproject.toml`, `README.md`, the hashed lock and the archived build context on the container side. | A native/Podman overhead experiment, not runner qualification or certification. |
| Lock collection | `collect-lock.sh`, `requirements.lock`, the base image used by the script and the wheel index. It does not consume the paired benchmark output or the BASIC receipt. | Candidate lock material for review, not adoption of a new environment. |

The preparatory workflow change uses the existing `bash tests/runner/run.sh
build` mode in a fresh state directory to obtain one immutable image ID.
It no longer searches for a `basic-*` run to get that ID. `run.sh build`
uses the same committed snapshot and default image target as `make test`
and exits before executing tests. The benchmark keeps its dependency checks,
warm-up, ten paired runs and artifacts. The job still runs its existing steps
in order; this change does **not** make the benchmark run after an earlier
failure.
When both builds are needed, the second build can use Podman's layer cache;
no hosted cost comparison has been made.

The inner filter now produces two decisions. Edits to the paired workload,
benchmark driver, hashed lock or build command trigger the benchmark; edits
to the lock collector or plain requirements file trigger lock collection.
The Containerfile is intentionally shared: an image recipe change merits both
an overhead check and a fresh candidate lock for review. Changes to the
workflow or classifier exercise both paths. Manual dispatch and an unavailable
diff retain the previous behavior of requesting both. A usable diff includes
both sides of a rename; other non-Markdown runner paths without a rule for
these two stages are printed for review.

**Live qualification is omitted only for isolated, in-place edits** to
`benchmark_pair.py`, `benchmark_workload.py`, `collect-lock.sh` or
`requirements.lock`, with the regular file type and Git mode unchanged.
Those four inputs are consumed by the paired measurement or candidate lock
collection, not by the signed BASIC check or checkpoint pilot. For example,
a change only to `benchmark_workload.py` runs the host checks and benchmark,
not full BASIC or checkpoint recovery. A mixed change, a new or deleted
file, a rename, a mode/type change, manual dispatch, or an unavailable diff
retains live qualification. The hashed lock and all shared runtime inputs
remain covered. This is deliberately a narrow first reduction, not a claim
that every other runner change requires both live checks. Host checks and
dedicated trigger-policy tests still run whenever this workflow starts.

The outer PR filter is unchanged, including the Markdown-only exception.
`README.md` and root build-context metadata affect the benchmark decision
when the workflow has already been triggered by an applicable path; they do
not independently start it. Review this outer-filter coverage separately
before narrowing host or full qualification. Run the dedicated policy tests
with `python3 tests/runner/check_podman_optional_checks.py`.

The adaptive BASIC and native portability workflows are not changed. In
particular, skipping runner qualification here does not make a BASIC receipt
reusable or cancel an otherwise applicable BASIC run.

## BASIC follow-up: collection itself is a shared input

Read-only observation on `main` at `05fb54e1` (2026-12-26; local Python
3.14.4, pytest 9.1.1). The current `test.py` passes the entire `tests/`
tree to pytest for each BASIC batch. Python imports the collected modules
before pytest applies the batch's marker filter. Both
`test_stability_basic.py` and `test_stability_metrics.py` read reference
data during import. A Python `open` audit hook observed all four of these
files being opened during collection for **each** BASIC batch:

- `tests/conventional_metric_reference_v1.json`
- `tests/stability_gt_geometry_reference.json`
- `tests/stability_reference_fronts.json`
- `tests/stability_reference_gt.json`

An isolated test assertion is therefore not enough to show that its inputs
are isolated. For example, a missing or unreadable numerical reference can
prevent unit collection even though the unit batch selects no numerical
stability tests. This was established by tracing reads; no fixture was
modified, removed, or regenerated.

### Local comparison, not a change of execution contract

Run `python -m pytest --collect-only -q -m '<marker>' tests` once per row,
then repeat with the paths below in the order shown. Compare the complete
ordered node ID lists, not just counts. An optional Python
`sys.addaudithook` for `open` can repeat the four-file observation.

| Scope | Current marker expression | Directed paths in order | Same ordered node IDs | References opened with directed paths |
| --- | --- | --- | --- | --- |
| Unit | `scope_unit` | `tests/test_light_tier.py tests/unit` | Yes, 792 | None of the four |
| Integration | `scope_integration and (level_smoke or level_basic)` | `tests/integration` | Yes, 16 | None of the four |
| Numeric | `scope_stability and (level_smoke or level_basic)` | `tests/test_stability_basic.py tests/test_stability_metrics.py tests/test_stability_smoke.py` | Yes, 41 | All four |

Reversing the two unit paths kept the set of 792 IDs but changed their
order. The current receipt inventory digest sorts IDs, so digest equality
alone would not catch that difference.

### Full execution and coverage check in the reference image

Repeated on a disposable `git archive 05fb54e1` snapshot, using the default
Podman reference image built from the same pinned Containerfile and lock
(`sha256:9e5ee82ea6b7893e35d4fee0a6f3824c9b00fc3c054acb9551ba49e02980d32f`,
Python 3.14.4, pytest 9.2.0). The editable install, package version checks,
and numerical runtime preflight passed. For each row above, ran pytest
without `--collect-only`, once on `tests` and once on the directed paths.
An observer compared ordered IDs and each setup/call/teardown result;
the existing `reference_receipt` plugin emitted unsigned pytest records
in separate temporary directories. All **849 tests passed in each mode**,
with identical ordered selections, phase outcomes, and complete pytest
records per scope. No receipt was signed, exported, or used for re-scheduling.

| Scope | Full executions | Four watched numerical references in the directed execution |
| --- | --- | --- |
| Unit | 792/792 in each mode | All four, during test execution rather than collection |
| Integration | 16/16 in each mode | None observed |
| Numeric | 41/41 in each mode | All four |

A second directed unit run attributed the reads to tests in
`test_certification_lifecycle.py`, `test_performance_numeric_prerequisite.py`,
and `test_stability_separation_contract.py`. They exercise certification
contracts that hash the fixtures. Thus **directed collection alone would
not make these references exclusive to the numeric scope**. No observed
read in one integration run is not a proof of general independence.

The coverage probe then added one inert test at a time, only in the
disposable snapshot. A new file under `tests/unit/` was included in both
collections (793 unit tests, same order). The same test at the root of
`tests/` caused the existing broad collection to fail with
`Unclassified test scope` (exit 3), while directed unit collection silently
succeeded with 792 tests. The comparison rejected that case by requiring
both successful collection and ordered inventory equality. **The guard was
the comparison, not the directed command.** Both synthetic files were
removed; no existing fixture or test was changed.

**Recommendation for #279:** keep BASIC receipt validation unchanged.
The experiment establishes equivalence for this snapshot, but a static
path list alone would lose the existing unclassified-test check. A broad
collection guard restores it but imports the shared inputs again. The
candidate numerical fixtures are not exclusive even when unit collection
is directed. Pursue a production change only with a guard that preserves
coverage, a separately demonstrated dependency boundary, and evidence of
worthwhile savings. No such exception is justified by this experiment.

## Authorization boundary

ADR 0060 (*Evidence and trust*) binds routine receipts to both scientific
digests and other evidence checks; ADR 0064 keeps that validation while
unifying draft and ready reuse. ADR 0063 preserves native portability and
applicable focused and infrastructure checks. ADRs 0050 and 0056 govern
scientific provenance and certification separately. Using per-scope
exceptions to accept receipts despite a global identity mismatch would need
explicit maintainer approval and a recorded partial supersession. This
pilot makes no such change and modifies no existing tests, baselines,
fixtures, certificates or trust rules. The workflow changes cover the
benchmark image source and selection of Podman stages; the live protocols
and artifact checks themselves are unchanged.
