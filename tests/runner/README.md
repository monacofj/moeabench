# Podman reference testing (issue #216)

> **Current transport (2026-12-07):** local execution does not publish to GitHub or create evidence branches. Run `make test-publish RUN=<attempt-directory>` to export a valid signed ordinary receipt into `evidence/receipts/<scope>/`, then review and commit it normally. `PUBLISH=1` opts into local export after successful signing; the default is `PUBLISH=0`. Certification and research outputs remain in the attempt directory until reviewed and incorporated into their ordinary project locations. Historical remote-publication descriptions below are superseded; no old evidence is deleted by this change.


## Official versioned operational evidence — 2026-12-08 (#244)

Under the authorized amendment to ADR 0060, maintain one reviewed slot per origin and ordinary scope (`basic`, `unit`, `integration`, `numeric`):

| Origin | Canonical path | Update |
| --- | --- | --- |
| Local signed | `evidence/receipts/<scope>/artifacts/` | `make test-publish RUN=<attempt-directory>`, or `PUBLISH=1` on a successful signed execution |
| GitHub Actions | `evidence/hosted/<scope>/artifacts/` | `python3 tests/runner/import_hosted_report.py --run <successful-run-id> --scope <scope>` (authenticated gh) |

Each slot contains the original `report.md`, `results.json`, `execution.log` and manifest, with the receipt metadata one directory above. Hosted import checks the successful same-repository run, archive digest, selected scope, artifact manifest and provenance; it replaces the reviewed slot only after verification. The hosted `provenance.json` identifies the actual tested commit (which may be a PR merge candidate), run and artifact. The import does not sign the hosted result or make the Git copy an adaptive-reuse input. Both update paths require ordinary review and Git commit; no automatic publication, remote branches or additional test run.

The first official local slot preserves the original signed receipt from [PR #241](https://github.com/monacofj/moeabench/pull/241), tested source `7dbcdfc298329fb577af774165cea63dc2318f02`, 791/791 BASIC, previously independently reused by [run 47944682089](https://github.com/monacofj/moeabench/actions/runs/47944682089). It remains a historical operational record; current reuse still requires exact applicable identities and trust. The first official hosted slot preserves [run 48094761866](https://github.com/monacofj/moeabench/actions/runs/48094761866), candidate `521988f958735a94f0aa49ad3893491912e6f82d`, 797/797 BASIC. All nine original file bytes match the downloaded archive and its SHA256. Historical reports are retained by Git history; raw logs, private diagnostics and intermediate attempts remain outside Git. Formal numerical/performance certificates and accepted scientific research stay in their established versioned locations, with their independent acceptance rules. Do not update an official slot solely to reproduce existing evidence or confuse an older report with verification of the current HEAD.

The infrastructure runs the existing test.py contracts on a committed source snapshot. It does not regenerate historical references, issue release certificates, or replace ADR 0050, 0056 or 0059 gates. A passing container is evidence for its tested source and runtime, not a blanket scientific certificate.

## Current operating procedure — 2026-12-05

ADR 0060 was revised to retain distributed execution and conventional CI,
with routine adaptive scheduling and without the dedicated pre-merge App. The sections
below record historical qualification; references to candidate status,
pending protected deployment and PR #217 being unmerged describe their
original dates, not current instructions. PR #217 is merged; PR #218 is
closed without merge. The protected diagnostics remain historical evidence
(run [47573855737](https://github.com/monacofj/moeabench/actions/runs/47573855737)).

Local commands use the committed checkout and publish bounded evidence by
default; use PUBLISH=0 to keep it local. For the same scopes on GitHub Actions,
use make test-ci, test-unit-ci, test-integration-ci, test-numeric-ci,
certify-numeric-ci, certify-performance-ci NUMERIC_CI_RUN=<run-id>, or
certify-gt-ci. Push the exact revision first. A scientific audit requires
its implementation to be present on that branch. The explicit hosted
workflow preserves artifacts; it does not depend on a dedicated App or
repository policy variables. Existing ordinary regression CI remains active.
Review scientific evidence under ADRs 0050, 0056 and 0059 before integration.

The optional local signing and offline qualification commands remain for
reproducibility of the earlier experiments; no production approval registry,
custom status issuer is deployed. The routine pilot uses the already
qualified maintainer public key from the base checkout (only its signer and
revocation fields, not the legacy per-identity registry). The Makefile uses the existing ~/.ssh/moeabench-attestation signing key
when present. ATTESTATION_KEY overrides that path; an explicitly empty
value disables signing. Unsigned local results remain available for review but are not
reused. Successful hosted reference runs publish a compact receipt artifact.
The routine pilot checks exact scientific content, environment, runner
contract and complete receipts; missing/malformed evidence means execution.
During qualification the existing ordinary checks remain authoritative.
Draft and ready pull requests share one policy: routine CI reuses valid
receipts and runs missing basic scopes (ADR 0064). Marking a PR ready does not
invalidate evidence. Native portability is available on demand, not as an
ordinary PR job (ADR 0065). Fork PRs execute the basic scopes. For eligible
same-repository editorial-only changes, CI reports that no ordinary execution
was scheduled; the maintainer still confirms applicable evidence. Explicit
-ci commands always execute their requested scope.
The historical release numeric workflow and 20 historical GT research or
calibration workflows are now explicit-only; their experiments and
assertions remain available unchanged via workflow_dispatch. Focused
DTLZ5/6 original-front regression and other existing ordinary checks
remain available under their original triggers. This applies to main's
workflows; the separate scientific PR #212 is deliberately untouched.
Scientific review signals never start a certification; use the explicit
local commands by default. A signal is not a scientific acceptance decision. The published reference image is
retained as historical evidence; the ordinary executor builds from the
pinned base and wheel lock.

### Routine adaptive CI operational qualification — 2026-12-06

- [Run 47591102997](https://github.com/monacofj/moeabench/actions/runs/47591102997):
  all three ordinary scopes reused a previously published signed local
  basic attempt (e43ae222dc13). No scope executed.
- [Run 47591554434](https://github.com/monacofj/moeabench/actions/runs/47591554434):
  ready PR, forced fresh full basic execution, six infrastructure checks
  passed, no reuse. Actual execution receipt artifact 15962229414
  (ZIP SHA-256 4d903c144082a0949fecfda934abbdb068e243a014c80e34526875d95cd717d7).
  The independent native regression workflows and Podman qualification
  also passed for head 64504a0.
- [Run 47660146385](https://github.com/monacofj/moeabench/actions/runs/47660146385):
  same PR converted to draft; all three scopes reused the actual hosted
  receipt from run 47591554434, with no recomputation.
- Scientific identities, environment and registry were unchanged relative
  to base in these infrastructure-only pilots. The new planner's review
  signal is conservative and does not constitute automatic scientific
  applicability determination or certificate acceptance. Synthetic
  checks exercise changed identities, invalid evidence and fallback.

No certification, baseline change, dedicated App, or administrative
per-identity policy was involved. The maintained trust model and final
fresh verification are specified in revised ADR 0060.

## Requirements

Linux x86_64 with the approved effective NumPy/OpenBLAS dispatch, rootless Podman, GNU Make, Git, Bash, util-linux flock, Python 3.11+ on the host, and GitHub CLI (gh) for publication. The container uses Python 3.14.4. Do not run the Make commands through sudo. The source checkout must have no tracked modifications; untracked files are excluded by git archive.

## Commands

| Command | Purpose |
| --- | --- |
| make test-env | Build candidate image |
| make test | Existing full basic suite |
| make test-unit | Unit scope |
| make test-integration | Full integration scope, with deterministic test fixtures |
| make test-numeric | Frozen numerical basic suite |
| make test-scheduler JOBS=4 | Small independent scheduler pilot |
| make certify-gt JOBS=4 | Run dimensional DTLZ5/6 audit tasks when the scientific implementation is present |
| make certify-gt JOBS=2 RUN=/path/to/run | Resume same source and image |
| make test-publish RUN=/path/to/run/attempt-ID | Retry publication without recomputation |

PUBLISH=0 disables GitHub publication. Otherwise authentication is checked on the host before execution; interactive login may require user consent. Credentials are not mounted into the container. Evidence is published to per-attempt refs in monacofj/moeabench and linked from issue #216. The account must have repository write access. Source commits must already exist on GitHub.

## Evidence and limits

Runs are stored under `${XDG_STATE_HOME:-$HOME/.local/state}/moeabench/testing`. Source SHA, image ID, exit code, build and execution logs remain local. Each attempt has its own directory and publication record. Task checkpoints bind source/image identity, command and file digests. Resume requires the original image still to exist and the same committed source. Incomplete tasks restart from their beginning; previous attempts remain archived. Digest validation detects changes to the checkpoint artifacts but does not independently establish mathematical validity. A successful process exit is not equivalent to scientific acceptance.

JOBS is an upper bound on independent subprocesses. JOBS=auto (default) reserves half the effective logical CPU capacity, rounded down with a minimum of one. Explicit JOBS overrides that fraction but respects affinity, visible cgroup limits and task count. Host available RAM does not cap workers; explicit container memory limits retain the conservative allowance. Host telemetry and performance-report.json give advisory recommendations for the next JOBS setting, not automatic throttling. BLAS threads remain fixed at one. The provisional memory planning allowance is 2 GiB per worker; it is not an enforced per-task maximum. Balanced is recommended on the measured workstation. See [issue #226 research](../../docs/research/local-reference-performance-226.md). Progress counts completed tasks and reports elapsed time and cgroup CPU/memory readings where available. No internal percentage or ETA is fabricated.

Publication transfers allowlisted dimensional audit JSON/NPZ files and checkpoint records, with a SHA-256 manifest; limits are 90 MiB per file and 512 MiB total. Raw logs and archived incomplete task directories remain local. The repository is public: review the scope before extending the allowlist. Failed publication can be retried independently. GNU Make reports recipe failures via its own exit status; exact test exit code is preserved in the attempt record.

## Qualification status

CI run 47155641118 (commit 01c31d324e050b206e1a204391ad5fbcefdcb0ed) passed the scheduler smoke checks and the unchanged basic suite with the observed version lock. The other two existing regression workflows also passed. The lock was derived from run 47150647216. The version lock alone does not fix the base image or wheel bytes. Full publication, host-side resume, scientific worker-count equivalence, native/container performance comparison and the complete digest/hash lock require additional evidence. The dimensional audit currently lives on PR #212, not the infrastructure branch. The Make target deliberately refuses to run an absent scientific implementation.

No release baseline or accepted ADR is modified by this candidate. PR #217 must remain unmerged pending maintainer authorization.

## Paired overhead qualification — 2026-12-04

CI [run 47326481023](https://github.com/monacofj/moeabench/actions/runs/47326481023), source head 70725780fbe25368096ea1c3ea911961dcff5902, passed all candidate stages. The ten measured NSGA-II/DTLZ2 pairs matched sorted objective hashes and checked numerical threadpool profiles. Ratios below are Podman/native, not absolute times.

| Measurement | Minimum | Median | Maximum |
| --- | ---: | ---: | ---: |
| Algorithm execution | 0.885884 | 1.007363 | 1.021271 |
| End-to-end process | 1.556138 | 1.716556 | 1.898814 |

Median algorithm overhead was 0.74%; median end-to-end overhead was 71.66% for this short workload. These observations apply to this runner and workload only; they are not a release performance certificate or proof of equivalence for every scientific task. The full evidence is [artifact 15835269696](https://github.com/monacofj/moeabench/actions/runs/47326481023/artifacts/15835269696), ZIP SHA-256 a40d4a76fec89b7bc1a579ddc72b088eaa95ea73867fc2bcf72f8194aaac4ff4. The same run passed integrated Makefile resume/recovery and the unchanged basic regression suite. The candidate now uses a digest-pinned base and hash-enforced wheel lock. Live publication and scientific-plan worker-count equivalence remain separate acceptance gates.

## Publication transport qualification — 2026-12-04

[CI run 47328986759](https://github.com/monacofj/moeabench/actions/runs/47328986759), head 4ce07dae4b793a3da3fee14a8d0ace4337dfc37c, passed check_publication.py using the actual artifact snapshot and publisher against an isolated disposable Git remote. The test exercises unavailable transport, retry, exact bytes, idempotence, same-size corruption and conflicting valid manifests. No synthetic evidence was posted to GitHub. The host gh authentication, GitHub REST summary and issue-comment path still require an authenticated operational pilot. To perform that pilot on a clean checkout of this branch with rootless Podman and gh installed, run make test-scheduler JOBS=2 PUBLISH=1, then repeat make test-publish RUN=<attempt-directory> using the printed evidence path. Check that the published branch contains result.txt and the artifact manifest, and that retry does not duplicate the issue comment. These are infrastructure pilot results, not scientific certification.

## Authenticated operational pilot — 2026-12-04

The maintainer executed `make test-scheduler JOBS=2` on a local Linux host at source revision 60cffa01299e36b84f153050e7549efb46f9eb9f. The numerical basic suite passed 41/41 (one warning), all four pilot tasks completed with exit code zero, and authenticated publication succeeded. The evidence ref is [pilot-60cffa01299e-CmgBm804-attempt-8csRvyoN](https://github.com/monacofj/moeabench/tree/evidence/testing/pilot-60cffa01299e-CmgBm804-attempt-8csRvyoN/evidence/testing/pilot-60cffa01299e-CmgBm804-attempt-8csRvyoN), evidence commit 1ce6d7e, issue comment 7411180177. The remote result and eight artifact manifest entries were independently retrieved. Repeating `make test-publish` for the same attempt succeeded and retained commit 1ce6d7e; no new push or comment appeared in the supplied terminal output. This establishes operational publication and retry for the pilot. Scientific-plan worker-count equivalence remains a separate task on PR #212; this does not issue a release certificate or authorize merging PR #217.

## Operational execution reports

Each new execution attempt snapshots `report.md`, `results.json` and `execution.log` under its artifact directory, including nonzero test exits and container build failures. These files are produced locally even with `PUBLISH=0` and included in the existing hashed publication manifest. They are operational diagnostics, not versioned numerical or performance certificates under ADR 0056. Individual test identifiers and suite counts are extracted from recognized pytest and test.py output; absence of a recognized summary does not imply a pass. Parameter values, arbitrary stdout, traceback text and raw logs remain local. The filtered log is deliberately not a complete failure traceback; detailed failure diagnosis may still require a separately reviewed excerpt. The diagnostic size limit is 2 MiB per file. Run `python3 tests/runner/check_report.py` for a standalone smoke check without Podman or network access. Existing regression assertions and certification archives are untouched.

## Operational-report pilot and publication correction — 2026-12-04

The maintainer's local pilot at revision 28cb20ac7bdbba9dc47f2dac7218372dd1adbd09 completed with exit 0, 41/41 numeric basic checks passed (one warning, 9.99 s), and all four scheduled tasks completed. The issue [publication notice](https://github.com/monacofj/moeabench/issues/216#issuecomment-7413195216) and the remote report, structured JSON, manifest and four pilot results were independently retrieved. The manifest also listed execution.log, but the remote file was missing (HTTP 404); the repository's *.log ignore rule explains the omission. The publisher now explicitly stages only validated manifest paths using git add -f and checks the staged set before committing. The isolated publication smoke check now includes an ignored log, a failed-test diagnostic and verifies that the private exception message is not exported. The original incomplete attempt remains unchanged. A new attempt must validate the correction; do not overwrite that historical ref. The reported successful test exit is not a scientific certificate.

### Corrected operational pilot

The subsequent local pilot at da0db08664412b80b87ca117a68424b0669f8f45 passed 41/41 numerical basic tests (11.05 s; one warning), four scheduled tasks, and publication. All three diagnostic files, summary and manifest were independently retrieved, as were all eight checkpoint/result files. Pilot results were 0, 1, 4, 9 with matching source/image identities. See [issue comment](https://github.com/monacofj/moeabench/issues/216#issuecomment-7413258392). This verifies the successful operational transport path, not formal scientific certification.

## Local formal certification (candidate validation)

Run `make certify-numeric` explicitly. The disposable source tree issues
its own numeric certificate and updated environment manifest; the runner
copies both to the printed run directory and the immutable attempt snapshot.
For a separate performance study, pass the successful numeric attempt's
artifact directory: `make certify-performance NUMERIC_RUN=/absolute/path/to/attempt/artifacts`.
The content identity, environment, numerical profile and frozen fixture
hashes are checked before measurements. Neither operation launches the other.
The historical baseline is unchanged. PUBLISH=0 disables GitHub publication;
local evidence remains available. The runner still uses Git to extract the
checkout, whereas the scientific certification identity itself does not.
Do not commit candidate certificate files to the development branch merely
to transfer them. Local execution does not by itself authorize a release.

## Host telemetry

Each container execution samples host CPU utilization, frequency, thermal sensors,
swap counters and pressure at one-second intervals. Missing sensors are omitted.
The bounded telemetry.json is stored per attempt and included in the hashed
publication manifest; the Podman candidate CI archives the same artifact.
It measures the whole host, not exclusive container CPU consumption. The window
includes container initialization and execution but excludes image building and
publication. Telemetry does not determine the scientific verdict. No hostnames,
process arguments or machine identifiers are collected. Sampling adds some
observer overhead; compare the same revision, workload and instrumentation.


## Historical adaptive execution qualification (original ADR 0060)

The development implementation is deliberately not yet enabled as a required
CI check. Existing workflows remain authoritative until qualification and
protected deployment are complete.

Run `make qualify-runner` on a clean trusted maintainer checkout. This runs
the infrastructure checks, an ordinary full basic execution inside Podman,
and a disposable signed-evidence/fallback pilot. No pilot key is installed
as a production trust root and nothing is published. To run just the
host diagnostics, use `bash tests/runner/qualify.sh --host-only`.

After deployment of the explicit workflow to the default branch, the seven
Make targets ending in -ci dispatch a complete scope for the exact pushed
revision. Performance additionally requires `NUMERIC_CI_RUN=<run-id>`,
identifying an independently successful explicit numeric execution.
The dispatch command does not push or merge source.

The local signing option is `ATTESTATION_KEY=/absolute/path/to/key make test`.
Use it only for reviewed trusted source and on a trusted host. A signature is
a maintainer assertion, not proof that candidate code cannot fabricate output.
The verifier must be run from a separate protected checkout; never install
the pilot policy or source a policy from the PR being checked. Production
policy must bind approved image, execution contract, independent test inventory,
issuer and revocation threshold. A missing approval forces ordinary execution.

The merge gate is separate: the protected scientific authority must review
actual certification artifacts and explicitly decide numeric, performance
and GT applicability for the candidate identity, reference environment and
execution contract. The offline gate checks that decision; it does not
independently certify the underlying artifacts. Require a fresh full basic
CI job for the actual merge candidate in addition to this gate. Neither a
passing development plan nor a post-merge job satisfies the merge gate.

Before activation, qualify the actual signing and receipt transport, a
trusted hosted issuer, independent inventory construction, protected policy
storage, workflow provenance, merge-candidate execution and required-check
settings. Retire redundant workflows only after these checks pass. PR #217
is not authorized to merge by this documentation.


### Local signed-evidence qualification — 2026-12-04

Maintainer supplied terminal output of `make qualify-runner` at revision
`606f0ce91f647eacca0bc4045f3111e6e2651b0c`.
All 1858 basic tests passed (1801 unit, 16 integration, 41 numeric stability),
zero failures/errors/skips, three warnings, total 60.4 s.
The signed and independently extracted committed identities matched:

- source: db67021e06c26b37b68f44bf14df164f4daf0e0cef1e1348f9d83f9fed380585
- verification: d28ee0e29d344af686e0056162683b72450e1b688ddacd07fb9675680fe5cdbe
- execution contract: 7b2007f3f25249a4dbe81aea9ae5055a8bf236b638d00e0c44a1cdd885aaef3b
- image: c140b29dc19539a90cfca4d670e36e13f250e595e52dac4289fb4db9d7cd7f9c

Observed inventory hashes:

| Suite | Count | SHA-256 |
| --- | ---: | --- |
| UNIT | 1801 | 37fd149f115830ff96f19637f9466dc4a8b21ed45afbd314c3d3605df4e918b7 |
| INTEGRATION (BASIC) | 16 | 7d3e82a402c867a9b307de7093ff665b9113625d0b0c9a585f349a984dffe057 |
| STABILITY (BASIC) | 41 | e1665f08ccf7bf2e6ffbca098ec0623ea402d30c6c391c14901507d3f4fe7f84 |

The output confirms two successful SSH signature verifications and
`QUALIFICATION ONLY: signed receipt and fallback verified`.
The pilot used a disposable issuer and inventory derived from observed output.
This is a maintainer-reported local qualification, not independently retrieved
production evidence or authorization to skip CI. Hosted issuance, protected
policy, signed remote transport, independent inventory approval and merge
enforcement remain deployment gates. The earlier pilot at bc63d16 passed basic
and signing but failed identity comparison against the working tree; the
606f0ce correction compares the committed snapshot instead.

### Hosted and signed transport qualification

Hosted run [47468326170](https://github.com/monacofj/moeabench/actions/runs/47468326170) passed all steps at 58a5014, with matching scientific identities, contract and inventory, and hosted image ae51e33418f81697e7265c6fd60c9a79c4674296ae2c1eeb8d7e2104e0861b9f. Disposable issuer only. The maintainer's subsequently published signed basic attempt at e43ae22 passed 1858/1858 in 60.2 s; see [issue evidence](https://github.com/monacofj/moeabench/issues/216#issuecomment-7430506084).

### Historical protected deployment bootstrap (retired)

The Reference policy shadow workflow checks out the base SHA as verifier and the actual PR merge SHA as candidate data. Before the verifier is present in the protected base, it reports bootstrap and authorizes no reuse. Repository administrators may stage independent JSON policies in Settings > Secrets and variables > Actions > Variables (MOEABENCH_EXECUTION_POLICY and MOEABENCH_SCIENTIFIC_POLICY). The checked-in candidate policy is a review aid, never an authority. Empty or missing policy does not authorize reuse or scientific acceptance. Do not set the shadow status as a required acceptance check: its diagnostic success is not a merge verdict. Required workflow provenance and branch protection must be qualified separately; keep all existing checks. The explicit dispatch workflow is only registered after default-branch deployment. No signing private key belongs in these variables or a candidate job.

Maintainer authorized the staged bootstrap on 2026-12-05, conditional on successful CI; enforcement and retirement remain subject to qualification.


## Explicit scientific conformity tests

UNIT checks software contracts; SCIENTIFIC independently checks whether the implemented model, reference generators, and scientific validation mechanisms satisfy established properties. A passing SCIENTIFIC suite is evidence, not a new certification. Ordinary BASIC and ready-for-review CI exclude SCIENTIFIC. Use `python test.py --scientific`, `make test-scientific` (local Podman), or `make test-scientific-ci` (explicit hosted execution). Execute when affected scientific claims require verification; prefer local execution. The existing scheduled GT, numerical and performance certification operations retain their separate semantics and acceptance rules. Historical investigative replays are retained under `docs/research/replay/` and can be reproduced explicitly with pytest; they are not routine regression requirements.


## On-demand example validation

`make test-examples` (local Podman) and `make test-examples-ci`
(explicit workflow dispatch) validate the distributed example scripts and
notebook code cells against the exact committed candidate. This optional
smoke scope is outside BASIC, SCIENTIFIC, certification and ordinary receipt
reuse; no automatic PR, push, or merge event runs examples. The documentation
examples remain excluded from every other test scope. Before scheduling execution,
the runner checks that every distributed `example*.py` has a matching
`example*.ipynb` and vice versa. Missing counterparts fail the scope
with explicit filenames; helper files are excluded. Each example runs in
its own private working directory and process, sharing the installed candidate source. Notebook code cells run in
IPython in order, using the separate examples image with nbformat 5.10.4
and the locked reference packages constrained to their installed versions, without a Jupyter
frontend or browser-rendering verification. The exact upstream installation
bootstrap is skipped to avoid replacing the candidate under test. Failures
and per-file timeouts fail the scope, with individual logs retained in
`evidence/examples/` and a bounded structured verdict summary published
through the ordinary operational evidence transport. Original examples,
frozen references and certification inputs are not modified.


## Dynamic memory protection

MEM_FLOOR=2G is the default headroom threshold, configurable in bytes or
with K/M/G binary suffixes. MEM_FLOOR=0 disables both admission and emergency
protection. JOBS remains the CPU ceiling. Examples and scheduled audit tasks
pause new admissions below the floor and resume as memory recovers. All
reference container execution scopes have an emergency abort at sustained
headroom below half the floor (exit 75); this is best effort, not an OOM
guarantee. A performance certificate retains its existing fixed process pool.


## Local formal certificate export (#248)

After a successful local numeric or performance attempt, run `make certify-export RUN=<attempt-directory>` on the matching committed candidate. This verifies the snapshot manifest, source identity and certification prerequisites before writing the official versioned registry and, for numeric evidence, the environment manifest. Review and commit normally. Conflicting existing certificates are rejected; identical exports are idempotent. No automatic Git transport or public release occurs. Keep the original attempts and versioned operational reports. For performance use the numeric attempt artifacts directory with NUMERIC_RUN as documented above; an already installed identical numeric certificate is accepted without replacement.


## Bounded performance execution (#268)

Local performance certification uses a hard Podman RAM limit computed immediately before execution from host MemAvailable minus at least 2 GiB (or a larger MEM_FLOOR). Container swap is disabled. Unsupported or unenforced cgroup v2 limits fail closed; no unbounded fallback. Worker count is capped by live host/container headroom with a 1 GiB parent allowance and an estimated 2 GiB per worker, in addition to the CPU policy. The existing supervisor remains active. This is a resource safeguard, not a guarantee of completion or protection from unrelated host workloads. An insufficient budget or memory-limited failure is operational, not a scientific performance verdict. Standalone policy check: `python3 tests/runner/check_performance_memory.py`.


## Local release distribution qualification (#270)

`make qualify-release` consumes the existing 1.0.0 wheel and sdist in `dist/` (override with `DIST=/path/to/artifacts`). It does not build either distribution, run experiments, certify, or publish. The existing Podman runner provisions a separate Twine-enabled image, uses the hard memory/swap budget and supervisor, and mounts only copies of the two archives read-only. The wheel is installed without dependency resolution in a separate venv outside the checkout using the reference image's hash-locked dependencies. The sdist is inspected without building it. Package Python/JSON files and required resources are compared byte-for-byte to the committed candidate; metadata, license, Twine, SHA-256, import, dependency consistency and certificate history are checked. The earlier maintainer-reported isolated installation and representative functional evidence remain valid in their original scope; this operation is not a fresh unrestricted dependency-resolution or scientific certification.

Use the printed attempt directory; review its `artifacts/report.md`, `results.json`, `execution.log` and `manifest.json` and commit them together with source/image/exit metadata under `evidence/release/1.0.0/qualify-release/`. No automatic Git transport. Raw logs remain local. This is a distribution check, not a publication authorization.

For release qualification only, the minimum container RAM budget is 1 GiB rather than the performance certification minimum of 3 GiB. The host reserve remains at least 2 GiB, container swap remains disabled, and cgroup enforcement is checked before inspecting or installing packages. The supervisor monitors host headroom independently of the smaller hard container cap. Insufficient memory is an operational refusal (75), not a failed package verdict. Performance certification policy is unchanged.


## Export existing release evidence (#272)

Run `make release-export NUMERIC_ATTEMPT=<id> PERFORMANCE_ATTEMPT=<id> DISTRIBUTION_ATTEMPT=<id>` using the exact attempt suffixes printed by the runner. This only reads the existing local state, validates successful exit, provenance, manifest hashes, certificate bytes, candidate identities and distribution input compatibility, and copies reviewed snapshots to `evidence/release/<version>/{certify-numeric-current,certify-performance,qualify-release}/`. The original numeric and examples slots are preserved. Identical exports are idempotent; conflicting slots are refused. Distribution artifact hashes are preserved from the successful report, not recomputed by this exporter; compare them against the retained archives before publication. Review and commit the exported files normally (force-add only the allowlisted execution.log if ignored). No run, build, staging, push or publication. Synthetic transport check: `python3 tests/runner/check_release_export.py`.
