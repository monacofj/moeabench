# MoeaBench 1.0.0 — release qualification (#248)

Status: preparation only; publication not authorized. Initial source candidate: `d8331e31dc15d26e1f9516de6b10fda0b82611c4` (main after #266). Keep main unchanged until explicit maintainer authorization. This document is the release execution record, not a replacement for the frozen [acceptance matrix](release-100-acceptance-matrix.md).

## Accepted preliminary evidence

- #175/#247: scoped RF/RS and public API matrix; mathematical proofs and limited historical observations retain their original status. No universal finite-reference adequacy or portable scientific certificate inferred.
- #55 / PR #266: justified dependency classification and isolated install; [execution record](https://github.com/monacofj/moeabench/pull/266#issuecomment-7530775465).
- F1 BASIC [48144816901](https://github.com/monacofj/moeabench/actions/runs/48144816901): 814/814, reused for unchanged functional contracts as documented in #247. #244 versioned local/hosted BASIC reports exist under evidence/receipts/basic and evidence/hosted/basic; historical results are not current formal certificates.
- #59: 15 script/notebook pairs; compatible completed execution identified below.
- Historical numeric certificate and approved 0.18.0 performance reference remain immutable.

## Preliminary distribution test — reported by Hob, 2026-12-08

Source: exact SHA above, git archive. Linux x86_64, Python 3.12.16. Independent fresh virtual environments outside the checkout.

| Artifact | SHA-256 | Inventory |
|---|---|---|
| moeabench-1.0.0-py3-none-any.whl | 22967f92d68e4005077b777cc8563654787b57fd18b7ae2299587b07d3965a63 | zipfile, 119 lines |
| moeabench-1.0.0.tar.gz | c81f03f7b0be834a56dbd766fb9fe77a632dcf7368aad9201688f70bfbde4781 | tar, 145 entries |

Both: twine check PASS; pip check without broken requirements; import from venv site-packages; module and metadata version 1.0.0; historical expected packaged resources present; NumPy objectives/variables CSV headers and 2x2 values exact; DTLZ2/NSGA3 300-generation experiment and check_dependencies PASS. This is maintainer-relayed functional evidence, not independently reproduced by this reviewer. Full inventories were reported by count, not supplied as files. No artifact was published. No scientific or performance verdict inferred.

## Qualification gates — updated after #269 integration

- Numeric: PASS, local migrated candidate 99a9693bf1196eb4233f5edfe77f8e3a3c52ea6e; [registered certificate](../../moeabench/certifications/1.0.0/numeric-certificate.json), export validated against committed archives. Original 814/814 remains historical evidence. New local attempt ID attempt-z03W6NeL; successful full BASIC required by issuance and export. [Current numeric report](../../evidence/release/1.0.0/certify-numeric-current/artifacts/report.md): 814/814 in 52.93 s, no failures/errors/skips, three warnings.
- Performance: CERTIFIED, six of six NONINFERIOR, local candidate ca6dc00a06b2e5d2e9042f1d5cf4e57f6cf38f2b, attempt-mxj3GdIU. [Certificate](../../moeabench/certifications/1.0.0/performance-vs-0.18.0.json). Both certificates bind identical source and verification digests. Baseline unchanged. One process, 4021288960 byte container RAM limit, exit 0, maintainer-reported execution. #269 CI 48196083012 PASS; merged only into qualification branch at 813718ef68a700729f507cd4ce22b3cccec95e93. [Current performance report](../../evidence/release/1.0.0/certify-performance/artifacts/report.md): six cases certified, exit 0.
- Examples: 30/30, unchanged example sources; reuse bounded functional evidence from original candidate, no browser rendering claim.
- Scientific claims: preserve the scoped #175/#247 matrix and its ADR 0059 limitations; no new universal RF adequacy claim. Do not promote historical evidence.
- Packaging: PASS reported by the maintainer for the migrated candidate and automated runner; see detailed provenance below. Artifact hashes and operational reports are now versioned. No publication.
- Publication: requires separate explicit authorization, including merge of #267, date, tag, GitHub release and PyPI. Main unchanged.

## Publication plan (not executed)

After gates pass and authorization: confirm tag naming and PyPI project access/availability, create the approved version tag on the qualified final main commit, create GitHub Release with version notes and final wheel/sdist hashes, upload the same qualified artifacts to PyPI project moeabench, then independently verify distributed 1.0.0 and close #248. Proposed tag: v1.0.0 (verify against existing convention). Record actual release URLs and artifact identities; verify automatic deletion of the preparation branch after merge. No publication credentials are requested or stored here.


## Local results and authorized registry migration — 2026-12-08

The original candidate `d8331e31dc15d26e1f9516de6b10fda0b82611c4` passed local Podman numeric certification 814/814 (757 unit, 16 integration, 41 stability) and examples 30/30 (15 pairs). Both attempts and manifests are versioned under [evidence/release/1.0.0](../../evidence/release/1.0.0/). The original numeric identity is source 8694b8c56b0f3f48c63b1e5cb6f2fb8c90261443614605d93cb49927f1f16b85, verification d7f530021e5019e62944b519b190fa38ff848c88eaf3cfeb1ef7bd10ffc1f588. No changes to those artifacts are authorized.

The maintainer subsequently authorized moving the official registry to moeabench/certifications and adapting the two affected test paths. This changes hashed source and verification inputs; the old numeric certificate is historical for the migrated candidate. Examples are unchanged and their previous execution remains functional evidence; no unrestricted replay requested. The fresh local numeric and performance certifications have now passed as recorded above. Use Makefile targets locally, not the earlier hosted dispatch instructions (superseded by maintainer direction). Export matching results via make certify-export RUN=<attempt-directory>, review and commit. Do not publish or merge the draft during qualification.


## Final distribution qualification and runner integration (#270)

The maintainer reported successful local build of the wheel and sdist from the qualification candidate at 5e7eb6d01b0340fc25707f49bbaf4652a22346a4, both Twine checks PASSED, then DISTRIBUTION QUALIFICATION: PASS for archive contents, certificate bytes, license presence, isolated wheel installation, pip check, version and certification history. This is maintainer-reported evidence; artifact SHA-256 values were not supplied in the initial terminal excerpt and are now recovered from the successful automated attempt below. Do not substitute the preliminary distribution hashes above.

The new explicit local Make target, make qualify-release, was implemented in #271 and validated against those existing distributions, without rebuilding them or repeating any experiments, examples or certifications. First attempt at 407405313e802a5e7ab2591a15c380913129ecbc refused execution (75) because the inherited performance minimum memory budget was too high. This was an operational refusal, not a package failure. The corrected scope-specific memory budget retains the hard container cap, disabled container swap and host reserve; performance certification defaults remain unchanged.

Successful local attempt (maintainer-reported terminal output):

- Runner source: 081e324606683c3e42bbf1e300849add0dafa6c1.
- Run: qualify-release-081e32460668-2HkF9w9r; attempt: attempt-ETGMW6tP.
- RELEASE_CHECK twine PASS; wheel-contents PASS; sdist-contents PASS; isolated-wheel PASS.
- Wheel installed successfully as moeabench 1.0.0; no broken requirements found.
- DISTRIBUTION QUALIFICATION: PASS; exit code 0.
- Elapsed: 20.052 s; host MemAvailable minimum: 4040818688 bytes; host swap peak: 2512498688 bytes. Host observations are not exclusive container measurements; no throttling measurement.
- CI [48206591168](https://github.com/monacofj/moeabench/actions/runs/48206591168) passed on the exact runner head. [PR #271](https://github.com/monacofj/moeabench/pull/271) merged into qualification/248-release-100 at 76c899b893d3905282539fc3991a87548c790b67, not main. #270 remains open until integration into main.
- Earlier candidate 5e7eb6d passed all five routine workflows (48196827715, 48196827710, 48196827690, 48196827806, 48196827744). These are CI records, not substitutes for the local formal certificates.

The automated check inspected the existing sdist without building it and installed the existing wheel with reference-image dependencies in a separate venv. Earlier independently resolved installation and representative CSV/experiment evidence remain scoped to the preliminary candidate, whose production behavior is retained; no claim of new sdist installation or representative experiment replay is made. The runner checks the package Python/JSON content and required distribution inputs against the committed candidate; the runner-only changes do not alter the scientific inputs.

## Evidence inventory and final artifact identity

Versioned: the two current formal certificates in moeabench/certifications/1.0.0, the current environment manifest, unchanged historical registry/baseline, original numeric and examples attempt snapshots under evidence/release/1.0.0, acceptance matrix and this maintainer-reported execution record. The current numerical and performance certificate identities match: source f2221c6f1534de323e32bdbc694886ed2bab46110b3820f6918966a0351716b4; verification f69e274c5c3eeddced52c0f1cb6d12aad6bb37c1dd5d08d11fe1b26fb2174165.

The three successful migrated attempts are now exported and versioned, with their original manifests, filtered logs, reports, results and source/image/exit metadata. The exporter passed locally and its CI [48240976610](https://github.com/monacofj/moeabench/actions/runs/48240976610) passed on head 238c49b069077bbc8fdb59b1c90022397c4c2f16. [PR #273](https://github.com/monacofj/moeabench/pull/273) merged exclusively into qualification/248-release-100 at 0d924362bb703a7294faa8146f24e944121cd742. #272 remains open until main integration. The historical numeric and examples slots are preserved.

| Scope | Local attempt | Versioned results | Verdict |
|---|---|---|---|
| Numeric | z03W6NeL | [results](../../evidence/release/1.0.0/certify-numeric-current/artifacts/results.json) | 814/814; exit 0 |
| Performance | mxj3GdIU | [results](../../evidence/release/1.0.0/certify-performance/artifacts/results.json) | 6/6 CERTIFIED, NONINFERIOR; exit 0 |
| Distribution | ETGMW6tP | [results](../../evidence/release/1.0.0/qualify-release/artifacts/results.json) | 4/4 PASS; exit 0 |

The exported copies of both formal certificates and the environment manifest match the official files by Git blob identity. The export verified the attempt manifests, scientific identities and distribution input compatibility. Reports are operational evidence, not additional scientific certificates.

Final approved distribution hashes (from the versioned distribution results, not the preliminary build):

| Artifact | SHA-256 |
|---|---|
| moeabench-1.0.0-py3-none-any.whl | 6fba13f641e5feaa7084c518ff0d3dfd8cb128b5951788930e064c003988f89e |
| moeabench-1.0.0.tar.gz | 31361578b385405d6a976040fcde059b2e6f728495616892d7df1a3962bd4160 |

The archives themselves are not tracked in the qualification tree. The relevant runner CI artifacts are diagnostic reports, not a demonstrated copy of these two approved distributions. The successful local runner copied the existing archives to the run directory's distribution/ subdirectory; the original dist/ files and those copies were present at execution time, but current local existence and bytes cannot be independently confirmed from GitHub. Preserve and use those exact archives; verify SHA-256 immediately before authorized publication. If publication is performed from another machine, transfer those archives, not a regenerated build. No rerun or rebuild is requested. Any missing archive or mismatch is a concrete publication blocker requiring a separate decision.

## Qualification disposition

All recorded qualification outcomes pass, with the scientific scope and limitations above. Evidence consolidation is complete. The draft remains subject to ordinary final integration review and explicit authorization. Before publication, settle the release date and tag convention, confirm final integrated source/distribution-input compatibility (including any release-note changes actually packaged), confirm availability and SHA-256 of the retained archives and publishing access. Do not silently substitute a different artifact. No merge of #267, main modification, tag, GitHub release or PyPI upload is authorized by this record.
