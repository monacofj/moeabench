# MoeaBench 1.0.0 — release qualification (#248)

Status: preparation only; publication not authorized. Initial source candidate: `d8331e31dc15d26e1f9516de6b10fda0b82611c4` (main after #266). Keep main unchanged until the exact-SHA reference executions have completed. This document is the release execution record, not a replacement for the frozen [acceptance matrix](release-100-acceptance-matrix.md).

## Accepted preliminary evidence

- #175/#247: scoped RF/RS and public API matrix; mathematical proofs and limited historical observations retain their original status. No universal finite-reference adequacy or portable scientific certificate inferred.
- #55 / PR #266: justified dependency classification and isolated install; [execution record](https://github.com/monacofj/moeabench/pull/266#issuecomment-7530775465).
- F1 BASIC [48144816901](https://github.com/monacofj/moeabench/actions/runs/48144816901): 814/814, reused for unchanged functional contracts as documented in #247. #244 versioned local/hosted BASIC reports exist under evidence/receipts/basic and evidence/hosted/basic; historical results are not current formal certificates.
- #59: 15 script/notebook pairs; dedicated execution evidence still required unless a compatible completed execution is identified.
- Historical numeric certificate and approved 0.18.0 performance reference remain immutable.

## Preliminary distribution test — reported by Hob, 2026-12-08

Source: exact SHA above, git archive. Linux x86_64, Python 3.12.16. Independent fresh virtual environments outside the checkout.

| Artifact | SHA-256 | Inventory |
|---|---|---|
| moeabench-1.0.0-py3-none-any.whl | 22967f92d68e4005077b777cc8563654787b57fd18b7ae2299587b07d3965a63 | zipfile, 119 lines |
| moeabench-1.0.0.tar.gz | c81f03f7b0be834a56dbd766fb9fe77a632dcf7368aad9201688f70bfbde4781 | tar, 145 entries |

Both: twine check PASS; pip check without broken requirements; import from venv site-packages; module and metadata version 1.0.0; historical expected packaged resources present; NumPy objectives/variables CSV headers and 2x2 values exact; DTLZ2/NSGA3 300-generation experiment and check_dependencies PASS. This is maintainer-relayed functional evidence, not independently reproduced by this reviewer. Full inventories were reported by count, not supplied as files. No artifact was published. No scientific or performance verdict inferred.

## Qualification gates — updated after #269 integration

- Numeric: PASS, local migrated candidate 99a9693bf1196eb4233f5edfe77f8e3a3c52ea6e; [registered certificate](../moeabench/certifications/1.0.0/numeric-certificate.json), export validated against committed archives. Original 814/814 remains historical evidence. New local attempt ID attempt-z03W6NeL; successful full BASIC required by issuance and export. Detailed new attempt report not yet versioned.
- Performance: CERTIFIED, six of six NONINFERIOR, local candidate ca6dc00a06b2e5d2e9042f1d5cf4e57f6cf38f2b, attempt-mxj3GdIU. [Certificate](../moeabench/certifications/1.0.0/performance-vs-0.18.0.json). Both certificates bind identical source and verification digests. Baseline unchanged. One process, 4021288960 byte container RAM limit, exit 0, maintainer-reported execution. #269 CI 48196083012 PASS; merged only into qualification branch at 813718ef68a700729f507cd4ce22b3cccec95e93. Detailed new attempt report not yet versioned.
- Examples: 30/30, unchanged example sources; reuse bounded functional evidence from original candidate, no browser rendering claim.
- Scientific claims: preserve the scoped #175/#247 matrix and its ADR 0059 limitations; no new universal RF adequacy claim. Do not promote historical evidence.
- Packaging: pending local final candidate wheel/sdist build, certificate and license inventory, metadata and twine checks, isolated installation and representative smoke. Earlier packaging evidence predates registry migration. No publication.
- Publication: requires separate explicit authorization, including merge of #267, date, tag, GitHub release and PyPI. Main unchanged.

## Publication plan (not executed)

After gates pass and authorization: confirm tag naming and PyPI project access/availability, create the approved version tag on the qualified final main commit, create GitHub Release with version notes and final wheel/sdist hashes, upload the same qualified artifacts to PyPI project moeabench, then independently verify distributed 1.0.0 and close #248. Proposed tag: v1.0.0 (verify against existing convention). Record actual release URLs and artifact identities; verify automatic deletion of the preparation branch after merge. No publication credentials are requested or stored here.


## Local results and authorized registry migration — 2026-12-08

The original candidate `d8331e31dc15d26e1f9516de6b10fda0b82611c4` passed local Podman numeric certification 814/814 (757 unit, 16 integration, 41 stability) and examples 30/30 (15 pairs). Both attempts and manifests are versioned under [evidence/release/1.0.0](../evidence/release/1.0.0/). The original numeric identity is source 8694b8c56b0f3f48c63b1e5cb6f2fb8c90261443614605d93cb49927f1f16b85, verification d7f530021e5019e62944b519b190fa38ff848c88eaf3cfeb1ef7bd10ffc1f588. No changes to those artifacts are authorized.

The maintainer subsequently authorized moving the official registry to moeabench/certifications and adapting the two affected test paths. This changes hashed source and verification inputs; the old numeric certificate is historical for the migrated candidate. Examples are unchanged and their previous execution remains functional evidence; no unrestricted replay requested. The fresh local numeric and performance certifications have now passed as recorded above. Use Makefile targets locally, not the earlier hosted dispatch instructions (superseded by maintainer direction). Export matching results via make certify-export RUN=<attempt-directory>, review and commit. Do not publish or merge the draft during qualification.
