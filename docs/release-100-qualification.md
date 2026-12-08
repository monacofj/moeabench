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

## Mandatory gates still open

1. Explicit reference numeric certification for the frozen main SHA (ADRs 0050/0056/0060/0063); capture successful run and new numeric certificate/manifest, validate both content identities and frozen fixture integrity.
2. Explicit performance certification against approved 0.18.0, using that separate successful numeric run; require CERTIFIED under ADR 0056, never regenerate historical baseline.
3. Explicit examples execution: 15 pairs, 30 passing runs; capture run and examples-results.json. Notebook code-cell smoke, not browser rendering certification.
4. Review ADR 0059 mathematical/oracle, environment, and result/provenance applicability for mandatory scientific claims in #247. Preserve limited/unverified claims; identify only concrete missing mandatory evidence. Do not start unrestricted scientific certification.
5. Review and integrate preparation and valid new certification outputs under the governing ADRs. No overwrite of historical certificates or baselines. Verify content identities after integration; if they change, reassess affected evidence. Main stays unchanged until exact-SHA executions finish.
6. Finalize version wording and changelog date on authorized publication decision. Build final wheel/sdist from final integrated source, inspect contents including new certificates and license, verify metadata, hashes, twine check and isolated installation/representative smoke. Preliminary artifacts are not release artifacts.
7. Explicit maintainer authorization before creating a tag/release or uploading to PyPI.

## Execution requests

Use the current reference-execution.yml workflow, not the historical issue-119 trigger.

```sh
gh workflow run reference-execution.yml --repo monacofj/moeabench --ref main -f scope=certify-numeric -f revision=d8331e31dc15d26e1f9516de6b10fda0b82611c4
gh workflow run reference-execution.yml --repo monacofj/moeabench --ref main -f scope=examples -f revision=d8331e31dc15d26e1f9516de6b10fda0b82611c4
# Only after independent successful numeric execution:
# gh workflow run reference-execution.yml --repo monacofj/moeabench --ref main -f scope=certify-performance -f revision=d8331e31dc15d26e1f9516de6b10fda0b82611c4 -f numeric_run=<numeric-run-id>
```

## Publication plan (not executed)

After gates pass and authorization: confirm tag naming and PyPI project access/availability, create the approved version tag on the qualified final main commit, create GitHub Release with version notes and final wheel/sdist hashes, upload the same qualified artifacts to PyPI project moeabench, then independently verify distributed 1.0.0 and close #248. Proposed tag: v1.0.0 (verify against existing convention). Record actual release URLs and artifact identities; verify automatic deletion of the preparation branch after merge. No publication credentials are requested or stored here.


## Local results and authorized registry migration — 2026-12-08

The original candidate `d8331e31dc15d26e1f9516de6b10fda0b82611c4` passed local Podman numeric certification 814/814 (757 unit, 16 integration, 41 stability) and examples 30/30 (15 pairs). Both attempts and manifests are versioned under [evidence/release/1.0.0](../evidence/release/1.0.0/). The original numeric identity is source 8694b8c56b0f3f48c63b1e5cb6f2fb8c90261443614605d93cb49927f1f16b85, verification d7f530021e5019e62944b519b190fa38ff848c88eaf3cfeb1ef7bd10ffc1f588. No changes to those artifacts are authorized.

The maintainer subsequently authorized moving the official registry to moeabench/certifications and adapting the two affected test paths. This changes hashed source and verification inputs; the old numeric certificate is historical for the migrated candidate. Examples are unchanged and their previous execution remains functional evidence; no unrestricted replay requested. The exact new committed candidate must receive fresh local numeric certification and then separate performance certification against the unchanged baseline. Use Makefile targets locally, not the earlier hosted dispatch instructions (superseded by maintainer direction). Export matching results via make certify-export RUN=<attempt-directory>, review and commit. Do not publish or merge the draft during qualification.
