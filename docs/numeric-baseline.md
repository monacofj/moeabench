<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# Numerical baselines

From a complete source tree with Python 3.11 or later, run

```sh
make new-numeric-baseline
```

This reads the four frozen files in `tests/`, checks their structure and prints
a full SHA-256 ID and manifest path. It runs no solver, certification or
performance measurement. Copy the full ID into the shell variable `id` below.
An identical set returns UNCHANGED and retains the original creation record.

## What the initial baseline contains

| File | How the reference is established |
| --- | --- |
| stability_reference_fronts.json | Frozen objective fronts for the recorded problem, algorithm, population size, generation count and seed. Review the smoke and basic replay cases when changing a front. |
| stability_gt_geometry_reference.json | Point counts for DTLZ2–4 and explicit reference coordinates for DTLZ8, DTLZ9 and DPF5. Preserve the DPF5 calibration record. |
| stability_reference_gt.json | For each direction between observed and reference points, take the largest nearest-neighbour Euclidean distance. Review these bounds together with the geometry and the problem-specific logic in the smoke and basic tests. |
| conventional_metric_reference_v1.json | Fixed inputs with independently derived distances, quantile comparisons and geometric volumes. See the [derivation](audits/conventional-metric-reference-v1.md) and [independent audit](../scripts/audit/verify_conventional_metric_references.py). |

The original 1.0.0 certificate map gives ID
`e759bbf3db2d011340f6b934eea7fac813b1ba1873910341e19c7c6882d8b8e5`.
Run `python3 tests/runner/check_numeric_baseline.py` to check the lifecycle
and compare the original inputs against the [recorded evidence](../evidence/release/1.0.0/certify-numeric-current/artifacts/numeric-certificate.json).
The comparison covers fixture bytes only. Source, verification and runtime
compatibility remain separate requirements.

## Change one component

Prepare a directory containing only the revised JSON files, using the
filenames above. For instance, after independently deriving an additional
metric case, place the complete revised conventional_metric_reference_v1.json
in that directory. Preserve existing cases and review the scientific derivation.
Never copy failing observations into expected values to clear a failure.

```sh
make new-numeric-baseline BASELINE="$id" INPUT=/path/to/revised
```

With INPUT, omitted files come from the specified parent, then the local
selection if no parent is specified, or the source tree on first use.
Without INPUT the entire source tree fixture set is compared with the parent.
The four logical paths are fixed in v1. Adding a fifth component requires
a coordinated change to the certification contract.

## Evaluate, review and select

Set `candidate` to the new full ID. In a prepared Python environment, run

```sh
make test-numeric BASELINE="$candidate"
```

An explicit BASELINE requests a local diagnostic in a temporary copy.
It runs `python3 test.py --numeric-stability --basic` with the selected bytes.
It requires no Git, produces no signed receipt and uses the caller's Python
environment and resources. Use `BASELINE=current` to diagnose the local selection.

After independent scientific review, the maintainer can record its reference
and separately select the approved object for this local state directory.

```sh
make approve-numeric-baseline BASELINE="$candidate" REVIEW="$review_reference"
make select-numeric-baseline BASELINE="$candidate"
```

The review reference is a local attestation by the operator. The tool does
not authenticate reviewers. Selection never edits distributed fixtures.
Only select a replacement for routine use once the authorized source inputs
match. To switch back, select the previous approved ID.

Ordinary `make test-numeric` and `make certify-numeric` retain the existing
bounded runner and its Git snapshot. A local selection must match that
snapshot byte for byte. Certification also accepts an explicit approved
BASELINE and rejects mismatches. Without a selection or ID, the established
canonical workflow continues unchanged. Local selection does not configure
CI or other machines. Direct invocation of test.py uses the source files.
A passing diagnostic confers no approval or certificate.

## Storage and identity

Under `$XDG_STATE_HOME/moeabench/baselines/numeric` (default
`~/.local/state/moeabench/baselines/numeric`), manifests and approvals use
the full ID, components use their byte hashes, and current.json records the
local choice. Preserve this directory to retain historical objects.
The ID hashes the sorted compact ASCII JSON map from source-relative paths
to lowercase SHA-256 digests, with no trailing newline. Even whitespace in
a component changes its digest. Each manifest lists every component.
Reading a child requires no parent manifest. The creation time, parent and
content identities of the assembling source tree are provenance only.
They do not establish the scientific correctness or original generation
environment of externally supplied data.
