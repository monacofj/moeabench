<!--
SPDX-FileCopyrightText: 2026 Monaco F. J. <monaco@usp.br>
SPDX-License-Identifier: GPL-3.0-or-later
-->

# Scientific Reproducibility in MoeaBench

This document complements the [Testing Manual](test.md) by specifying the
mechanisms, experimental designs and evidence underlying scientific
reproducibility and comparability in MoeaBench. The rationale, verification
workflow and command summary are given in that manual.

## 1. Experiment provenance and stochastic components

### Experiment archives

MoeaBench attaches execution-time provenance to the experiment rather than
requiring the researcher to reconstruct it manually. The default full archive
created with `exp.save("experiment.zip")` contains the serialized experiment
state, machine-readable `metadata.json` and a human-readable summary.
The recorded information includes dependency versions when available,
Python and platform information, MoeaBench version, execution timestamp,
experimental configuration and effective run and component seeds. Calibrated
RF/RS references are retained when present.

Restoring the stored state requires available external implementations and
inputs on which the experiment depends. The [persistence contract](reference.md#persistence)
specifies the save/load modes and archive contents.

### Stochastic components

A random seed defines a reproducible sequence only for a given generator
and implementation. MoeaBench records the effective run seed and permits an explicit seed
when the experimental design calls for it.

Algorithms using localized generator instances (for example,
`random.Random(seed)` in NSGA2deap) avoid depending on the global random
state of unrelated scripts or libraries. An algorithm can also contain
multiple stochastic components whose sequences should remain separate.

MoeaBench derives seeds for registered components from the run seed and
a stable, namespaced component identifier. The SHA-256 derivation is
stateless: it does not consume the evolutionary generator's sequence, and
adding or reordering registered components does not change an existing
component's derived seed.

For example, consider NSGA-III:

```python
algorithm = mb.moeas.NSGA3(seed=42)
```

After executing a run with this algorithm and base seed, the researcher
can inspect the effective seeds on the completed run:

```python
run.seed
# 42

run.component_seeds
# {'nsga3.reference_directions': 286848756}
```

Component seeds are derived separately for each scheduled run. For a study that deliberately holds the reference directions fixed
while varying the evolutionary seed, NSGA-III also provides an explicit
override:

```python
algorithm = mb.moeas.NSGA3(seed=42, ref_dirs_seed=7)
```

`ref_dirs_seed=None` restores automatic derivation. Changing only the
reference-direction seed leaves the evolutionary seed unchanged, but
may change the resulting trajectory because selection uses the directions.
The effective seeds are included in reports, persisted archives and
`metadata.json`.

## 2. Interpreting runtime evidence

### Environment verification

MoeaBench exposes the following distinct status values:

| Operation | Status | Interpretation |
|---|---|---|
| `mb.system.verify_version()` | `MATCH`, `MISMATCH`, `UNCONFIGURED` | Agreement of the current dependency-version fingerprint with the developer-certified manifest. |
| `mb.system.verify_stability()` | `PASSED`, `FAILED` | Exact PRNG signatures and representative MOEA smoke fronts within their declared numerical tolerances. |
| `mb.system.verify_experiment(exp)` | `MATCH`, `MISMATCH`, `UNKNOWN` | Agreement with the experiment's recorded execution-time fingerprint. |

The first `exp.run()` performs and caches the inexpensive version comparison.
`exp.report()` summarizes the available states without initiating expensive
tests or generating repeated warnings. Session stability status is invalidated
by changes to the environment. A successful stability check does not change
the provenance status of an archived experiment.

Matplotlib lies outside the certified numerical dependency manifest; functional
plotting compatibility is checked in the integration suite.

The underlying native numerical dispatch and the effective OpenBLAS kernel
are examined separately from package-version identity. The
[controlled runtime investigation](#numerical-runtime-investigation-issue-92)
documents the specific profile and evidence that motivated these checks.

## 3. Reference components

### Numerical baselines

The numerical baseline object identifies four frozen files in `tests/`.
Each component supplies a distinct reference:

| File | How the reference is established |
| --- | --- |
| stability_reference_fronts.json | Frozen objective fronts for the recorded problem, algorithm, population size, generation count and seed. Review the smoke and basic replay cases when changing a front. |
| stability_gt_geometry_reference.json | Point counts for DTLZ2–4 and explicit reference coordinates for DTLZ8, DTLZ9 and DPF5. Preserve the DPF5 calibration record. |
| stability_reference_gt.json | For each direction between observed and reference points, take the largest nearest-neighbour Euclidean distance. Review these bounds together with the geometry and the problem-specific logic in the smoke and basic tests. |
| conventional_metric_reference_v1.json | Fixed inputs with independently derived distances, quantile comparisons and geometric volumes. See the [derivation](audits/conventional-metric-reference-v1.md) and [independent audit](../scripts/audit/verify_conventional_metric_references.py). |

The [numerical baseline identity record](#numerical-baseline-identity) identifies
the original 1.0.0 fixture set; changes to the component bytes are tracked
independently of the software and runtime identities.

### Performance baselines

The six predeclared cases used in the performance protocol are:

| Case | MOP | MOEA |
|---|---|---|
| dtlz2-nsga2 | DTLZ2(M=3) | NSGA2 |
| dtlz2-nsga3 | DTLZ2(M=3) | NSGA3 |
| dtlz2-moead | DTLZ2(M=3) | MOEAD |
| dtlz7-nsga2 | DTLZ7(M=3) | NSGA2 |
| dtlz7-nsga3 | DTLZ7(M=3) | NSGA3 |
| dpf1-nsga3 | DPF1(M=3,D=2) | NSGA3 |

Population size is 48 and the budget is 60 generations. The seed schedule
is `424242 + 104729*i`, with `i=0,…,63`. The complete inaugural study
consists of 384 algorithm runs. Exactly one 512-point objective-space
reference is frozen per MOP and bundled with its SHA-256; later
candidate versions must use those **same coordinates**, not recalculate
them from potentially changed MOP code. This is a performance
measurement input, not a new numerical-regression baseline.

The reference-normalized implementation of IGD+ is used consistently
for every observation. Each historical observation retains the seed,
objective-front size, IGD+, GD+, EMD, configurations and software/runtime
provenance. Complete
solver populations are not duplicated for every certified version.

## 4. Statistical decision procedure

### Performance certification

#### IGD+ distance and interpretation

For each reference point, IGD+ measures the distance to its nearest
candidate solution using a modified point-to-point distance. For
minimization, a candidate objective component contributes only when it is
worse than the corresponding reference component. Thus an improvement
in an objective is not penalized as a distance from the reference.
Ordinary IGD does not have this dominance-aware property and may assign
a better score to a dominated set in some configurations.

The compliance property is weak: it does not guarantee that every strict
Pareto improvement receives a strictly better score. The frozen sampling
of the reference front also determines the relative contribution of its
different regions. Consequently, the interpretation is conditional on
that sampling, and the protocol uses one fixed reference per MOP.

The choice of IGD+ for the primary decision and the limitations of this
class of indicators are discussed by
[Ishibuchi et al. (2015)](https://ci-labo-omu.github.io/assets/paper/pdf_file/multiobjective/EMO_2015_IGD_Camera-Ready.pdf)
and [Bezerra, López-Ibáñez, and Stützle (2017)](https://raw.githubusercontent.com/leobezerra/academia/master/data/conferences/BezLopStu2017igd.pdf).

#### Statistical acceptance criteria

The pilot estimates the standard deviation of paired differences. The
56 seeds outside the pilot constitute the prespecified confirmation pool.

For case `j`, define the paired difference
`d_i = IGD+_candidate(seed_i) - IGD+_reference(seed_i)`.
The mean of these differences estimates the mean degradation.
The maximum materiality tolerance is fixed in advance to

```text
delta_j = max(1e-12, 0.001 * historical_mean_IGDplus_j)
```

The 0.1% relative allowance is a conservative release engineering
tolerance specific to this protocol. The `1e-12` term addresses numerical zero.

Statistical protection is **familywise 1%** over the six IGD+ cases,
using two-sided Student-t intervals with Bonferroni correction;
each tail gets `0.01/(2*6)`.

The separate eight-pair pilot supports a noncentral Student-t
sample-size calculation targeting **95% probability of establishing
noninferiority when the true mean change is zero**. The selected number
of confirmatory pairs is between eight and 56. If 56 pairs cannot
meet the planning target, the outcome is `NOT_CERTIFIED` with reason
`INSUFFICIENT_POWER`. A pilot estimate is uncertain, so the 95%
figure is a model-based planning target, not a guarantee.

For each case with adequate planned sample size, compute the
simultaneous confidence interval `[L,U]` on the mean paired change:

| Statistical evidence | Case decision |
|---|---|
| `U < delta` | `CERTIFIED` (evidence of acceptable performance) |
| `L > delta` | `NOT_CERTIFIED` (`REGRESSION_DETECTED`) |
| Otherwise | `NOT_CERTIFIED` (`INSUFFICIENT_EVIDENCE`) |

The three reason codes distinguish an observed material regression from
insufficient statistical evidence, including inadequate planned power.

## 5. Baseline lifecycle and evidence

The ordinary commands are summarized in the [Testing Manual](test.md#33-verification-commands).
The following describes the additional input, storage and evidence contracts.

### Numerical baseline objects

From a complete source tree with Python 3.11 or later, creation checks the
four component files, prints their full SHA-256 ID and manifest path, and
returns UNCHANGED for an identical set, preserving the original creation
record. Use the returned ID as `id` below.

Prepare a directory containing only the revised JSON files, using the
filenames above. For instance, after independently deriving an additional
metric case, place the complete revised conventional_metric_reference_v1.json
in that directory. The revised file is supplied in full.

```sh
make new-numeric-baseline BASELINE="$id" INPUT=/path/to/revised
```

With INPUT, omitted files come from the specified parent, then the local
selection if no parent is specified, or the source tree on first use.
Without INPUT the entire source tree fixture set is compared with the parent.
The four logical paths are fixed in v1. Adding a fifth component requires
a coordinated change to the certification contract.

An explicit `BASELINE` diagnostic uses a temporary source copy and runs the
basic numerical stability scope with the selected component bytes in the
caller's active Python environment. It requires no Git and
produces no signed receipt. `BASELINE=current` selects the local choice for
diagnosis.

The approval `REVIEW` value is a local attestation by the operator; reviewer
identity is not authenticated by the tool. Selecting an approved baseline
does not modify distributed fixtures. A replacement selected for ordinary
reference execution must match the authorized committed source inputs byte
for byte. Select a previously approved ID to revert the local choice.

Ordinary numerical reference execution and certification reject a baseline
whose bytes differ from the committed execution snapshot. Certification
also accepts an explicit approved `BASELINE`. In the absence of a local
selection or explicit ID, the canonical workflow continues unchanged.
Local selection does not configure CI or other machines. Direct Python
invocation uses the source files.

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

### Numerical certification evidence selection

After successful local numerical certification and evidence snapshot, the
runner atomically updates the locator
`$XDG_STATE_HOME/moeabench/testing/latest-numeric-certification` (default
state root: `$HOME/.local/state`). Ordinary tests do not update it; failure
preserves the last successful locator. Missing, empty, malformed, damaged
or incompatible evidence is rejected. The runner neither falls back to
older evidence nor launches a certification automatically. The locator
is not itself a certificate or a scientific identity. Evidence integrity
and compatibility checks remain mandatory.

An explicit `NUMERIC_RUN`, as described in the testing manual, identifies
the artifacts directory of an applicable successful numerical certification.
The same locator and integrity requirements apply to performance baseline
creation and performance certification.

### Certificate registry

The numerical certification archives a small per-version JSON
containing the version/environment snapshot, source revision,
the **hashes** of existing frozen regression fixtures, and the
certification evidence. There is **no copied population/front archive
per version**.

The versioned directory `moeabench/certifications/<version>/`
contains the compact numerical certificate and, where approved,
the historical performance reference or a performance comparison
certificate. `mb.system.certification_history()` lists the records.
`mb.system.matching_certified_environments()` identifies identical
*dependency-version fingerprints*; it does not claim numerical
equivalence without an actual numerical comparison.

## 6. Recorded evidence and technical details

These source-bound records give the derivation, configurations and evidence
behind the mechanisms above. Their results concern the particular historical
candidates indicated.

### Numerical runtime investigation (issue #92)

The numerical **basic** suite uses frozen reference fronts. Its NSGA-III/DPF1
case is sensitive to low-level `numpy.power` dispatch in pymoo's SBX operator
and to the OpenBLAS core used during NSGA-III survival/normalization.
Python, NumPy, SciPy and pymoo version identity alone did not reproduce the
frozen result across different GitHub Actions hosts.

The [issue #92 controlled CI experiment](https://github.com/monacofj/moeabench/actions/runs/44340186293)
reproduced the exact historical three-point NSGA-III/DPF1 front, **without any
regression or solver code change**, under both Ubuntu 22.04 and 24.04 when
the numerical reference jobs used this **Linux/x86_64 reference profile**:

```bash
export NPY_DISABLE_CPU_FEATURES=X86_V4
export OPENBLAS_CORETYPE=HASWELL
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# After installing the dependencies pinned by the reference CI and threadpoolctl:
python scripts/check_numerical_reference_runtime.py
python test.py --numeric-stability --basic
```

The preflight checks the **actual** NumPy float64 power dispatch
(`baseline(X86_V2)`), OpenBLAS kernel (`Haswell`), and thread count, not
merely the requested environment variable strings. Its failure means the
host cannot claim equivalence with the tested reference profile.

The historical reference CI used this profile. The current controlled
reference environment is described in the [testing manual](test.md); direct
Python invocation remains available for ordinary diagnostic feedback. The
regular [unit-contract workflow](https://github.com/monacofj/moeabench/actions/runs/44341867393)
and [stability-separation workflow](https://github.com/monacofj/moeabench/actions/runs/44341867318)
each passed **41/41 basic numerical regression cases** after applying the
profile, as well as their unit/contract/integration jobs. This is a
**reproducibility profile for reference verification**, not an instruction to
change all user computations or proof of bitwise portability across arbitrary
hardware, BLAS builds and operating systems. A user running outside this
profile may still run experiments, but matching package versions alone
must not be interpreted as numerical equivalence.

The historical numerical regression fronts remained unchanged. The
developer-certified environment manifest was updated for the
intermediate **0.18.0 candidate** by executing both the complete
`--basic` suite and the actual `--certify` rerun successfully in the
designated reference profile: **389/389** tests passed in each run.
See [certification evidence #106](https://github.com/monacofj/moeabench/actions/runs/44351880965).
The previous 0.16.1 manifest remains recoverable in Git history.

The original certification attempt failed on **missing integration
example archives**, correctly blocking a manifest update. The ordinary
unit-contract CI generates `example_full_exp1.zip` and
`example_full_exp2.zip` before integration; the successful
certification reproduced that prerequisite exactly.

The original historical `--certify` command did not itself inspect CPU/BLAS
dispatch; the explicit preflight was required for that profile. See the [testing manual](test.md) for the current procedure. Neither
the 0.18.0 certification nor this version record constitutes an independently
reviewed statistical performance baseline.

### Numerical baseline identity

The original 1.0.0 certificate map gives ID
`e759bbf3db2d011340f6b934eea7fac813b1ba1873910341e19c7c6882d8b8e5`.
Run `python3 tests/runner/check_numeric_baseline.py` to check the lifecycle
and compare the original inputs against the [recorded evidence](../evidence/release/1.0.0/certify-numeric-current/artifacts/numeric-certificate.json).
The comparison covers fixture bytes only. Source, verification and runtime
compatibility remain separate requirements.

### Historical performance reference

The inaugural 0.18.0 performance reference is now **technically approved**
after the [independent provenance and 18-replay audit](https://github.com/monacofj/moeabench/actions/runs/44409693329).
The audit verified all 384 observations, exact reference artifact SHA,
objective-reference hashes, source/runtime profile and independent solver
replays. The approval record states its automated technical scope; it
makes no claim that the maintainer personally inspected every result.
The historical experimental implementations remain recoverable in Git
history; the public interface now has a single certification protocol.

The inaugural historical reference used the previously numerically certified
0.18.0 source revision. Reference creation and approval were separately
auditable events. The recording command used at the time is retired. The
current lower-level interface is illustrated below. Generate a new candidate
baseline only for a separately authorized study; never overwrite the approved
historical reference. See [Testing](test.md) for the reference-environment
commands and evidence prerequisites.

```bash
# Certify the current developer numerical environment; never changes a
# historical solver front, mathematical oracle or performance baseline.
python test.py --certify-numeric

# Optional: record a separately authorized candidate for independent review.
# Requires a matching successful numerical certificate and a new output path.
python test.py --new-performance-baseline \
  --output candidate-performance-reference.json

# On a later candidate version, compare with the approved historical
# reference. The output is CERTIFIED or NOT_CERTIFIED, and is immutable.
python test.py --certify-performance \
  --reference moeabench/certifications/0.18.0/performance-reference.json \
  --output candidate-performance-certificate.json
```
