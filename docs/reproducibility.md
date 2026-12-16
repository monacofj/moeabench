<!--
SPDX-FileCopyrightText: 2026 Monaco F. J. <monaco@usp.br>
SPDX-License-Identifier: GPL-3.0-or-later
-->

# Scientific Reproducibility in MoeaBench

Scientific benchmarking requires that researchers understand how a result was
obtained and under which conditions it can be reproduced or compared with
another result. MoeaBench addresses these questions by recording the
configuration and provenance of experiments, managing their stochastic
components, and providing evidence of numerical and statistical consistency.

This document explains the rationale and the mechanisms behind those
capabilities. It starts with the researcher's experiment and then explains
how the framework's own reference behaviors are established, verified and
preserved. See the [User Guide](userguide.md) for the experiment workflow
and the [Testing Manual](test.md) for the verification commands.

## 1. Reproducibility and comparability

Suppose a researcher runs NSGA-III on DTLZ2 and measures IGD+ after a
fixed number of generations. A colleague who wants to reproduce the
result needs to know the problem, algorithm, parameter values, random
seeds, numerical environment and reference front used for the
measurement. Changing any of these may change the observed value.

There are two related, but distinct, questions:

- **Numerical reproducibility:** can the same recorded computation be
  repeated with consistent numerical results under compatible conditions?
  The comparison may require exact values or a declared numerical tolerance,
  depending on the computation.
- **Experimental comparability:** if runs produce different approximation
  fronts, can their performance still be compared meaningfully? The
  experimental design, measurement references and statistical variability
  determine how to interpret the comparison.

For example, two versions of a stochastic optimizer might follow different
trajectories after a numerical library update. Their final fronts may differ
without a material loss of optimization quality. Conversely, computations
can be numerically reproducible while the performance of an algorithm remains
poor. Establishing numerical consistency and assessing performance across
runs are therefore separate scientific questions.

## 2. Reproducing an experiment

### Preserving experimental information

MoeaBench treats an experiment as a record of what was executed.
The framework records the experimental configuration, run and component
seeds, and execution-time environment provenance. Researchers can retain
this information together with the results and calibrated RF/RS references
when available by saving the experiment:

```python
exp.save("experiment.zip")
```

The default full archive contains the serialized experiment, machine-readable
metadata and a human-readable summary. The archive records, among other
information, the MoeaBench and Python versions, dependency versions when
available, platform, execution timestamp, configuration and effective
seeds. Relevant data exports accompany the experiment when available.

This allows the researcher to restore the recorded state instead of
manually reconstructing the experiment. External implementations or inputs
that are not part of the archive may still be required. Preservation of an
experiment records the evidence needed to assess reproducibility; it does
not guarantee that another machine will produce an identical result.
Restoring saved results and rerunning the computation are different operations.
Refer to the [persistence contract](reference.md#persistence) for save/load
modes.

### Stochastic components

A random seed defines a reproducible sequence only for a given generator
and implementation. MoeaBench manages run seeds, records the effective
values and schedules distinct seeds for independent repetitions. A
researcher can set a seed when a controlled experiment calls for it.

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

Ordinary repetitions derive a new component seed from each scheduled run
seed. For a study that deliberately holds the reference directions fixed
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

### Environment verification

Identical configurations and seeds are not sufficient to establish
numerical reproducibility. Library algorithms, floating-point operations
and CPU-specific numerical kernels can change the result even when a
dependency's version number is unchanged. Small differences can propagate
through evolutionary selection.

MoeaBench distinguishes three checks, each answering a different question:

| Question | Operation | Meaning |
|---|---|---|
| Does the current environment match the developer-certified version fingerprint? | `mb.system.verify_version()` | `MATCH`, `MISMATCH` or `UNCONFIGURED`: identity of recorded versions, not numerical equivalence. |
| Do selected numerical computations reproduce the packaged references? | `mb.system.verify_stability()` | `PASSED` or `FAILED`: exact PRNG signatures and representative MOEA smoke fronts within their declared tolerances. |
| Does the current runtime match the recorded environment of this experiment? | `mb.system.verify_experiment(exp)` | `MATCH`, `MISMATCH` or `UNKNOWN`: comparison with execution-time provenance, including older archives that lack it. |

The first `exp.run()` automatically performs and caches the inexpensive
version comparison. Loading an experiment automatically compares its
recorded provenance when available. The researcher can explicitly request
the numerical checks when needed:

```python
mb.system.verify_version()
mb.system.verify_stability()
mb.system.verify_experiment(exp)  # after execution or loading
```

`exp.report()` summarizes the available states without initiating the
expensive checks. Environment changes invalidate the session stability
status; a successful stability check does not erase an archived experiment's
provenance differences. Matplotlib is outside the certified numerical
dependency manifest and is checked for functional plotting compatibility.

A different environment may pass the selected numerical checks, while
matching package versions may still yield different trajectories. In the
[controlled NSGA-III/DPF1 investigation](#numerical-runtime-investigation-issue-92),
differences in NumPy dispatch and OpenBLAS kernels were sufficient to
change the result. The controlled reference runtime reproduced the
historical front in the environments investigated, without establishing
bitwise portability across arbitrary platforms.

## 3. Experimental references and baselines

A researcher comparing experiments needs consistent measurement inputs.
For example, IGD+ values obtained using two different sampled reference
fronts may differ because of the sampling rather than because of the
optimizer. Keeping the reference fixed isolates the performance question.
The mathematical foundations and quality requirements of RFs and RSs are
described in [Reference Fronts and Sets](rf.md).

The same principle applies when verifying MoeaBench itself. An established
reference gives later versions a fixed basis for comparison. MoeaBench
distinguishes two kinds of versioned experimental baselines.

### Numerical baselines

A numerical baseline combines independent analytical expectations and
reviewed numerical results. Analytical values help detect mathematical
implementation errors; frozen results from selected fixed-seed experiments
help detect numerical drift. For instance, a distance indicator can be
checked against an independently derived value, and an optimization run
can be checked against its previously reviewed front.

The current numerical baseline consists of four frozen files in
`tests/`:

| File | How the reference is established |
| --- | --- |
| stability_reference_fronts.json | Frozen objective fronts for the recorded problem, algorithm, population size, generation count and seed. Review the smoke and basic replay cases when changing a front. |
| stability_gt_geometry_reference.json | Point counts for DTLZ2–4 and explicit reference coordinates for DTLZ8, DTLZ9 and DPF5. Preserve the DPF5 calibration record. |
| stability_reference_gt.json | For each direction between observed and reference points, take the largest nearest-neighbour Euclidean distance. Review these bounds together with the geometry and the problem-specific logic in the smoke and basic tests. |
| conventional_metric_reference_v1.json | Fixed inputs with independently derived distances, quantile comparisons and geometric volumes. See the [derivation](audits/conventional-metric-reference-v1.md) and [independent audit](../scripts/audit/verify_conventional_metric_references.py). |

These files represent different kinds of numerical evidence. Their scientific
values and tolerances are established and reviewed separately. The numerical
baseline object records their identities and preserves their bytes; a hash
establishes identity, not scientific correctness.

### Performance baselines

A performance baseline answers a different question: whether the quality
of solutions obtained by a later version remains acceptable compared with
historical performance. A single fixed-seed result cannot establish this
because of variation between independent optimization runs.

MoeaBench therefore retains an approved historical sample of performance
measurements obtained using a previously numerically certified version.
The release-checking protocol fixes the following six experiment cases:

| Case | MOP | MOEA |
|---|---|---|
| dtlz2-nsga2 | DTLZ2(M=3) | NSGA2 |
| dtlz2-nsga3 | DTLZ2(M=3) | NSGA3 |
| dtlz2-moead | DTLZ2(M=3) | MOEAD |
| dtlz7-nsga2 | DTLZ7(M=3) | NSGA2 |
| dtlz7-nsga3 | DTLZ7(M=3) | NSGA3 |
| dpf1-nsga3 | DPF1(M=3,D=2) | NSGA3 |

Each case uses population 48, 60 generations, and the 64 prespecified
seeds `424242 + 104729*i`, with `i=0,…,63`. The first reference
costs 384 algorithm runs. Exactly one 512-point objective-space
reference is frozen per MOP and bundled with its SHA-256; later
candidate versions must use those **same coordinates**, not recalculate
them from potentially changed MOP code. This is a performance
measurement input, not a new numerical-regression baseline.

The decisive indicator is IGD+ calculated by the existing public
reference-normalized implementation (smaller is better). GD+ and EMD
are stored as diagnostics and do not create extra significance tests.
Each historical observation retains the seed, objective-front size,
three scores, configurations and software/runtime provenance. Complete
solver populations are not duplicated for every certified version.

## 4. Certification

A test evaluates a verification question; a certificate records formal
evidence that a defined claim is supported by the chosen tests and their
experimental conditions. The two release-checking procedures rely on the
different baselines introduced above. They have bounded scope and do not
claim equivalence for every problem, algorithm, parameterization or
platform.

### Numerical certification

The purpose of numerical certification is to establish that a candidate
satisfies the reviewed numerical references in the controlled reference
environment. It executes the complete basic suite, checks the effective
numerical runtime and records the software, verification inputs,
environment and numerical reference hashes.

The references are not regenerated by certification. An approved numerical
baseline must match the relevant distributed source inputs. The numerical
certificate establishes the behaviors actually verified; it does not
establish the quality of stochastic optimization trajectories across seeds.

### Performance certification

Suppose that a later version produces a different approximation front for
the same seed. We may still want to know whether the difference represents
a material degradation in optimization performance. The release protocol
compares the candidate and historical performance **using paired seeds**:
each comparison uses a candidate result and its historical counterpart
from the same seed, case, budget and frozen objective-space reference.
This makes the measured change interpretable and reduces uncertainty
arising from comparing unrelated samples.

The criterion is statistical noninferiority. It asks whether the evidence
excludes deterioration beyond a predefined practically relevant margin.
A passing result does not require identical fronts or imply universal
equivalence. Failure can mean either evidence of material degradation or
insufficient evidence to establish acceptable performance.

#### Choice of performance indicator

The protocol uses **IGD+ as its single primary decision indicator**. This is a deliberate choice for this fixed release-checking experiment, not a claim that IGD+ is the best indicator for every MOEA study.

IGD+ compares the candidate approximation with a frozen reference front. It starts from the reference points and measures how far each is from the nearest candidate solution. This direction matters: if a portion of the reference front is poorly represented by the candidate, those reference points contribute larger distances. It therefore gives the test a direct signal about both proximity to the front and coverage of the sampled reference.

IGD+ also modifies the point-to-point distance to account for Pareto dominance. For minimization, only objective components in which the candidate point is worse than the reference point contribute to that distance. This gives IGD+ **weak Pareto compliance**: if one approximation set weakly dominates another, IGD+ will not assign it a worse value. The property is weak, not strict; it does not guarantee that every strict improvement receives a strictly better score. Ordinary IGD does not have this guarantee and can rank a dominated approximation more favorably in some configurations.

The choice is also practical for a repeated-seed protocol: IGD+ is a reference-front-based, lower-is-better scalar that can be evaluated consistently for every run against the same frozen front. The protocol can therefore predeclare one primary outcome across its six cases. Using one primary indicator also avoids turning several correlated metrics into separate opportunities for passing or failing after the results are observed.

This does **not** make IGD+ a complete description of solution-set quality. Its value depends on the sampling and distribution of the frozen reference front, and no single scalar captures every aspect of convergence, spread, distribution, and geometry. Hypervolume and other indicators answer related but different questions and may be preferable for other studies. The performance protocol therefore also records GD+ and EMD as diagnostic indicators. They help interpret a result, but they do not independently determine certification; the primary statistical decision remains tied to the predeclared IGD+ outcome.

The choice and its limitations follow the discussion of modified distance and weak Pareto compliance by [Ishibuchi et al. (2015)](https://ci-labo-omu.github.io/assets/paper/pdf_file/multiobjective/EMO_2015_IGD_Camera-Ready.pdf) and the empirical assessment of IGD variants by [Bezerra, López-Ibáñez, and Stützle (2017)](https://raw.githubusercontent.com/leobezerra/academia/master/data/conferences/BezLopStu2017igd.pdf).

#### Statistical decision

The design fixes the family of experiments, primary indicator, seeds,
materiality margin and error control before the results are observed.
For each case, the pilot estimates variability; an independent
confirmatory sample supplies the statistical evidence for the decision.
A noisy pilot does not authorize a favorable interpretation of
inconclusive data.

We evaluate a future candidate using the **same seed for each paired
reference and candidate score**. The first eight seeds form a pilot,
used exclusively to estimate the standard deviation of paired
differences; these measurements are excluded from the final inference.
The remaining 56 seeds form a prespecified confirmation pool.

For case `j`, define the mean degradation
`d_i = IGD+_candidate(seed_i) - IGD+_reference(seed_i)`.
The maximum materiality tolerance is fixed in advance to

```text
delta_j = max(1e-12, 0.001 * historical_mean_IGDplus_j)
```

The 0.1% relative allowance is an explicit conservative release
engineering tolerance, **not** evidence that a 10% change is
acceptable, nor a universal precision floor for unrelated scientific
metrics. The `1e-12` term addresses numerical zero.

Statistical protection is **familywise 1%** over the six IGD+ cases,
using two-sided Student-t intervals with Bonferroni correction;
each tail gets `0.01/(2*6)`. A successful numerical certification
and fixed run seeds are prerequisites, not substitutes for this
statistical check.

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

A release receives overall **`CERTIFIED` only if all six cases
pass**. Any other outcome is **`NOT_CERTIFIED`**, with the exact
cause recorded for corrective action. Statistical uncertainty
never silently permits release acceptance. An inconclusive
scientific interval is a **negative operational gate**, not a third
publication decision.

## 5. Baseline lifecycle and evidence

The framework separates routine verification, certification and the
creation of reference objects. A new numerical baseline is justified
when independently reviewed numerical reference inputs change. A new
performance baseline is justified by a separately reviewed experimental
study, for example after a scientifically established improvement in the
algorithm that should become the reference for future comparisons.

Changing a numerical baseline does not automatically require a new
performance baseline. A failed verification cannot justify replacing a
reference merely to obtain a passing result.

### Numerical baseline operations

From a complete source tree with Python 3.11 or later:

```sh
make new-numeric-baseline
```

This reads the four frozen files in `tests/`, checks their structure and
prints a full SHA-256 ID and manifest path. It runs no solver,
certification or performance measurement. Copy the full ID to the shell
variable `id`. An identical set returns UNCHANGED and retains its
original creation record.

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

#### Storage and identity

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

### Certification and performance baseline operations

The local reference procedures are invoked explicitly:

```sh
make certify-numeric
make certify-performance
make new-performance-baseline
```

The first two issue formal numerical and statistical evidence when their
respective criteria are satisfied. The third generates a candidate historical
sample from a separately justified and reviewed experimental plan. It
requires independent approval before adoption. `make test-performance`
uses the same statistical procedure as performance certification but
produces a diagnostic report rather than a certificate.

For local performance certification and performance baseline creation,
MoeaBench uses the latest successful local numerical certification by default,
subject to applicability. An explicit `NUMERIC_RUN` overrides this
selection and must identify the applicable successful numerical
certification's artifacts directory:

```sh
make certify-performance NUMERIC_RUN="$numeric_artifacts"
make new-performance-baseline NUMERIC_RUN="$numeric_artifacts"
```

After successful local numerical certification and evidence snapshot, the
runner atomically updates the locator
`$XDG_STATE_HOME/moeabench/testing/latest-numeric-certification` (default
state root: `$HOME/.local/state`). Ordinary tests do not update it; failure
preserves the last successful locator. Missing, empty, malformed, damaged
or incompatible evidence is rejected. The runner neither falls back to
older evidence nor launches a certification automatically. The locator
is not itself a certificate or a scientific identity. Evidence integrity
and compatibility checks remain mandatory.

### Preserving the evidence

The numerical certification archives a small per-version JSON
containing the version/environment snapshot, source revision,
the **hashes** of existing frozen regression fixtures, and the
certification evidence. There is **no copied population/front archive
per version**. The canonical numerical regression tests and their
original fixtures are preserved.

The versioned directory `moeabench/certifications/<version>/`
contains the compact numerical certificate and, where approved,
the historical performance reference or a performance comparison
certificate. `mb.system.certification_history()` lists the records.
`mb.system.matching_certified_environments()` identifies identical
*dependency-version fingerprints*; it does not claim numerical
equivalence without an actual numerical comparison.


A future result that differs from the current version cannot be
declared numerically equal to an older version based on hashes or
version numbers alone.

### Handling failed verification

A numerical replay mismatch blocks numerical certification. Investigate
the effective runtime, independent expectations, component seeds and
reference requirements before considering a reference change.

A performance failure means either a statistically established material
mean regression or insufficient evidence or power to demonstrate
acceptable performance. Both block certification; the recorded reason
guides the investigation. A `NOT_CERTIFIED` result must not regenerate or
overwrite the historical reference.

No operation automatically renews or substitutes an approved baseline.
Candidate creation, approval and verification are separate activities.
The [Testing Manual](test.md) describes the complete verification workflow
and execution requirements.

## 6. Recorded evidence and technical details

The following records illustrate the scientific evidence underlying the
current mechanisms. They retain their original experimental scope;
historical commands and results are not general statements of current
release status.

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
certification reproduced that prerequisite exactly. See the
[testing manual](test.md) for the current verification workflow and release safeguards.

The original historical `--certify` command did not itself inspect CPU/BLAS
dispatch; the explicit preflight was required for that profile. Current
certification procedures are described in [Section 4](#4-certification). A version label
must not be edited to substitute evidence for a different candidate. Neither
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
auditable events. For completeness, the lower-level Python interface used
for explicit reference and output paths is illustrated below. The first
recording example refers to the inaugural operation; it must not be used
to overwrite the approved historical reference.

```bash
# Certify the current developer numerical environment; never changes a
# historical solver front, mathematical oracle or performance baseline.
python test.py --certify-numeric

# One-time, explicitly authorized recording of the inaugural 0.18.0
# historical reference. The output is CANDIDATE until independently reviewed.
python test.py --record-performance-baseline \
  --output moeabench/certifications/0.18.0/performance-reference.json

# On a later candidate version, compare with the approved historical
# reference. The output is CERTIFIED or NOT_CERTIFIED, and is immutable.
python test.py --certify-performance \
  --reference moeabench/certifications/0.18.0/performance-reference.json \
  --output moeabench/certifications/1.0.0/performance-vs-0.18.0.json
```
