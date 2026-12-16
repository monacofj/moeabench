<!--
SPDX-FileCopyrightText: 2026 Monaco F. J. <monaco@usp.br>
SPDX-License-Identifier: GPL-3.0-or-later
-->

# Scientific Reproducibility in MoeaBench

Reproducibility is a pillar of computational research. MoeaBench aims to make reproducibility claims auditable by recording provenance, explicitly checking reference numerical behaviors, and identifying environmental mismatches. The framework does not guarantee exact replay across arbitrary platforms or library updates.

MoeaBench distinguishes numerical reproducibility of selected computations
from statistical comparability of stochastic optimization results. Recorded
provenance, controlled runtime checks, reviewed numerical baselines and
approved historical performance samples provide complementary evidence.
A numerical baseline stores reviewed numerical reference components; a
performance baseline stores a frozen sample from a previously numerically
certified version. A certificate records the outcome of a separate
verification procedure. See the [testing manual](test.md) for the workflow
and [Reference Fronts and Sets](rf.md) for mathematical reference generation
and quality assessment.

## 1. Experimental reproducibility

### Bit-for-bit stability as a testable goal

For many multi-objective optimization experiments, a "statistically similar" result is not enough; researchers often require exact bit-for-bit identity between the original run and the validation audit. 

#### Why is this difficult?
Standard pseudo-random number generators (PRNGs) evolve. As libraries like NumPy and Python optimize their underlying algorithms (e.g., transitioning from Mersenne Twister to PCG64), the exact sequence of numbers generated from a fixed seed may change.

### Reproducibility mechanisms

MoeaBench employs complementary mechanisms to improve reproducibility and detect drift:

#### Local RNG state for Algorithms
To prevent interference between parallel experiments or global state side effects, MoeaBench MOEAs (like `NSGA2deap`) utilize **localized generator instances** (e.g., `random.Random(seed)`).
- **Rationale**: Relying on the global `random.seed()` is vulnerable to other libraries or user scripts altering the global state mid-execution. Localized state ensures that each algorithm instance is an isolated, deterministic unit.

#### Deterministic Component Seeds

Some algorithms contain multiple independent stochastic components. MoeaBench
retains one universal run seed and derives internal component seeds from the run
seed plus a stable, namespaced component identifier. The SHA-256 derivation is
stateless: it does not consume the evolutionary RNG, and adding or reordering
other components does not change an existing component's seed.

NSGA-III uses this policy for energy reference directions:

```python
algorithm = mb.moeas.NSGA3(seed=42)
```

The evolutionary process receives `42`; the reference-direction component
receives a distinct deterministic value recorded on the completed run:

```python
run.seed
# 42

run.component_seeds
# {'nsga3.reference_directions': 286848756}
```

Ordinary repetitions derive new component seeds from each scheduled run seed.
To isolate the evolutionary effect while reusing exactly the same directions,
set the NSGA-III-specific constructor keyword:

```python
algorithm = mb.moeas.NSGA3(seed=42, ref_dirs_seed=7)
```

`ref_dirs_seed=None` restores automatic derivation. A fixed override changes
the reference directions without changing the seed passed to the evolutionary
process; the resulting trajectory may nevertheless change because NSGA-III uses
those directions during selection. Component seeds are included in experiment
reports, persisted archives, and `metadata.json`.

#### Environment Metadata Capture
- Python version
- NumPy version
- MoeaBench version
- Platform (OS and architecture)
- Generation timestamp

This information is retained with experimental metadata and helps auditors reconstruct the recorded environment; it does not establish bitwise equivalence.

### Best practices for researchers

To strengthen the evidence for reproducibility in scientific articles, follow these guidelines:

1.  **Always Record Seeds**: Use the `seed` parameter in all MOEA and Experiment initializations.
    For controlled NSGA-III studies, also report the effective value from
    `run.component_seeds` or preserve the experiment archive.
2.  **Save the Environment**: Include a `requirements.txt` or `environment.yml` that specifies the exact version of Python and NumPy used.
3.  **Persist Reference Fronts**: While MoeaBench provides analytical PF functions, using fixed external reference files ensures that any future changes to analytical MOP definitions don't invalidate your historical baselines.

## 2. Environment verification

MoeaBench separates environment identity, numerical stability and experimental quality.

- `mb.system.verify_version()` compares the current runtime with the developer-certified dependency manifest. The first `exp.run()` performs the comparison automatically and caches the result; it does not automatically run expensive numerical tests.
- `mb.system.verify_stability()` explicitly tests Python/NumPy PRNG signatures (exact) and stored MOEA smoke fronts (tight numerical tolerances). Passing is evidence for these tested behaviors only, **not** proof that every experiment will replay bit-for-bit.
- `mb.system.verify_experiment(exp)` compares current versions with execution-time provenance attached to an experiment. `exp.load()` performs this comparison automatically when provenance is present. Older archives without provenance are reported as UNKNOWN, not MATCH.
- `exp.report()` summarizes these three states without initiating expensive tests or producing repeated warnings.
- Environment changes invalidate session stability certification. Even after numerical checks pass, experiment provenance differences remain visible.

### What the results establish

Version status (`MATCH`, `MISMATCH`, `UNCONFIGURED`) describes identity
relative to the bundled reference; it does not establish numerical parity.
The explicitly requested stability result (`PASSED` or `FAILED`) covers
only packaged PRNG signatures and representative MOEA fronts.
Experiment provenance (`MATCH`, `MISMATCH`, `UNKNOWN`) independently
describes whether an archived experiment was executed under the current
version fingerprint.

```python
import moeabench as mb

mb.system.verify_version()
mb.system.verify_stability()
mb.system.verify_experiment(exp)  # after execution or loading
```

A different environment may pass numerical checks, and matching dependency
versions can still yield diverging optimization trajectories. Earlier
NSGA-III/DPF1 experiments detected `1e-15`-scale drift in reference directions,
and an isolated rounding experiment produced matching trajectories. The
production wrapper still does **not** round directions. Follow-up controlled
tests identified differences in NumPy SBX `power` dispatch and in OpenBLAS
selection/normalization kernels as causes of the **observed regression**;
the controlled reference profile described below reproduced the original
front. This result does not establish bitwise portability of all problems.
See the controlled runtime investigation below.

Matplotlib remains outside the certified numerical dependency manifest;
functional plotting compatibility is tested in the integration suite.

### Controlled numerical reference runtime investigation (issue #92)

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
certification procedures are described in Sections 5 and 6. A version label
must not be edited to substitute evidence for a different candidate. Neither
the 0.18.0 certification nor this version record constitutes an independently
reviewed statistical performance baseline.

## 3. Numerical baselines

From a complete source tree with Python 3.11 or later, run

```sh
make new-numeric-baseline
```

This reads the four frozen files in `tests/`, checks their structure and prints
a full SHA-256 ID and manifest path. It runs no solver, certification or
performance measurement. Copy the full ID into the shell variable `id` below.
An identical set returns UNCHANGED and retains the original creation record.

### What the initial baseline contains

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

### Change one component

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

### Evaluate, review and select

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

### Storage and identity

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

## 4. Performance baselines

Create a candidate historical sample explicitly with:

```sh
make new-performance-baseline
```

The numerical certification prerequisite and evidence selection are shared
with performance certification (see Section 6). A separately justified and
reviewed experimental plan is required. The new sample remains a candidate
until independently reviewed and approved.

### Fixed family of six experiments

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

## 5. Numerical certification

Run `make certify-numeric` to execute the complete basic suite in the
controlled reference environment. A successful numerical certification records
the verified software, verification inputs, environment and numerical reference
hashes. Certification does not regenerate the references. An explicit approved
numerical baseline must match the distributed source inputs as described in
Section 3. See [Environment verification](#2-environment-verification)
for environment and provenance requirements.

## 6. Performance certification

Run `make certify-performance` to compare a candidate against the approved
historical sample. The ordinary `make test-performance` operation uses
the same statistical procedure but returns a diagnostic report rather than
a certificate.

### Selecting numerical certification evidence

Local performance certification and performance baseline creation require
applicable successful numerical certification evidence. Both use the latest
successful local numerical certification by default. An explicit
`NUMERIC_RUN` overrides that selection and must identify the artifacts
directory of an applicable successful numerical certification:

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

### Why IGD+ is the primary indicator

The protocol uses **IGD+ as its single primary decision indicator**. This is a deliberate choice for this fixed release-checking experiment, not a claim that IGD+ is the best indicator for every MOEA study.

IGD+ compares the candidate approximation with a frozen reference front. It starts from the reference points and measures how far each is from the nearest candidate solution. This direction matters: if a portion of the reference front is poorly represented by the candidate, those reference points contribute larger distances. It therefore gives the test a direct signal about both proximity to the front and coverage of the sampled reference.

IGD+ also modifies the point-to-point distance to account for Pareto dominance. For minimization, only objective components in which the candidate point is worse than the reference point contribute to that distance. This gives IGD+ **weak Pareto compliance**: if one approximation set weakly dominates another, IGD+ will not assign it a worse value. The property is weak, not strict; it does not guarantee that every strict improvement receives a strictly better score. Ordinary IGD does not have this guarantee and can rank a dominated approximation more favorably in some configurations.

The choice is also practical for a repeated-seed protocol: IGD+ is a reference-front-based, lower-is-better scalar that can be evaluated consistently for every run against the same frozen front. The protocol can therefore predeclare one primary outcome across its six cases. Using one primary indicator also avoids turning several correlated metrics into separate opportunities for passing or failing after the results are observed.

This does **not** make IGD+ a complete description of solution-set quality. Its value depends on the sampling and distribution of the frozen reference front, and no single scalar captures every aspect of convergence, spread, distribution, and geometry. Hypervolume and other indicators answer related but different questions and may be preferable for other studies. The performance protocol therefore also records GD+ and EMD as diagnostic indicators. They help interpret a result, but they do not independently determine certification; the primary statistical decision remains tied to the predeclared IGD+ outcome.

The choice and its limitations follow the discussion of modified distance and weak Pareto compliance by [Ishibuchi et al. (2015)](https://ci-labo-omu.github.io/assets/paper/pdf_file/multiobjective/EMO_2015_IGD_Camera-Ready.pdf) and the empirical assessment of IGD variants by [Bezerra, López-Ibáñez, and Stützle (2017)](https://raw.githubusercontent.com/leobezerra/academia/master/data/conferences/BezLopStu2017igd.pdf).

### Statistical decision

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

### Direct Python operations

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

The three operations are independent. **No command automatically renews
or substitutes an approved reference.** Creating a candidate reference
does not certify its performance; no earlier release exists for that
comparison. An independently reviewed candidate is explicitly marked
`APPROVED` and committed. Failed validation leaves the reference
unchanged.

## 7. Baseline lifecycle and evidence

### Historical records and numerical references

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

For the first historical reference, the algorithm source revision is
the previously numerically certified 0.18.0 commit. Reference
creation and its approval are separately auditable Git events.
A future result that differs from the current version cannot be
declared numerically equal to an older version based on hashes or
version numbers alone.

### When a test fails

A numerical replay mismatch blocks `--certify-numeric`. Preserve the
original expected results, inspect the runtime preflight, oracle,
component seeds and reference requirements; **never refresh a historical
regression fixture just to make CI pass**.

A performance failure means either a statistically established
material mean regression or insufficient evidence/power to
demonstrate acceptable performance. Both block certification;
the detailed reason determines whether to debug an actual change
or investigate the study's precision and variability. A
`NOT_CERTIFIED` result must not regenerate or overwrite its
reference. A genuinely new scientific baseline requires a
separate explicitly authorized and reviewed decision.

The inaugural 0.18.0 performance reference is now **technically approved**
after the [independent provenance and 18-replay audit](https://github.com/monacofj/moeabench/actions/runs/44409693329).
The audit verified all 384 observations, exact reference artifact SHA,
objective-reference hashes, source/runtime profile and independent solver
replays. The approval record states its automated technical scope; it
makes no claim that the maintainer personally inspected every result.
The historical experimental implementations remain recoverable in Git
history; the public interface now has a single certification protocol.
