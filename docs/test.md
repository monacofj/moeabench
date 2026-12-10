<!--
SPDX-FileCopyrightText: 2026 Monaco F. J. <monaco@usp.br>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Testing MoeaBench: a practical tutorial

> **Current transport (2026-12-07):** local execution does not publish to GitHub or create evidence branches. Run `make test-publish RUN=<attempt-directory>` to export a valid signed ordinary receipt into `evidence/receipts/<scope>/`, then review and commit it normally. `PUBLISH=1` opts into local export after successful signing; the default is `PUBLISH=0`. Certification and research outputs remain in the attempt directory until reviewed and incorporated into their ordinary project locations. Historical remote-publication descriptions below are superseded; no old evidence is deleted by this change.


MoeaBench distinguishes **correctness**, **integration**, **numerical
reproducibility**, and **stochastic performance**. Each requires a different
kind of evidence. This tutorial first explains the four types of tests, then
shows which commands to run, and finally explains the protocols used to
interpret and certify the results.

## 0. The development and verification workflow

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
and original image. See [the reference runner manual](../tests/runner/README.md)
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

The architectural decision is recorded in [ADR 0060](adr/0060-evidence-driven-distributed-verification.md). The following original tutorial explains the four kinds of tests, their direct Python commands and their scientific protocols in detail.

## 1. Why four types of tests?

Imagine that we want to compare an optimization algorithm, such as
NSGA-III, on a problem like DTLZ2. We run the algorithm, obtain a set of
solutions and use IGD+ to measure how close they are to a reference
Pareto front. The program finishes without errors and prints a number.
Can we trust it?

There are several ways this result could be misleading. IGD+ might
have been calculated incorrectly; the experiment might have connected
otherwise correct components incorrectly; a software update might have
changed the solutions produced for a fixed seed; or the algorithm might
still reproduce that seed while becoming worse on other seeds.

Each possibility calls for a different kind of test. MoeaBench therefore
uses **unit tests, integration tests, numerical stability tests and
performance stability tests**. They answer related questions, but one
cannot stand in for another.

### 1.1 Unit tests — can we trust each piece?

Start with IGD+. Before involving an evolutionary algorithm, we can
construct two tiny sets of objective vectors and calculate their
expected distance by hand. A unit test supplies those inputs to the
indicator and checks its answer against our independent calculation.

The same principle applies to other components: a unit test can check
the evaluation of a MOP, how seeds are allocated, or how a population
is stored. These tests are usually inexpensive, so they run frequently.

If the IGD+ implementation is wrong, even an excellent MOEA will
receive a misleading score. Verifying the pieces first makes later
experimental results easier to trust and failures easier to diagnose.

### 1.2 Integration tests — can the pieces work together?

Next, we put the pieces together. We construct a MOP, configure an
MOEA, run a small experiment and compute an indicator from its output.
We may then save the experiment and load it again.

An integration test checks the entire path, including whether the seed,
configuration, objective values and provenance are passed correctly.
An indicator and a persistence module can each pass their own unit
tests while the experiment still loses essential information between
them. Integration tests detect problems at these boundaries.

### 1.3 Numerical stability tests — does the same experiment still give the same result?

Now imagine that a previous version of MoeaBench produced a final
front that we inspected and accepted. We record the experiment's
configuration, seed and expected output. Later, after changing the
software or its dependencies, we repeat **that same experiment**.

A numerical stability test compares the new result with the recorded
one, using the test's explicit numerical tolerance. We also protect
indicator calculations on fixed objective fronts with independently
derived reference values. Thus we can detect a changed optimization
trajectory separately from a changed metric calculation.

Why does this matter if the seed is fixed? A seed controls the random
choices, but numerical calculations also depend on algorithm code and
libraries. Small floating-point differences may alter selection and
produce different populations after several generations. With an
otherwise controlled environment, one execution is enough to check
this specific fixed-seed replay.

**A mismatch is a signal to investigate.** It might expose a genuine
regression, or it might come from a legitimate, reviewed change in the
numerical environment. The example below shows how to distinguish
these possibilities.

### 1.4 Performance stability tests — is the algorithm still as good in general?

One successful fixed-seed replay says little about the algorithm's
usual quality. Evolutionary algorithms use randomness: two seeds can
lead to different solutions, and a change may improve some runs while
worsening others.

To investigate typical performance, we compare a carefully chosen
set of MOP–MOEA experiments across **several paired seeds**. For each
seed we measure the same quality indicator, such as IGD+, in the
historical version and in the candidate. Statistical analysis then
determines whether the evidence supports an acceptably small
degradation.

This test is more expensive because it repeats actual optimization
runs. We use it explicitly for performance certification rather than
after every edit. Its interpretation depends on a reviewed historical
sample, a declared margin and enough statistical evidence.

### 1.5 What should we do when a numerical test fails?

Consider a simple story. Yesterday, a fixed-seed experiment produced
a particular set of solutions. Today, after updating MoeaBench or a
numerical library, we repeat exactly the same experiment and obtain
a different set. The numerical stability test fails because it can
no longer reproduce its historical reference.

**The failure tells us that the output changed, but not why.**
There are two important possibilities.

**A regression bug.** Perhaps a refactoring introduced an error in
the solver, changed a seed unexpectedly or corrupted an intermediate
result. In this case we find the defect, fix it and rerun the test.
The previously accepted result remains the correct expectation.
Replacing the reference with the new, incorrect result would only
hide the bug.

**A legitimate numerical change.** Perhaps a newer version of NumPy,
pymoo or the underlying math libraries calculates a few intermediate
values differently. Even tiny rounding differences can send an
evolutionary search along a different trajectory. The new result may
be perfectly valid under the new environment, but we must establish
that through investigation—by comparing environments, checking
independent mathematical contracts and understanding where the
trajectories first diverge. A library upgrade is not, by itself,
proof that the difference is harmless.

If the difference is understood and **explicitly accepted**, we can
establish a **new, reviewed and versioned numerical reference for
future tests**. We preserve the original reference and the evidence
behind it in the project's Git history and audit records. The old
result remains meaningful for the environment in which it was
validated; the new reference describes the newly accepted environment
or implementation. This is a deliberate change of the verification
contract, never an automatic response to a failing test. Under the
current MoeaBench policy, any modification to historical regression
tests or reference values requires advance maintainer approval and
must respect the applicable ADRs. The existing certification commands
do not automatically generate replacement numerical baselines.

There is a further subtlety: **a changed result need not mean worse
performance**. The solutions could differ while their IGD+ scores
over many seeds remain statistically acceptable. Conversely, one
seed could replay exactly while the algorithm performs worse on
other seeds. This is why numerical and performance stability are
tested separately. A good performance comparison does not excuse an
unresolved numerical failure: formal performance certification
requires a successful numerical certificate for the exact candidate
revision.

We encountered a real example with **NSGA-III × DPF1**. Matching
package versions did not always reproduce the historical front.
Investigation identified differences in NumPy and OpenBLAS execution
kernels. By controlling the reference runtime, the original
historical front was reproduced **without changing the algorithm or
its baseline**. A future, scientifically justified baseline revision
is possible under the review policy above, but this particular
incident did not require one.

## 2. Which command should I run?

Execute commands from the **repository root**, in an environment where
MoeaBench and its test dependencies are installed. The normal commands
below are read-only with respect to historical certificates and baselines.

### 2.1 During ordinary development

**To verify the implementation of individual components:**

~~~bash
python test.py --unit
~~~

This runs **all** unit tests. The `--smoke` or `--basic` level does not
reduce the unit scope.

**To verify that components work together:**

~~~bash
python test.py --integration --smoke
~~~

For the complete integration suite, use:

~~~bash
python test.py --integration --basic
~~~

The integration suite prepares its own deterministic experiment archives in pytest temporary storage. No documentation examples are required.

**To check a small set of deterministic numerical regressions:**

~~~bash
python test.py --numeric-stability --smoke
~~~

**To check ordinary code changes in one command:**

~~~bash
python test.py
~~~

This runs all unit tests plus integration and numerical **smoke**
checks. It does not run the expensive statistical performance study.

**To see which tests are classified in each scope:**

~~~bash
python test.py --list
python test.py --list --numeric-stability --basic
~~~

`--list` filters the displayed classifications; `--basic` during
execution includes the smoke and basic levels. For integration and
numerical stability, `--deep` is not an active reference level.

### Manual dependency-behavior verification (issue #63)

A version satisfying the package requirement is **not automatically behaviorally
validated**. MoeaBench records the reference dependency versions in
`moeabench/resources/certified_environment.json` and checks environment
provenance at experiment execution, separately from deterministic numerical
and statistical performance certification (ADRs 0050 and 0056).

After installing MoeaBench and its test dependencies, run this **independent,
manual** battery when evaluating changes to sensitive upstream APIs:

~~~bash
python test.py --dependency-verify
~~~

This reuses the existing pymoo mutation-configuration and deterministic
solver-front regression tests **without editing them**, plus an independent
observed-rate test that exercises the actual polynomial mutation operator.
The battery deliberately selects only these scientifically sensitive pymoo
contracts; it is not a new test scope and does not pretend to verify all
third-party dependencies. Unit/stability classifications remain unchanged.

The command prints the installed pymoo version alongside the historical
reference version and **exits nonzero on behavioral failure**. Passing
provides targeted behavioral evidence for that environment; it does not
create or change a certified environment manifest, numerical certificate,
performance reference, or approved release. Frozen solver-front cases require
the controlled reference runtime described below; a mismatch must be
investigated, not made to pass by rewriting historical fixtures.

### 2.2 Before full numerical verification: select the reference runtime

The complete frozen numerical suite is sensitive to native NumPy and
OpenBLAS kernels. For the validated **Linux/x86_64 reference profile**,
use the pinned numerical dependencies described in
[Environment verification](environment-verification.md), then run:

~~~bash
export NPY_DISABLE_CPU_FEATURES=X86_V4
export OPENBLAS_CORETYPE=HASWELL
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

python scripts/check_numerical_reference_runtime.py
python test.py --numeric-stability --basic
~~~

The preflight checks the **effective** NumPy and OpenBLAS kernels and
thread counts, not just environment variable values. A failing
preflight means the current host cannot claim the validated reference
profile. These settings are for controlled verification, not a general
requirement for users running optimization experiments.

### 2.3 Run the complete basic suite

The integration fixtures generate and reload their own deterministic archives
using DTLZ2, NSGA-II and NSGA-III (population 32, eight generations, seed 17,
three repeats). They are stored in pytest-owned temporary directories.
The documentation directory `examples/` is not a test input.

After selecting the reference runtime in Section 2.2, run:

~~~bash
python test.py --basic
~~~

### 2.4 Certify a candidate version

Certification is a deliberate release operation. **First** assign the
candidate its new package version, use the approved runtime, and prepare
the integration examples. **Then certify its numerical contracts:**

~~~bash
python test.py --certify-numeric
~~~

This reruns the complete `basic` suite, refuses filtered/incomplete
verification, and only on success records a compact numerical
certificate for the exact version, source revision, environment and
frozen-reference hashes. An existing certificate for a different source
revision cannot be silently replaced.

**To certify stochastic performance**, first ensure that the same
candidate revision has a valid numerical certificate; then compare it
with the approved historical reference. For a *future* 1.0.0 candidate:

~~~bash
python test.py --certify-performance \
  --reference moeabench/certifications/0.18.0/performance-reference.json \
  --output moeabench/certifications/1.0.0/performance-vs-0.18.0.json
~~~

The output is a `CERTIFIED` or `NOT_CERTIFIED` verdict with diagnostics.
The reference stays unchanged. This is an example for a future
candidate: **1.0.0 has not been certified or published by these
instructions**.

**To inspect previously recorded numeric certificates:**

~~~bash
python -c "import moeabench as mb; print(mb.system.certification_history())"
~~~

A dependency-version match can be inspected using
`mb.system.matching_certified_environments()`, but a version match by
itself is not evidence of numerical or statistical equivalence.

## 3. How do the verification protocols work?

### 3.1 Routine tests and CI

The test runner has three ordinary pytest scopes: `unit`,
`integration` and `stability` (invoked as
`--numeric-stability`). Performance certification is the **fourth
verification type** but runs as a separate experimental command,
outside the pytest scope/level matrix.

- **Smoke**: a small sentinel set for integration and numerical
  reproducibility.
- **Basic**: smoke plus the complete integration and frozen numerical
  checks; all unit tests always run.
- **Deep**: historical, without an available statistical baseline;
  it is not a release gate and does not substitute for the explicit
  performance certification command.

Two GitHub Actions workflows exercise the ordinary checks:
[unit contract regression checks](../.github/workflows/unit-contract-tests.yml)
and [stability verification separation](../.github/workflows/stability-separation.yml).
Both include a controlled reference-numeric job. Unit tests also
exercise the *logic* of the statistical protocol using synthetic
values; these do not run the actual multi-seed performance experiment.

### 3.2 Frozen numerical references

Numerical tests protect two separate things: (a) indicator calculations
on fixed objective fronts, with analytically or independently derived
expected values; and (b) fixed-seed solver trajectories, reference
front geometry and PRNG behavior.

The canonical fixtures are:

- `tests/conventional_metric_reference_v1.json` — GD, IGD, GD+,
  IGD+, EMD and HV examples;
- `tests/stability_reference_fronts.json` — historical solver fronts;
- `tests/stability_reference_gt.json` and
  `tests/stability_gt_geometry_reference.json` — GT/reference geometry.

Different checks have different tolerances. For example, a frozen
solver-front check requires the expected shape and uses
`np.allclose(atol=1e-12, rtol=1e-8)`; independent metric values can use
`atol=1e-10, rtol=0`. Reproducibility is judged against each test's
explicit contract.

**GT calibration is a separate MOP responsibility.** The public
`mop.calibrate()` establishes MOP-owned Ground Truth; it is not a
performance baseline and is never regenerated by certification.
For example, absolute HV uses calibrated MOP GT as its denominator,
while an explicit `ref` specifies normalization geometry
([ADRs 0019, 0035 and 0047](adr/README.md)).

When a numerical replay fails, **first investigate the difference**:
compare the source code, MOP/MOEA behavior, seeds, dependency versions
and native CPU/BLAS dispatch. A coding regression calls for a fix while
retaining the old reference. A legitimate numerical change can instead
justify a **new, reviewed versioned reference for future verification**,
provided its scientific contracts remain sound. The historical result
and its provenance must remain recoverable; our repository retains
earlier fixtures in Git history and the audit trail.

Current certification does **not** automatically rewrite a frozen
numerical fixture or generate a new version's reference fronts. A
deliberate reference revision needs independent justification,
maintainer approval before changing regression tests or expected
values, and an ADR review if it changes an architectural contract.
The historical NSGA-III/DPF1 case required only a controlled
numerical runtime to reproduce the original reference.
The read-only investigation report and replay scripts are archived in
[the NSGA-III/DPF1 numerical audit](audits/2026-11-18-nsga3-dpf1-environment-divergence.md)
and `scripts/audit/probe_*` for issue #92.

### 3.3 Historical performance reference and statistical decision

The approved inaugural reference is **MoeaBench 0.18.0**, recorded
from its numerically certified original source revision. It contains
**384 actual solver runs**: 64 fixed seeds for each of six cases:

| Problem | Algorithms |
|---|---|
| DTLZ2 (3 objectives) | NSGA-II, NSGA-III, MOEA/D |
| DTLZ7 (3 objectives) | NSGA-II, NSGA-III |
| DPF1 (M=3, D=2) | NSGA-III |

Each case uses population 48 and 60 generations. The historical sample
stores IGD+ as the decisive indicator, plus GD+ and EMD for diagnosis,
using frozen 512-point objective references. Candidate measurements
reuse those exact objective references and the same paired seeds.

For each case, eight pairs are used as an **independent pilot** to
estimate variability of candidate-minus-reference differences.
The pilot is excluded from the final interval. The protocol then plans
8–56 fresh confirmatory pairs, targeting 95% model-based probability
of establishing noninferiority if the true mean change is zero. If that
power target cannot be met within the budget, certification fails
with `INSUFFICIENT_POWER`.

The allowable mean degradation is **0.1% of the historical mean IGD+**
for that case (with a numerical floor of `1e-12`). Simultaneous
Bonferroni-adjusted Student-t intervals control familywise error at
**1%** across the six cases. A candidate is `CERTIFIED` only when
**all six upper confidence bounds** are below their declared margins.
A statistically demonstrated regression, an inconclusive comparison
or inadequate power yields `NOT_CERTIFIED` with a specific reason.
The result is an operational release decision, not a universal
equivalence claim.

The reference was independently reviewed by an
[automated technical audit](https://github.com/monacofj/moeabench/actions/runs/44409693329)
that verified the recorded observations, hashes, provenance and
18 independent solver replays. Approval does not mean that every
observation received manual human review.

### 3.4 Creating a new baseline versus certifying a release

A numerical certificate records a version, source revision,
dependencies, effective runtime and **hashes of canonical numerical
fixtures**; it does not duplicate solver populations or recalculate
GT. Performance references, by contrast, store the actual frozen
historical experimental sample. These records live in
`moeabench/certifications/<version>/`.

The word *baseline* is used for two related but distinct things.
A **numerical regression reference** describes an accepted output
for fixed inputs and a controlled numerical environment; an approved
scientific or environmental change can motivate a new versioned
reference for future tests, while preserving the previous one in
Git history. A **statistical performance baseline** is a historical
sample of results over many seeds, against which later releases
are compared. Creating either kind of new reference requires a
separate review; passing or failing a test cannot create one.

The command below concerns **only the historical statistical
performance sample**:

~~~bash
python test.py --record-performance-baseline --output NEW_REFERENCE.json
~~~

Today it is restricted to the exact certified historical **0.18.0**
source revision; that reference has already been generated and
approved. It is not a general-purpose command for updating numerical
regression expectations or recording arbitrary future performance
baselines. Supporting a new historical performance reference will
require an explicitly approved protocol and implementation change.
Neither `--certify-numeric` nor `--certify-performance`
creates or renews one.

### 3.5 What to do when a check fails

| Failure | Next action |
|---|---|
| Unit | Compare the local contract with an independent oracle or invariant. |
| Integration | Trace the boundary between components and their data/provenance. |
| Numerical stability | Preserve the frozen expectation; inspect seeds, code, versions and effective native kernels. |
| Performance certification: `REGRESSION_DETECTED` | Investigate the paired quality change and its algorithmic cause. |
| Performance certification: `INSUFFICIENT_EVIDENCE` or `INSUFFICIENT_POWER` | Keep the negative release decision; review variability and study adequacy without selecting favorable seeds or changing the margin after seeing results. |
| Numeric certification | Fix any failing basic check before recording a certificate. |

**A failed test starts an investigation, not an automatic
rebaseline.** Fix regressions against the accepted reference.
If a numerical difference is legitimate and a new baseline is
scientifically justified, obtain approval first, record the
new reference and retain the historical one. The numerical and
performance gates remain separate; a failed numerical certification
prevents formal performance certification of that candidate.

For complete implementation-level details, see
[environment verification](environment-verification.md),
[performance certification](performance-stability.md),
[ADR 0050](adr/0050-certified-environment-verification-and-provenance.md)
and [ADR 0056](adr/0056-versioned-certification-and-performance-reference-lifecycle.md).


## Explicit scientific conformity tests

UNIT checks software contracts; SCIENTIFIC independently checks whether the implemented model, reference generators, and scientific validation mechanisms satisfy established properties. A passing SCIENTIFIC suite is evidence, not a new certification. Ordinary BASIC and ready-for-review CI exclude SCIENTIFIC. Use `python test.py --scientific`, `make test-scientific` (local Podman), or `make test-scientific-ci` (explicit hosted execution). Execute when affected scientific claims require verification; prefer local execution. The existing scheduled GT, numerical and performance certification operations retain their separate semantics and acceptance rules. Historical investigative replays are retained under `docs/research/replay/` and can be reproduced explicitly with pytest; they are not routine regression requirements.


## On-demand example validation

`make test-examples` (local Podman) and `make test-examples-ci`
(explicit workflow dispatch) validate the distributed example scripts and
notebook code cells against the exact committed candidate. This optional
smoke scope is outside BASIC, SCIENTIFIC, certification and ordinary receipt
reuse; no automatic PR, push, or merge event runs examples. The documentation
examples remain excluded from every other test scope. Each example runs in
its own disposable source copy and process. Notebook code cells run in
IPython in order, using the existing locked dependencies, without a Jupyter
frontend or browser-rendering verification. The exact upstream installation
bootstrap is skipped to avoid replacing the candidate under test. Failures
and per-file timeouts fail the scope, with individual logs retained in
`evidence/examples/` and a bounded structured verdict summary published
through the ordinary operational evidence transport. Original examples,
frozen references and certification inputs are not modified.

## CI maintenance and research workflow lifecycle

These guidelines are intended for maintainers responsible for the verification infrastructure. Review CI runtime, duplication and relevance at research milestones and before introducing expensive experiments.

### Automatic checks and duplication

Maintain one canonical automatic execution of the full unit and integration suites and the pinned numerical-reference checks, following the adaptive and final verification policies described in Section 0. Retain distinct focused checks for independent contracts. Specialist workflows should not repeat identical full suites unnecessarily. Optional cross-environment replays should remain available through manual dispatch.

### Research workflow lifecycle

When an exploratory experiment is superseded and its evidence has been archived, move its workflow to manual dispatch rather than deleting its scripts or regression assertions. Keep automatic checks that verify actual production membership, active research and independent numerical contracts.

### Evidence and release verification

Reuse valid evidence under the applicability rules described in Section 0. Before a release, rerun relevant full historical scientific studies when existing evidence is insufficient. Passing CI does not itself establish release certification.

### Changes to verification infrastructure

Before changing or removing workflow or job identities, review the applicable ADRs and required branch-protection contexts. Record the rationale and coverage implications in the research notebook. Never weaken regression assertions merely to reduce execution time; changes to historical regression tests or references require advance maintainer approval.
