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

## 1. Rationale

Perhaps the best way to explain MoeaBench's verification workflow is
through an example. Suppose you are developing an experiment to compare
NSGA-III on DTLZ2, using IGD+ to evaluate the quality of the solutions.

Start with the simplest question: does the indicator calculate the right
value? Construct two small sets of objective vectors for which you can
calculate IGD+ independently, and compare that value with the result
returned by MoeaBench. In its verification workflow, this is a **unit
test**. You can apply the same idea to individual components, such as
the objective functions of a problem or the allocation of random seeds.

Next, combine the components. Configure the problem and the algorithm,
run a small optimization experiment, calculate IGD+, save the results and
load them again. You now want to check whether the components exchange
the correct data and preserve the experimental configuration and
provenance. MoeaBench calls this an **integration test**.

Suppose the experiment works and you have accepted its results. Later,
you modify the software and want to know whether the same experiment
still produces the same numerical output. Repeat it with the original
configuration and random seed, in the controlled reference environment,
and compare the output with the frozen reference using the declared
tolerance. This is a **numerical stability test**. The same principle
protects indicator values computed on fixed objective fronts. A
difference is a reason to investigate: it may indicate a defect or a
legitimate change in numerical behavior. It does not authorize changing
the reference.

Now suppose you deliberately modify the optimization algorithm. Even if
its new solutions differ from the old ones, you want to know whether
their quality has deteriorated. One seed cannot answer that question.
Repeat the experiment across paired seeds and compare the resulting
IGD+ values with an approved historical sample, using the same frozen
objective reference and the declared statistical protocol. This is a
**performance stability test**. It evaluates whether the evidence
supports noninferiority within the specified margin. It is more
expensive than a fixed-seed replay, so you request it when useful rather
than after every edit. Numerical reproducibility and statistical
performance answer distinct questions.

So far, you have been testing the software. Suppose you now want to
establish formal numerical evidence for a particular release candidate.
Run the complete basic suite in the reference environment and, if it
passes, record a certificate binding that result to the exact software
and verification inputs, environment and numerical reference hashes.
This is **numerical certification**. Unlike an ordinary test, it
creates a durable, versioned record.

If you also need formal evidence that the candidate preserves stochastic
performance relative to the approved historical sample, use
**performance certification**. It applies the same statistical procedure
as the performance stability test, but requires an applicable successful
numerical certificate and records a separate formal performance verdict.
Neither certification replaces the historical sample.

Finally, suppose you decide, for a scientifically justified reason, to
establish a new historical sample for future performance comparisons.
Starting from a numerically certified version, explicitly request
**new performance baseline** generation. MoeaBench records the new
experimental sample as a candidate for independent review and approval.
The previously approved baseline stays intact; the candidate is neither
approved nor selected automatically. This operation is distinct from
revising frozen numerical regression references.

These situations explain the guiding principle of the workflow:
**test frequently, certify when necessary, and avoid repeating
computations for which valid evidence already exists.** A test answers
a verification question; a certificate records formal evidence for
specific inputs; a baseline provides a reference for future comparisons.
Passing or failing one operation does not automatically launch another.

## 2. Verification commands

The following table translates the preceding example into commands.
The five numerical and performance operations are independent requests,
with applicable numerical certification evidence required for performance
certification and new performance baseline generation. The complete basic
suite is the usual starting point for development.

| Operation | Local computer | GitHub Actions |
|---|---|---|
| Complete basic suite | `make test` | `make test-ci` |
| Unit tests | `make test-unit` | `make test-unit-ci` |
| Integration (basic) | `make test-integration` | `make test-integration-ci` |
| Numerical stability (basic) | `make numeric-stability` | `make test-numeric-ci` |
| Performance stability | `make performance-stability` | Local explicit target |
| New candidate performance baseline | `make new-performance-baseline NUMERIC_RUN=<artifact-dir>` | Local explicit target |
| Numerical certification | `make certify-numeric` | `make certify-numeric-ci` |
| Performance certification | `make certify-performance NUMERIC_RUN=<artifact-dir>` | `make certify-performance-ci NUMERIC_CI_RUN=<run-id>` |
| Scheduled GT audit | `make certify-gt` | `make certify-gt-ci` |

The local runner uses the controlled reference environment. For the two
operations requiring numerical certification evidence, supply the
artifact directory of a successful, applicable numerical certification
as `NUMERIC_RUN`; the hosted performance certification takes its
corresponding run identifier as `NUMERIC_CI_RUN`. The performance
stability test and new performance baseline targets are currently
explicit local operations.

### The development and verification workflow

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

Run the commands from the repository root in a clean, committed checkout.
Push the exact revision before publishing results or dispatching a hosted
execution. Local tests retain their evidence locally by default. The Makefile uses the existing
`~/.ssh/moeabench-attestation` signing key when present;
`ATTESTATION_KEY` overrides that path. Only trusted signed local basic
receipts can be reused automatically; unsigned results remain available
for review. Hosted runs upload artifacts, currently retained for 90 days.
The default is `PUBLISH=0`. Export a valid signed receipt with
`make test-publish RUN=<attempt-directory>` without recomputing; review
and commit it normally. `PUBLISH=1` opts into local export, not a push.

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

The architectural decision is recorded in [ADR 0060](adr/0060-evidence-driven-distributed-verification.md). The following sections provide the direct Python commands and scientific protocols in detail.

### What should we do when a numerical test fails?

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

## 3. The development and verification workflow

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

The architectural decision is recorded in [ADR 0060](adr/0060-evidence-driven-distributed-verification.md). The following sections provide the direct Python commands and scientific protocols in detail.


## 4. Direct Python commands

Execute commands from the **repository root**, in an environment where
MoeaBench and its test dependencies are installed. The normal commands
below are read-only with respect to historical certificates and baselines.

### 3.1 During ordinary development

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

### 3.2 Before full numerical verification: select the reference runtime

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

### 3.3 Run the complete basic suite

The integration fixtures generate and reload their own deterministic archives
using DTLZ2, NSGA-II and NSGA-III (population 32, eight generations, seed 17,
three repeats). They are stored in pytest-owned temporary directories.
The documentation directory `examples/` is not a test input.

After selecting the reference runtime in Section 3.2, run:

~~~bash
python test.py --basic
~~~

### 3.4 Test performance without certification

Run `make performance-stability` to compare the candidate against the approved historical 0.18.0 sample. The same paired-seed statistical method used for certification produces a diagnostic report in the attempt artifacts (`performance-stability.json`). A passing report indicates noninferiority under the declared protocol, not formal certification. No current numerical certificate is required for this test. The direct Python equivalent takes explicit reference and output paths:

~~~bash
python test.py --performance-stability \
  --reference moeabench/certifications/0.18.0/performance-reference.json \
  --output performance-stability.json
~~~

### 3.5 Certify a candidate version

Certification is a deliberate release operation. **First** assign the
candidate its new package version and use the approved runtime.
The integration tests prepare their own fixtures. **Then certify its numerical contracts:**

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

## 5. How do the verification protocols work?

### 5.1 Routine tests and CI

The test runner has three ordinary pytest scopes: `unit`,
`integration` and `stability` (invoked as
`--numeric-stability`). Performance stability is the **fourth
verification type** and runs as a separate experimental command,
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

### 5.2 Frozen numerical references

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

### 5.3 Historical performance reference and statistical decision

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

### 5.4 Creating a new baseline versus certifying a release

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

To explicitly generate a new statistical performance baseline candidate
from a numerically certified version:

~~~bash
make new-performance-baseline NUMERIC_RUN=<artifact-dir>
~~~

The direct Python equivalent, in the approved environment with matching
numerical certification already available, is:

~~~bash
python test.py --new-performance-baseline --output NEW_REFERENCE.json
~~~

The local runner writes performance-reference-candidate.json in the
attempt artifacts. This records the fixed experimental sample, runtime
and content identities, with status CANDIDATE_REQUIRES_REVIEW. Creation
refuses an existing output path. Independent validation and explicit
approval remain necessary before the reference can be used. The approved
0.18.0 sample is not overwritten or automatically replaced as the runner's
default. Neither stability test nor certification creates a new baseline.

The interface changes in #283 change the verification identity.
Historical certificates retain their original identity and cannot
certify the changed verification inputs. No automatic recertification
or rewriting of existing evidence follows from this change.

### 5.5 What to do when a check fails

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
