<!--
SPDX-FileCopyrightText: 2026 Monaco F. J. <monaco@usp.br>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# The Critical Role of Testing in Scientific Benchmarking

A scientific benchmarking framework does more than execute algorithms and report numbers. It provides the experimental procedures through which researchers compare methods and draw conclusions. A defect can therefore compromise not only software behavior, but also the validity and comparability of experimental results.

## 1. Rationale

In numerical computing, the same mathematical operation does not always produce exactly the same floating-point result in every runtime environment. Floating-point arithmetic has finite precision, and implementation details such as the order of operations, optimized numerical kernels, processor-specific instructions, and parallel execution can affect rounding. Changes in libraries such as NumPy or in the underlying BLAS (Basic Linear Algebra Subprograms) implementation may therefore produce small numerical differences, even when the source code, parameters, and random seeds are unchanged.

In an evolutionary algorithm, a small numerical difference can sometimes affect a selection or replacement decision. That change may then propagate through subsequent generations, producing a different optimization trajectory and final population. Consequently, the same seed and nominal configuration do not necessarily guarantee an identical numerical result across different execution environments. In practice, running the same experiment in different computing environments may produce different results, even when both executions are correct. Consequently, an MOEA may appear superior or inferior to another simply because it was evaluated in a different environment. Had both algorithms been evaluated under the same conditions, the conclusion might have been different.

Before accepting a result, it is therefore sensible to check whether both computing environments produce the same numerical results across a battery of predefined tests. If they do, excellent. However, differences do not necessarily invalidate an experiment. Depending on the algorithm being tested, small numerical variations may substantially alter its optimization trajectory, potentially affecting its overall performance (e.g., the quality of the approximated Pareto front). However, these numerical differences may also have no significant impact on measured performance. Their effects, although numerically measurable, may be negligible compared with the natural variability observed across multiple independent runs. In such cases, performance may remain comparable despite the numerical differences.

In short, numerical stability is about reproducibility, whereas performance stability is about comparability. MoeaBench addresses these concerns separately. Its developer-certified reference environment provides controlled conditions for checking selected numerical and performance behavior against reviewed references, or baselines.

In MoeaBench, numerical baselines are established through a rigorous process. Some are derived analytically (e.g., some MOPs have formulations that allow us to calculate the exact HV); others are determined numerically through exhaustive evaluation of computational methods. Performance baselines are obtained by running selected MOEAs multiple times on chosen MOPs to achieve the desired confidence-interval precision.

During software development, either numerical stability or performance stability checks may fail. This can happen as a result of a regression, but it can also happen because of changes in the development environment, e.g., an update to a Python package or another runtime component. In the latter case, the developer must take two steps: generate new baselines and produce an environment manifest file that describes all relevant properties of the environment and associates it with the numerical and performance baselines. This process is referred to as certification, and the new environment is then a certified environment.

The certification serves two purposes. For developers, it provides a frozen reference against which the test suite can compare results. For users, it serves as a safeguard for experimental reproducibility: when a researcher loads a saved experiment for inspection, the MoeaBench engine compares the certification associated with the loaded experiment with the current execution environment and warns the researcher if numerical or performance stability cannot be expected.
 
## 2. Practical example

Perhaps the best way to explain MoeaBench's verification workflow is
through an example. Suppose you are developing MoeaBench and using
NSGA-III on DTLZ2 as a test case, with IGD+ to evaluate the quality of
the solutions.

Start with the simplest question: does the indicator calculate the right
value? Construct two small sets of objective vectors for which you can
calculate IGD+ independently, and compare that value with the result
returned by MoeaBench. In its verification workflow, this is a **unit
test**. You can apply the same idea to individual components, such as
the objective functions of a problem or the allocation of random seeds.
To run the existing unit test suite in the reference environment:

~~~bash
make test-unit
~~~

Next, combine the components. Configure the problem and the algorithm,
run a small optimization experiment, calculate IGD+, save the results and
load them again. You now want to check whether the components exchange
the correct data and preserve the experimental configuration and
provenance. MoeaBench calls this an **integration test**. Run the
integration suite with:

~~~bash
make test-integration
~~~

Suppose the experiment works and you have accepted its results. Later,
you modify the software and want to know whether the same experiment
still produces the same numerical output. Repeat it with the original
configuration and random seed, in the controlled reference environment,
and compare the output with the frozen reference using the declared
tolerance. This is a **numerical stability test**. The same principle
protects indicator values computed on fixed objective fronts. A
difference is a reason to investigate: it may indicate a defect or a
legitimate change in numerical behavior. It does not authorize changing
the reference. Run the numerical stability suite with:

~~~bash
make test-numeric
~~~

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
performance answer distinct questions. Run the performance stability
procedure with:

~~~bash
make test-performance
~~~

You may also want to check whether the scientific implementation
satisfies independently stated properties, such as a mathematical
property of an indicator. These are **scientific conformity tests**:

~~~bash
make test-scientific
~~~

If your changes affect the documented examples, you can check whether
the distributed scripts and notebook code cells still execute successfully
through **example validation**:

~~~bash
make test-examples
~~~

For routine development, run the complete basic suite (unit, basic
integration and basic numerical stability tests) with:

~~~bash
make test
~~~

The Make targets above use the controlled reference environment and a
committed source snapshot. For quick feedback on uncommitted changes,
see Section 5.3. The performance, scientific and example checks are
separate explicit operations.

Suppose you update NumPy to a newer version. After running the numerical
stability tests, you find that some fixed-seed NSGA-III runs on DTLZ2
produce different approximation fronts, even though the algorithm,
configuration and random seeds have not changed.

Investigate the differences before accepting the new environment. If
they reveal a defect, correct it. If they result from legitimate
changes in floating-point behavior and exceed the existing tolerances,
the affected numerical references may need to be revised. Independently
established indicator values that remain valid should be preserved.
After the revised reference inputs have been scientifically justified,
you can record them as a candidate numerical baseline:

~~~bash
make new-numeric-baseline
~~~

This operation identifies and stores the reference components. Their
scientific values must have been established separately. The candidate
can be tested using its baseline identifier (see Section 4.3) and must be
reviewed and approved before adoption.

At this point, the updated environment may produce valid numerical
results, but the existing certification describes the previous
environment. Before distributing MoeaBench with the updated dependency,
you need formal evidence that the new environment satisfies the
reviewed numerical references. Once the reference inputs and controlled
runtime have been reviewed and adopted, run:

~~~bash
make certify-numeric
~~~

The complete basic suite is executed in the reference environment.
On success, **numerical certification** produces a record associating
the verified results with the software, verification inputs, runtime
and numerical references.

The changed approximation fronts raise another question: can researchers
still compare optimization performance with results obtained under the
previous reference conditions? Small numerical differences can lead to
different optimization trajectories without materially degrading their
quality. To establish formal evidence of noninferiority against the
approved historical sample, run:

~~~bash
make certify-performance
~~~

This **performance certification** uses the same statistical protocol
as the performance stability test. By default, it uses the latest
successful local numerical certification, subject to integrity and
compatibility checks. If the statistical criteria are satisfied, the
existing performance baseline can be retained. Revising the numerical
baseline does not, by itself, require a new performance baseline.

Now consider a further development: you correct a defect in the NSGA-III
selection procedure. An independent study establishes that the corrected
algorithm produces systematically better approximation fronts. The old
historical sample may still be useful for documenting that improvement,
but a comparison against it could fail to detect a subsequent loss of
the newly attained performance.

Once the corrected version has been numerically certified, a separately
justified and approved study can establish a candidate historical sample
for future comparisons:

~~~bash
make new-performance-baseline
~~~

The operation uses the latest successful local numerical certification
by default, with the same integrity and compatibility requirements.
The candidate requires independent review and approval. The previously
approved historical sample remains intact. A failed performance
certification alone does not justify replacing it.

These situations explain the guiding principle of the workflow:
**test frequently, certify when necessary, and reuse valid evidence.** A
test answers a verification question; a certificate records formal
evidence for specific inputs; a baseline provides a reference for future
comparisons. When valid evidence already exists, the workflow reuses it
rather than repeating the same computation. Passing or failing one
operation does not automatically launch another.

## 3. Verification Summary

### 3.1 Types of tests

MoeaBench uses the following complementary procedures:

| Type | What it verifies |
|---|---|
| **Unit tests** | Whether individual components satisfy their software contracts, including expected values, invariants, and edge cases. |
| **Integration tests** | Whether components work together across complete workflows, from problem and algorithm configuration to measurement and result handling. |
| **Numerical stability tests** | Whether selected deterministic calculations and fixed-seed optimization runs remain consistent with reviewed numerical references under a controlled runtime. |
| **Performance stability tests** | Whether the quality of MOEA results remains statistically comparable across repeated, seed-paired runs against an approved historical reference. |
| **Scientific conformity tests** | Whether selected scientific implementations and validation mechanisms satisfy independently stated mathematical or scientific properties. |
| **Example validation** | Whether the distributed scripts and notebook code cells can be executed successfully. This is an optional validation procedure, separate from the ordinary test scopes. |

### 3.2 Test levels

Integration and numerical stability tests have two levels: **smoke**
for quick feedback and **basic** for the complete set, including smoke
checks. Unit and scientific conformity tests each run as a complete
scope. Performance stability and example validation are separate
explicit operations.

The direct command `python3 test.py` runs all unit tests and smoke-level
integration and numerical checks. `python3 test.py --basic` and
`make test` run the complete ordinary basic suite, in the active
Python environment and controlled reference environment, respectively.

### 3.3 Verification commands

The following table summarizes the local verification and baseline
management commands.

| Operation | Command | Purpose |
|---|---|---|
| Basic verification | `make test` | Run the complete basic suite: unit, integration and numerical stability tests. |
| Unit tests | `make test-unit` | Check individual software contracts. |
| Integration tests | `make test-integration` | Check interactions between components. |
| Numerical stability | `make test-numeric` | Check deterministic numerical results against reviewed references. |
| Performance stability | `make test-performance` | Assess statistical noninferiority against the historical reference; produce a diagnostic report. |
| Scientific conformity | `make test-scientific` | Check selected scientific properties. |
| Example validation | `make test-examples` | Execute distributed examples. |
| Numerical certification | `make certify-numeric` | Establish formal numerical evidence in the reference environment. |
| Performance certification | `make certify-performance` | Establish formal statistical performance evidence. |
| New numerical baseline | `make new-numeric-baseline` | Store a candidate numerical reference object for review. |
| Numerical baseline approval | `make approve-numeric-baseline BASELINE=<id> REVIEW=<review>` | Record approval of a reviewed numerical baseline. |
| Numerical baseline selection | `make select-numeric-baseline BASELINE=<id>` | Select an approved numerical baseline. |
| New performance baseline | `make new-performance-baseline` | Generate a candidate historical sample for independent review and approval. |

The verification operations are invoked explicitly. Performance certification
and the creation of a new performance baseline require a valid numerical
certification. By default, both commands use the latest successful local
numerical certification. New baselines require independent review and
approval before adoption.

### 3.4 Auxiliary commands

| Command | Purpose |
|---|---|
| `make test-env` | Build the reference container image. |
| `make clean` | Remove regenerable checkout build artifacts and Python/test caches. |
| `make test-scheduler` | Run a small scheduler qualification pilot. |
| `make qualify-runner` | Check the operational contracts of the reference runner. |
| `make certify-gt` | Run the selected RF/RS scientific audit; see [Reference Fronts and Sets](rf.md). |
| `make test-publish RUN="$attempt"` | Export an existing signed ordinary test receipt for review. |
| `make certify-export RUN="$attempt"` | Export successful certification artifacts for review. |
| `make qualify-release DIST=dist` | Check existing distribution artifacts, including package contents and isolated installation. |
| `make release-export NUMERIC_ATTEMPT="$numeric_id" PERFORMANCE_ATTEMPT="$performance_id" DISTRIBUTION_ATTEMPT="$distribution_id"` | Export existing successful release qualification attempts, identified by their attempt ID suffixes. |

Run `make clean` from the repository root to remove local build output,
package metadata, Python bytecode, recognized test/analysis caches and
coverage reports. Cleanup is limited to known generated paths; it does
not follow symbolic links. It preserves `dist/`, saved experiments,
scientific references, certificates, evidence, virtual environments,
Podman images and the local baseline and execution-attempt stores.
It requires only Python and Make, not Git or Podman. Run it when no
other development or build process is using those generated files.

The export commands reuse existing artifacts; they do not run tests,
build distributions, commit, push or publish a release. The variables
above refer to actual attempt paths or identifiers. For the detailed
requirements, see the [reference runner manual](../tests/runner/README.md).

## 4. Scientific Certification

### 4.1 Numerical references and certification

MoeaBench's numerical references combine independently established indicator values,
reviewed reference geometry and distance bounds, and frozen outputs of selected
optimization runs.

These components serve complementary purposes: establishing the mathematical
correctness of selected computations and assessing their numerical reproducibility
under controlled experimental conditions.

Numerical certification evaluates the complete basic suite against these references
using the declared numerical tolerances. Its scope is limited to the computations
and scientific properties covered by the verification suite.

See [Numerical baselines](reproducibility.md#numerical-baselines) for the reference
components and their derivation.

### 4.2 Statistical performance certification

Performance certification assesses the quality of optimization results through
a statistical noninferiority protocol.

The protocol comprises six predefined MOP/MOEA cases, with a historical reference
of 64 runs per case. An initial sample of eight paired seeds is used to estimate
variability and determine the confirmatory sample size from the remaining seeds.
The pilot is excluded from final inference.

Pairing enables the comparison of performance changes under corresponding random
seeds. Noninferiority establishes whether the evidence excludes deterioration
beyond a predefined practically relevant margin.

#### Why IGD+?

IGD+ was selected as the primary indicator because it measures proximity to a
reference front and coverage of its sampled points, while satisfying weak Pareto
compliance.

Using a single predefined decision indicator also avoids ambiguity arising from
potentially conflicting results across multiple indicators. GD+ and EMD provide
complementary diagnostic information.

The interpretation of IGD+ depends on the sampling and distribution of the
reference front. Other indicators may be more appropriate for different
experimental objectives.

Certification requires all six experimental cases to satisfy the predefined
statistical acceptance criteria.

See [Performance certification](reproducibility.md#performance-certification) for
the statistical design, acceptance criteria and methodological rationale.

### 4.3 Baseline lifecycle

Baselines should remain stable while they continue to provide scientifically
appropriate references. Their revision requires independent justification and review.

Candidate numerical baselines can be evaluated in the active Python environment using:

~~~bash
make test-numeric BASELINE="$id"
~~~

Performance certification and performance baseline creation accept an explicit
`NUMERIC_RUN` to select an applicable successful numerical certification
instead of the default local evidence.

See [Numerical baselines](reproducibility.md#numerical-baselines),
[Performance certification](reproducibility.md#performance-certification) and
[Baseline lifecycle and evidence](reproducibility.md#5-baseline-lifecycle-and-evidence)
for approval, selection and evidence compatibility requirements.

Scientific conformity checks and RF/RS audits have their own domain-specific
requirements. A passing conformity suite does not certify every built-in
problem or reference set; see [Reference Fronts and Sets](rf.md).

## 5. Reference Execution Environment

### 5.1 The reference execution environment

MoeaBench defines a reference execution environment to provide controlled and reproducible conditions for tests and scientific certifications.

This environment is implemented as a Podman container, built from a pinned base image with hash-pinned dependencies. The same reference environment is used whether verification is performed locally or remotely through continuous integration (CI).

Before running the tests, MoeaBench checks the expected package versions and the effective numerical runtime, including the NumPy and OpenBLAS behavior used by the frozen numerical references.

This controlled environment improves the reproducibility of reference checks. It does not establish bitwise equivalence across arbitrary processors, operating systems, or numerical libraries.

When a saved experiment is loaded, MoeaBench compares its recorded execution-time environment fingerprint with the current runtime and reports the comparison status. Older archives without provenance are reported as unknown. This comparison identifies environment differences without replaying the experiment or establishing numerical equivalence. See [Environment verification](reproducibility.md#environment-verification).

### 5.2 Local execution requirements

The controlled local runner requires Linux x86_64, rootless Podman,
GNU Make, Git, Bash, Python 3.11 or later, and util-linux `flock`.
It executes a clean, committed source snapshot; untracked files are
excluded. Run the Make targets from the repository root. Building
the reference image explicitly with `make test-env` is optional,
because the runner builds it when needed.

The runner supports `JOBS` to bound concurrency and `MEM_FLOOR`
to protect available host memory (default 2 GiB). The performance
and release qualification workloads also enforce a bounded memory
budget. Consult the [reference runner manual](../tests/runner/README.md)
for configuration and execution reports.

### 5.3 Execution outside the reference environment

For immediate feedback on uncommitted changes, execute the test
orchestrator directly in the active Python environment:

~~~bash
python3 test.py
python3 test.py --basic
python3 test.py --unit
python3 test.py --integration --smoke
python3 test.py --integration --basic
python3 test.py --numeric-stability --smoke
python3 test.py --numeric-stability --basic
python3 test.py --scientific
python3 test.py --list
python3 test.py --dependency-verify
~~~

These commands do not provide the controlled reference runtime or
signed reference-run receipts. The last two list tests and manually
check selected dependency behavior, respectively. Statistical
operations have their own explicit inputs; see
[Performance certification](reproducibility.md#performance-certification).

## 6. Continuous Integration

### 6.1 Local and remote execution

Contributors can execute the ordinary verification locally with
`make test`, or rely on CI to execute the required checks. Local
reference execution requires no GitHub authentication. Explicit hosted
execution uses the following targets:

| Local operation | Hosted command |
|---|---|
| Basic suite | `make test-ci` |
| Unit tests | `make test-unit-ci` |
| Integration tests | `make test-integration-ci` |
| Numerical stability | `make test-numeric-ci` |
| Scientific conformity | `make test-scientific-ci` |
| Example validation | `make test-examples-ci` |
| Numerical certification | `make certify-numeric-ci` |
| Performance certification | `make certify-performance-ci NUMERIC_CI_RUN="$run_id"` |
| Selected RF/RS audit | `make certify-gt-ci` |

The explicit hosted targets require an authenticated GitHub CLI,
a clean tracked worktree and the exact revision already pushed to
its remote branch. They execute the requested scope rather than
requesting adaptive evidence reuse. Hosted performance certification
requires the successful numerical workflow run ID explicitly.
Performance stability diagnostics and baseline creation have local
Make targets only.

### 6.2 Execution evidence

Each execution through the Podman reference runner creates an attempt directory under `$XDG_STATE_HOME/moeabench/testing/`, or under `$HOME/.local/state/moeabench/testing/` when `XDG_STATE_HOME` is not set. The runner prints the attempt directory at the end of the execution. Raw attempts and intermediate logs are not automatically committed to the repository.

Ordinary execution receipts and scientific certification records serve different purposes:

- **Operational receipts** document a completed ordinary test run, its selected tests, source identity, runtime, and results. A successful local run can be signed when a trusted attestation key is configured. Exporting a local receipt into `evidence/receipts/` is explicit by default: use `make test-publish RUN=<attempt-directory>`. Setting `PUBLISH=1` opts into export after a successful signed run.
- **Scientific certification records** document the outcome of a specific certification procedure. They are exported separately for review and incorporation into the versioned certification registry.

Hosted executions preserve their reports as GitHub Actions artifacts. Importing or exporting evidence does not itself run tests, certify a release, commit changes, or push to GitHub.

For the exact receipt formats, trust checks, export procedures, and runner requirements, see the [reference runner manual](../tests/runner/README.md).

### 6.3 Adaptive verification and evidence reuse

Routine pull-request CI covers the three ordinary basic scopes: unit, integration, and numerical stability. For draft and ready pull requests from the main repository alike, the adaptive workflow checks whether applicable, complete, successful evidence already exists. It reuses valid evidence and executes scopes for which evidence is missing, invalid, incomplete, or inapplicable. Marking a pull request ready for review does not, by itself, invalidate evidence ([ADR 0064](adr/0064-reuse-evidence-in-ready-pull-requests.md)). Fork pull requests do not use the adaptive reuse path.

To have CI reuse a local execution, run `make test` on a clean committed checkout with a trusted signing key configured, export the receipt with `make test-publish RUN=<attempt-directory>`, and commit it to the pull request. Tests run directly with `pytest` produce no receipt.

The pinned Podman executor is the mandatory ordinary verification environment ([ADR 0065](adr/0065-ordinary-verification-in-the-reference-environment.md)). Native portability and focused dependency diagnostics are available by manual workflow dispatch; they test a separate runtime and do not issue reusable reference receipts. The unit scope also compiles source, tests and scripts and independently checks the frozen conventional metric references.

Same-repository changes limited to recognized manuscript or documentation inputs may omit ordinary reference runs under the base-owned editorial policy. Changes to build recipes, workflows, or packaging/licensing configuration do not qualify. Editorial compilation remains independent. Before integration, confirm applicable evidence and explicitly run any missing scope.

Additional focused workflows may run their own software and numerical contracts. Scientific conformity tests, example validation, and expensive scientific certifications are not automatically launched by the ordinary adaptive workflow.

CI success establishes that the checks required by that workflow passed for the tested candidate. It does not, by itself, issue a numerical or performance certificate or establish the scientific validity of every benchmark reference.

## 7. Further Reading

- [Reference runner manual](../tests/runner/README.md) — execution requirements, evidence transport, signing, and operational details.
- [Numerical and Performance Baselines](reproducibility.md#numerical-baselines) — reference components, storage, review, selection, statistical protocol, and certification evidence.
- [Environment verification](reproducibility.md#environment-verification) — dependency identity, numerical behavior, and experiment provenance.
- [Reference Fronts and Sets](rf.md) — scientific foundations and quality assessment of reference fronts and sets.
- [Benchmark Problems](mops.md) — built-in and user-defined multiobjective problems.

