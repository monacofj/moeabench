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
see Section 6.1. The performance, scientific and example checks are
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
can be tested using its baseline identifier (see Section 3) and must be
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

## 3. Verification commands

The commands below summarize the specialized operations introduced in the
example. For routine development, start with `make test`, which runs the
complete basic suite. The specialized commands are explicit operations:
they are not chained automatically.

| Operation | Command | Purpose |
|---|---|---|
| Unit tests | `make test-unit` | Check individual software contracts. |
| Integration tests | `make test-integration` | Check interactions between components. |
| Scientific conformity | `make test-scientific` | Check selected scientific properties. |
| Example validation | `make test-examples` | Execute distributed examples. |
| Numerical stability | `make test-numeric` | Check deterministic numerical results against reviewed references. |
| Performance stability | `make test-performance` | Assess stochastic performance statistically across paired seeds; produces a diagnostic report, not a certificate. |
| Numerical certification | `make certify-numeric` | Run the complete basic verification suite and issue a numerical certificate. |
| Performance certification | `make certify-performance` | Formally assess performance against the approved historical reference and issue a performance certificate. |
| New numerical baseline | `make new-numeric-baseline` | Store a candidate numerical reference object for review. |
| New performance baseline | `make new-performance-baseline` | Generate a candidate historical sample for independent review and approval. |

`make test-performance` and `make new-performance-baseline` are
explicit local operations. Performance stability does not require a
current numerical certificate and does not issue one. Performance
certification and new baseline generation require a successful,
applicable numerical certification. By default, these formal local operations
use the pointer to the latest successful local numerical certification.
An explicit `NUMERIC_RUN` overrides the pointer; missing, damaged or
incompatible evidence is rejected. For example:

~~~bash
make certify-performance NUMERIC_RUN=<successful-numeric-attempt>/artifacts
make new-performance-baseline NUMERIC_RUN=<successful-numeric-attempt>/artifacts
~~~

The previous Make spellings `numeric-stability` and `performance-stability`
remain aliases. A numerical candidate can be tested explicitly with
`make test-numeric BASELINE=<baseline-id>` as a local diagnostic in the
active Python environment; this does not issue a certificate or a signed
reference-run receipt. Without `BASELINE`, `make test-numeric` runs the
ordinary controlled numerical suite against the source reference inputs.

The performance baseline command creates a candidate only. Independent
review and approval are required before it can become the reference for
future comparisons; the approved baseline is never overwritten.

## 4. Types of Tests and Verification

MoeaBench uses the following complementary procedures:

| Type | What it verifies |
|---|---|
| **Unit tests** | Whether individual components satisfy their software contracts, including expected values, invariants, and edge cases. |
| **Integration tests** | Whether components work together across complete workflows, from problem and algorithm configuration to measurement and result handling. |
| **Numerical stability tests** | Whether selected deterministic calculations and fixed-seed optimization runs remain consistent with reviewed numerical references under a controlled runtime. |
| **Performance stability tests** | Whether the quality of MOEA results remains statistically comparable across repeated, seed-paired runs against an approved historical reference. |
| **Scientific conformity tests** | Whether selected scientific implementations and validation mechanisms satisfy independently stated mathematical or scientific properties. |
| **Example validation** | Whether the distributed scripts and notebook code cells can be executed successfully. This is an optional validation procedure, separate from the ordinary test scopes. |

### Why numerical and performance stability are separate tests

Consider two versions of the same MOEA implementation. Both pass the numerical tests: the indicators return the expected values for known inputs, and the selected fixed-seed runs reproduce their frozen reference fronts. Yet a code change may affect only some stochastic trajectories—for example, a selection decision reached under particular population configurations. The tested seeds can remain unchanged while the distribution of results over many other seeds becomes worse.

That is the question the performance stability test addresses. It does not test the indicator implementation again. It uses indicators whose correctness is independently checked by numerical tests to assess the optimization quality produced across multiple runs.

The distinction can be summarized as follows:

~~~mermaid
flowchart LR
  subgraph N["Numerical stability"]
    A["Known metric inputs and fixed-seed runs"] --> B["Indicators"] --> C["Compare with frozen numerical results"]
  end
  subgraph P["Performance stability"]
    D["MOEA runs with distinct, paired seeds"] --> E["Final approximation fronts"] --> F["The same independently checked indicators"] --> G["Statistical comparison with the historical reference"]
  end
~~~

The first path asks whether specific calculations and executions still reproduce known numerical results. The second asks whether the quality of the results, considered across stochastic runs, remains statistically compatible with the historical baseline. Passing one does not imply passing the other.

### Numerical stability and execution environments

Numerical stability checks address reproducibility against selected, reviewed numerical references. MoeaBench maintains a developer-certified reference environment, with controlled dependency versions and numerical runtime settings, so that these checks can be performed under known conditions. The certification applies to the declared environment and the behaviors actually tested; it does not establish bitwise equivalence across arbitrary processors, operating systems, or library implementations.

A user running MoeaBench outside that reference environment may therefore obtain numerically different results, even with the same experiment configuration and seeds. Such differences should be understood and documented, but they do not automatically invalidate comparisons among MOEAs performed within that same alternative environment, provided all compared algorithms use equivalent conditions and results are not pooled across environments.

### Performance stability and comparative validity

Performance stability concerns the quality of the optimization results, not the execution speed of the software. A numerical test can show that an indicator computes correctly and that selected runs reproduce their reference fronts. It cannot, by itself, show that the algorithm retains the same quality across the many different trajectories that stochastic execution can produce.

For that reason, MoeaBench repeats a fixed set of MOEA experiments with different random seeds. The candidate and historical reference use paired seeds, so each comparison is made under the same seed rather than between unrelated samples. The final approximation fronts are evaluated with indicators whose implementations are independently checked by numerical tests. The resulting per-run values are then compared statistically with the historical results.

This test can detect a change that the numerical tests miss: for example, a modification may leave the selected fixed-seed examples unchanged but make some other trajectories systematically less effective. Conversely, small numerical differences do not automatically imply a loss of performance. What matters here is whether the distribution of optimization quality has materially worsened under the predeclared protocol.

The comparison is meaningful only when the candidate and reference use the same experimental cases, budgets, measurement definitions, and compatible execution conditions. Results obtained under different environments should not be pooled as if their conditions were identical. Performance stability is therefore a separate test from the numerical checks and is not part of `make test`; its test and certification procedures are described in Section 7.

### An additional safeguard during regular use

Separate from the test suite, MoeaBench also checks the environment provenance of saved experiments when they are loaded. It compares the environment fingerprint recorded when the experiment was executed with the current runtime and makes the comparison status available in the experiment report. A mismatch alerts the user that the experiment was produced under a different software environment and that its numerical results should be interpreted accordingly. If an older archive has no execution-time provenance, its status is reported as unknown.

This is a runtime safeguard, not a test or a replay of the original experiment. It identifies differences in the recorded environment; it does not, by itself, establish that the experiment's results are numerically invalid or prove that they would be reproduced identically in the current environment.

The distinction between testing and certification is equally important. Ordinary tests are run frequently during development. Scientific certification is an explicit procedure, performed when the relevant scientific or release requirements call for it. In particular, passing scientific conformity tests does not certify every built-in problem or every RF/RS associated with it.

## 5. Testing Architecture

### 5.1 Test scopes and levels

The `test.py` orchestrator uses `pytest` markers to organize tests into four scopes:

- `unit`: individual software components.
- `integration`: interactions between components and end-to-end workflows.
- `stability`: deterministic numerical behavior and fixed-seed reference results. The command-line option is `--numeric-stability`.
- `scientific`: explicit scientific conformity checks.

The `smoke` and `basic` levels apply to integration and numerical stability tests. The smoke level selects a smaller set of checks for quick feedback; the basic level includes both smoke and basic tests. Unit tests always run as a complete scope, regardless of the selected level. Scientific tests are also selected as a complete, explicit scope.

Performance stability is a separate statistical test operation, not a pytest scope and not part of the ordinary basic suite. It is invoked directly with `python test.py --performance-stability --reference <approved-reference.json> --output <report.json>`, or locally through `make test-performance`. It produces a diagnostic report, not a certificate, and does not require a current numerical certificate. Formal performance certification is a distinct operation: `python test.py --certify-performance --reference <approved-reference.json> --output <certificate.json>`, or `make certify-performance` locally (with an optional explicit `NUMERIC_RUN` override). Certification requires an applicable successful numerical certificate. Its hosted counterpart is `make certify-performance-ci NUMERIC_CI_RUN=<successful-numeric-workflow-run-id>`. The statistical protocol and acceptance criteria are described in Section 7.

### 5.2 The reference execution environment

The local test and certification targets run their workloads in a controlled Podman environment. The reference image uses a pinned base image and hash-pinned dependencies. Before running the tests, the runner checks the expected package versions and the effective numerical runtime, including the NumPy and OpenBLAS behavior used by the frozen numerical references.

This controlled environment improves the reproducibility of reference checks. It does not establish bitwise equivalence across arbitrary processors, operating systems, or numerical libraries.

The local reference runner requires Linux x86_64, rootless Podman, GNU Make, Git, Bash, Python 3.11 or later, and `flock` (provided by util-linux). It tests a clean, committed source snapshot: tracked changes must be committed before invoking a local reference-execution or certification target. Untracked files are not included in that snapshot. For immediate feedback on uncommitted changes, use the direct `test.py` commands described in Section 6.

### 5.3 Execution evidence and provenance

Each execution through the Podman reference runner creates an attempt directory under `$XDG_STATE_HOME/moeabench/testing/`, or under `$HOME/.local/state/moeabench/testing/` when `XDG_STATE_HOME` is not set. The runner prints the attempt directory at the end of the execution. Raw attempts and intermediate logs are not automatically committed to the repository.

Ordinary execution receipts and scientific certification records serve different purposes:

- **Operational receipts** document a completed ordinary test run, its selected tests, source identity, runtime, and results. A successful local run can be signed when a trusted attestation key is configured. Exporting a local receipt into `evidence/receipts/` is explicit by default: use `make test-publish RUN=<attempt-directory>`. Setting `PUBLISH=1` opts into export after a successful signed run.
- **Scientific certification records** document the outcome of a specific certification procedure. They are exported separately for review and incorporation into the versioned certification registry.

Hosted executions preserve their reports as GitHub Actions artifacts. Importing or exporting evidence does not itself run tests, certify a release, commit changes, or push to GitHub.

For the exact receipt formats, trust checks, export procedures, and runner requirements, see the [reference runner manual](../tests/runner/README.md).

### 5.4 Continuous integration

Routine pull-request CI covers the three ordinary basic scopes: unit, integration, and numerical stability. For eligible draft pull requests from the main repository, the adaptive workflow checks whether applicable, complete, successful evidence already exists. It reuses valid evidence and executes scopes for which evidence is missing, invalid, incomplete, or inapplicable.

When a pull request is marked ready for review, CI normally performs a fresh complete basic verification rather than relying on previously reused evidence. Strictly documentation-only changes in the same repository are an exception and may reuse applicable evidence. Fork pull requests do not use the adaptive reuse path.

Additional focused workflows may run their own software and numerical contracts. Scientific conformity tests, example validation, and expensive scientific certifications are not automatically launched by the ordinary adaptive workflow.

CI success establishes that the checks required by that workflow passed for the tested candidate. It does not, by itself, issue a numerical or performance certificate or establish the scientific validity of every benchmark reference.

## 6. Everyday Usage

### 6.1 Quick feedback during development

For direct execution in the currently active Python environment, use `test.py` from the repository root:

~~~bash
# All unit tests, plus smoke-level integration and numerical checks
python3 test.py

# Complete ordinary basic suite in the active Python environment
python3 test.py --basic

# Complete unit scope
python3 test.py --unit

# Integration tests
python3 test.py --integration --smoke
python3 test.py --integration --basic

# Numerical stability tests
python3 test.py --numeric-stability --smoke
python3 test.py --numeric-stability --basic

# Explicit scientific conformity tests
python3 test.py --scientific

# List tests and their classifications
python3 test.py --list

# Targeted manual verification of selected upstream dependency behavior
python3 test.py --dependency-verify
~~~

The default command (`python3 test.py`) runs the complete unit scope together with smoke-level integration and numerical stability checks. The `--basic` option without a scope runs the complete ordinary basic suite in the current Python environment.

These direct commands are useful while editing code, including when changes have not yet been committed. They use the active environment on the host; they do not provide the controlled Podman reference environment used by the Make targets.

The statistical performance-stability test is an explicit operation, not part of the ordinary pytest scopes. It requires the approved historical reference and an output path:

~~~bash
python3 test.py --performance-stability \\
  --reference path/to/approved-performance-reference.json \\
  --output path/to/performance-stability-report.json
~~~

### 6.2 The recommended local reference test

Before submitting a pull request, run the complete basic suite in the controlled environment:

~~~bash
make test
~~~

This runs all unit tests, basic integration tests, and basic numerical stability tests. It does not run scientific conformity tests, example validation, or performance certification.

The Make runner uses the committed source snapshot and refuses to run when tracked files have uncommitted changes. Commit the changes first. If you need feedback before committing, use the direct Python commands in Section 6.1.

Individual controlled scopes can also be run locally:

| Command | Execution |
|---|---|
| `make test-unit` | Complete unit scope |
| `make test-integration` | Basic integration suite |
| `make test-numeric` | Basic numerical stability suite |
| `make test-scientific` | Explicit scientific conformity suite |
| `make test-examples` | Optional validation of distributed examples |

### 6.3 Explicit execution on GitHub Actions

The `-ci` Make targets dispatch the requested execution to GitHub Actions. They run the selected scope explicitly; they do not ask the adaptive pull-request workflow to reuse existing evidence.

~~~bash
make test-ci
make test-unit-ci
make test-integration-ci
make test-numeric-ci
make test-scientific-ci
make test-examples-ci
~~~

Before dispatching, commit and push the exact revision to the branch being tested. The tracked worktree must be clean, and the GitHub CLI (`gh`) must be installed and authenticated. The dispatch script checks that the remote branch points to the same commit as the local checkout.

The corresponding hosted certification commands are described in Section 7.

## 7. Scientific Certification

Scientific certification addresses claims that require more than routine software and numerical regression tests. These procedures are explicit, have their own evidence requirements, and do not run automatically after an ordinary test failure or a change to scientific code.

### 7.1 Numerical certification

Numerical certification checks the complete basic suite in the designated reference environment and verifies the numerical runtime required by the frozen references. On success, it records a versioned numerical certificate and the certified environment manifest. It does not regenerate or replace numerical regression fixtures.

Run locally with:

~~~bash
make certify-numeric
~~~

The resulting artifacts are kept in the execution attempt until they are explicitly exported for review:

~~~bash
make certify-export RUN=<successful-attempt-directory>
~~~

The export checks that the evidence belongs to the current candidate and refuses conflicting historical records. Review the exported files before committing them.

For an explicit hosted execution, use `make certify-numeric-ci`.

### 7.2 Performance stability tests and certification

The performance stability test asks whether a candidate version still produces optimization results of comparable quality across stochastic runs. It does not check whether an indicator is implemented correctly; the numerical tests do that independently. Instead, it uses those verified indicators as measuring instruments.

The current protocol uses six predeclared MOP/MOEA cases. For each case, the candidate is compared with an approved historical reference using the same set of random seeds. The initial historical reference contains 64 runs per case. For a candidate, the procedure first uses eight paired seeds to estimate variability, then determines a confirmatory sample from the remaining seeds under the predeclared statistical design. The comparison is not an open-ended search for a favorable result: cases, seeds, metric, materiality margin, and statistical error control are fixed in advance.

#### Why IGD+ is the primary indicator

The protocol uses **IGD+ as its single primary decision indicator**. This is a deliberate choice for this fixed release-checking experiment, not a claim that IGD+ is the best indicator for every MOEA study.

IGD+ compares the candidate approximation with a frozen reference front. It starts from the reference points and measures how far each is from the nearest candidate solution. This direction matters: if a portion of the reference front is poorly represented by the candidate, those reference points contribute larger distances. It therefore gives the test a direct signal about both proximity to the front and coverage of the sampled reference.

IGD+ also modifies the point-to-point distance to account for Pareto dominance. For minimization, only objective components in which the candidate point is worse than the reference point contribute to that distance. This gives IGD+ **weak Pareto compliance**: if one approximation set weakly dominates another, IGD+ will not assign it a worse value. The property is weak, not strict; it does not guarantee that every strict improvement receives a strictly better score. Ordinary IGD does not have this guarantee and can rank a dominated approximation more favorably in some configurations.

The choice is also practical for a repeated-seed protocol: IGD+ is a reference-front-based, lower-is-better scalar that can be evaluated consistently for every run against the same frozen front. The protocol can therefore predeclare one primary outcome across its six cases. Using one primary indicator also avoids turning several correlated metrics into separate opportunities for passing or failing after the results are observed.

This does **not** make IGD+ a complete description of solution-set quality. Its value depends on the sampling and distribution of the frozen reference front, and no single scalar captures every aspect of convergence, spread, distribution, and geometry. Hypervolume and other indicators answer related but different questions and may be preferable for other studies. The performance protocol therefore also records GD+ and EMD as diagnostic indicators. They help interpret a result, but they do not independently determine certification; the primary statistical decision remains tied to the predeclared IGD+ outcome.

The choice and its limitations follow the discussion of modified distance and weak Pareto compliance by [Ishibuchi et al. (2015)](https://ci-labo-omu.github.io/assets/paper/pdf_file/multiobjective/EMO_2015_IGD_Camera-Ready.pdf) and the empirical assessment of IGD variants by [Bezerra, López-Ibáñez, and Stützle (2017)](https://raw.githubusercontent.com/leobezerra/academia/master/data/conferences/BezLopStu2017igd.pdf). The accepted protocol and its exact statistical criteria are recorded in [ADR 0056](adr/0056-versioned-certification-and-performance-reference-lifecycle.md).

At the `test.py` level, the current operation is invoked with the approved reference:

~~~bash
python test.py --certify-performance \\
  --reference path/to/approved-performance-reference.json \\
  --output path/to/performance-certificate.json
~~~

This is the explicit certification operation for the performance stability test, not a routine pytest scope.

For local execution, use the latest successful local numerical certification by default:

~~~bash
make certify-performance
~~~

To override that selection, supply `NUMERIC_RUN=<successful-numeric-attempt>/artifacts`. The evidence must pass the same integrity and compatibility checks in either case.

For hosted execution, first complete `make certify-numeric-ci`, then provide the successful numerical workflow run ID to:

~~~bash
make certify-performance-ci NUMERIC_CI_RUN=<successful-numeric-workflow-run-id>
~~~

The procedure returns `CERTIFIED` only when all six predeclared cases satisfy the statistical acceptance criteria. Otherwise, it returns `NOT_CERTIFIED`, with the reason recorded in the certificate. Neither outcome changes the historical reference.

The detailed experimental design, statistical criteria, interpretation of results, and historical reference are documented in [Scientific performance certification and historical baselines](performance-stability.md).

### 7.3 Creating a new performance baseline

A new performance baseline is a new historical sample for future statistical
comparisons. It is not created automatically by numerical stability,
performance stability, or either certification operation. Generate one only
when a separately justified and approved study calls for a new reference.

The candidate must be based on an applicable successful numerical
certification. The local Make target uses the latest successful local
numerical certification by default:

~~~bash
make new-performance-baseline
~~~

To select a different applicable attempt, explicitly supply
`NUMERIC_RUN=<successful-numeric-attempt>/artifacts`.

The direct Python operation is:

~~~bash
python test.py --new-performance-baseline --output path/to/candidate-performance-reference.json
~~~

The operation creates a candidate for independent review; it does not approve,
select, or overwrite the currently approved reference. The existing historical
baseline remains unchanged until the candidate has been reviewed and explicitly
approved. This command concerns the statistical performance reference only; it
does not regenerate numerical regression fixtures.

### 7.4 Scientific conformity and reference quality

The `scientific` test scope checks selected scientific properties independently of ordinary software contracts. Its results can reveal defects or unsupported claims in scientific implementations, but a passing test suite is not a blanket certification of all built-in problems or their reference fronts and sets.

Reference assessment, RF/RS quality, and scientific acceptance have additional domain-specific requirements. In particular, mathematical validity and the suitability of a finite reference sample are distinct questions. The legacy-named `make certify-gt` target runs a selected, explicit GT audit; it is not a general certification of all MOPs or RF/RS. Its hosted counterpart is `make certify-gt-ci`. Consult [Reference Fronts and Sets](rf.md), [Benchmark Problems](mops.md), and [ADR 0059](adr/0059-gt-quality-measurement-and-acceptance.md) before interpreting or promoting scientific evidence.

### 7.5 Interpreting failures and preserving references

A failed numerical stability test means that an observed result no longer matches its reviewed reference. It does not, by itself, explain why. Investigate the implementation, random seeds, dependency versions, and effective numerical runtime before deciding whether the change is a defect or a legitimate, scientifically justified difference.

Do not update a frozen numerical reference merely to make a test pass. A change to an accepted regression test or baseline requires explicit maintainer authorization and must follow the applicable ADR.

Likewise, a failed performance certification does not authorize a new historical performance reference. It may indicate a material regression or insufficient statistical evidence. In either case, the existing reference remains unchanged until a separate, explicitly approved review establishes otherwise.

## 8. Maintaining the Verification Infrastructure

The verification infrastructure is itself part of the project's scientific safeguards. The following practices apply to maintainers:

- Review CI duplication, runtime, and relevance at research milestones and before adding expensive experiments.
- Keep one canonical automatic execution of the ordinary unit and integration suites and the pinned numerical-reference checks. Retain focused workflows when they protect distinct contracts, but avoid repeating identical full suites unnecessarily.
- Preserve automatic checks of actual production membership, active research, and independent numerical contracts.
- When an exploratory experiment is superseded and its evidence has been archived, move its workflow to manual dispatch rather than deleting its scripts or regression assertions.
- Before a release, review whether the relevant historical scientific evidence remains applicable. CI success is not release certification.
- Before changing or removing workflow or job identities, review the applicable ADRs and required branch-protection contexts. Record the rationale and coverage implications.
- Never weaken regression assertions merely to reduce execution time. Changes to historical regression tests or references require advance maintainer approval.

These practices complement the architectural decisions in [ADR 0060](adr/0060-evidence-driven-distributed-verification.md). Numerical environment and provenance requirements are specified in [ADR 0050](adr/0050-certified-environment-verification-and-provenance.md), while the numerical and performance certification lifecycle is specified in [ADR 0056](adr/0056-versioned-certification-and-performance-reference-lifecycle.md).

## 9. Further Reading

- [Reference runner manual](../tests/runner/README.md) — execution requirements, evidence transport, signing, and operational details.
- [Environment verification](environment-verification.md) — dependency identity, numerical behavior, and experiment provenance.
- [Scientific performance certification and historical baselines](performance-stability.md) — statistical protocol and performance evidence.
- [Reference Fronts and Sets](rf.md) — scientific foundations and quality assessment of reference fronts and sets.
- [Benchmark Problems](mops.md) — built-in and user-defined multiobjective problems.
- [ADR index](adr/README.md) — architectural decisions governing testing, evidence, and certification.

