<!--
SPDX-FileCopyrightText: 2025 Monaco F. J. <monaco@usp.br>
SPDX-FileCopyrightText: 2025 Silva F. F. <fernandoferreira.silva42@usp.br>

SPDX-License-Identifier: GPL-3.0-or-later
-->

# Contributing to moeabench

Thank you for your interest in contributing to MoeaBench!

This document describes the contribution process and the conventions that help maintain the quality and consistency of the codebase.

## 1. Contributor Workflow

To ensure a smooth collaboration, we follow a structured workflow for all contributions:

1.  **Open an Issue**: Before implementing any code or documentation contribution, please open an issue in the [official repository](https://github.com/monacofj/moeabench) to discuss your proposal.
2.  **Fork**: Fork the repository if you haven't already.
3.  **Branching**: Create a new branch with the following naming pattern:
    *   `<purpose>/<issue-number>/<short-description>`  where `purpose` is one of
        * `dev` for regular contribution to the ongoing work (the general case, 99% of the time)
        * `hot` for hotfixing an existing public release  (exceptions to maintain a past release)
        * `rel` if the contribution is for a release branch (rarely, when a new release is bein preprared)
        * `exp` if it's an experimental/exploratory work (if ever)
    *   Example: `dev/42/fix-division-by-zero`
5. **Implement**: Before writing non-trivial code, take a look at the rest of this guide.
6.  **Verify (Mandatory)**: Ensure your changes satisfy the automated test suite. See [Verification and Testing](#3-verification-and-testing) for details.
7.  **Pull Request**: Submit a Pull Request targeting the appropriate branch (usually `main`). Briefly describe your changes and link the relevant issue.

---

## 2. Code Conventions

The following conventions help us keep the code efficient and maintainable. 

They are not intended to discourage contributions, though: if any of them presents a technical challenge, please contribute anyway—we will be happy to help refine or refactor your code. Following these suggestions whenever possible simply makes collaboration and maintenance easier.

### Style and Formatting
- **PEP 8**: We follow the PEP 8 style guide. You may use tools like `black` or `ruff` to ensure consistent formatting.
- **Pythonicness**: Avoid verbose, non-idiomatic code. Use list comprehensions, decorators, and context managers where appropriate.

### Type Hints
- **Mandatory Type Hints**: All public functions and classes MUST include type hints. 
- Use the `typing` module (or built-in types for Python 3.10+) to ensure clarity and enable better static analysis for users.

### Documentation (Docstrings)
- **Standard Format**: Use the NumPy/Google docstring format.
- **Clarity**: Docstrings should explain parameters, return values, and any exceptions raised. 
- **Didactic tone** : Write code and documentation with newcomers in mind. Explain not only what the code does, but also why the chosen approach is appropriate. Make concepts understandable to contributors who may be unfamiliar with the underlying methods.

### Performance and Data Handling
- **Vectorization**: This is our core technical style. Never iterate over populations in Python loops. Use **NumPy** vectorized operations exclusively.
- **Smart Containers**: Use `SmartArray` for numerical data to ensure label consistency and easy plotting integration.

### Licensing
### Licensing

By submitting a contribution, you agree to license it under the same terms as the project, **GPL-3.0-or-later** (see the `COPYING` file for details). Please ensure that all new files include the appropriate SPDX identifiers and that your contribution is [REUSE](https://reuse.software)-compliant.

### Developer Documentation

The following resources describe our architectural principles and design decisions. If you can take a look at them, it will help us review your PR more quickly and smoothly. But, once again, please don't let this become an obstacle to contributing. We're happy to help!

- **[Architectural Constitution](design.md)**: This is the normative design document of MoeaBench. It defines our design principles, compliance rules, public API philosophy, polymorphism policy, rich-result architecture, and the separation between analysis and visualization. New contributors should read it before implementing any substantial change.
- **[API Sheet](api_sheet.md)**: An overview of the canonical public API and its organization.
- **[Architecture Decision Records (ADRs)](adr/)**: This registry documents the fundamental design decisions that shaped the framework. Review the relevant ADRs to understand their rationale and ensure that your contribution is consistent with existing decisions. If a proposed change conflicts with an ADR, discuss it before proceeding.

---

## 3. Verification and Testing

MoeaBench maintains separate testing scopes for software correctness, integration, numerical stability, and scientific conformity. Optional example validation is provided separately. For the complete testing architecture, execution environments, and verification procedures, please refer to [Testing MoeaBench](test.md).

### Running Tests

Use the `test.py` script in the repository root for direct test execution.

**Run the quick smoke checks during development:**

```bash
./test.py
```

This runs the complete unit suite plus smoke-level integration and numerical stability checks.

Other useful commands include:

```bash
# Complete unit test suite
python3 test.py --unit

# Integration tests
python3 test.py --integration --smoke
python3 test.py --integration --basic

# Numerical stability checks
python3 test.py --numeric-stability --smoke

# Explicit scientific conformity checks (not certification)
python3 test.py --scientific

# List collected tests by scope and level
python3 test.py --list
```

For the complete basic suite in the controlled Podman reference environment, use:

```bash
make test
```

The same suite can be explicitly dispatched to GitHub Actions with `make test-ci`. These Make targets execute the requested scope in full; they do not reuse previously recorded evidence.

### Contribution Rules for Tests

- Classify new tests in the appropriate `unit`, `integration`, `stability`, or `scientific` scope, assigning level markers where applicable.
- Keep scientific conformity checks separate from ordinary software tests. The `scientific` scope is executed explicitly and does not constitute scientific certification.
- If you modify core logic, ensure that the relevant software-test scopes retain coherent coverage.
- Remember that `stability` protects both the numerical stability of analytical measurements and the numerical stability of produced algorithm fronts.
- Keep optional example validation separate from the ordinary test scopes. Use `make test-examples` locally or `make test-examples-ci` for an explicit GitHub Actions run.
- Preserve existing regression tests, numerical references, and performance baselines. Changes to them require explicit maintainer authorization.
- Avoid adding tests that depend on unnecessarily heavy CPU usage or GUI backends.

## 4. AI Usage Disclosure

While we don't rule out the use of auxiliary AI assistance tools in this project, contributors must explicitly disclose such usage, take full responsibility for the intellectual work, and ensure all submissions strictly adhere to our performance requirements and licensing compatibility.

---

## 5. Communication

Feel free to contact the authors for questions, collaboration ideas, or architectural discussions. See the [AUTHORS.md](../AUTHORS.md) file for contact details.

## CI maintenance and research workflow lifecycle

Review CI duplication, runtime and relevance at research milestones and before adding expensive experiments. Keep one canonical automatic full unit/integration and pinned numerical-reference execution, plus distinct focused contracts. Avoid repeating identical full suites in specialist workflows; preserve optional cross-environment replays on manual dispatch. Move superseded exploratory experiments to manual dispatch once their evidence is archived, retaining scripts and regression assertions. Preserve automatic checks of actual production membership, active research and independent numerical contracts. Before release, rerun relevant full historical scientific evidence where needed; CI success is not release certification. Check ADRs and required branch-protection contexts before changing or removing workflow/job identities, and record the rationale and coverage implications in the research notebook. Never weaken regression assertions merely to save runtime.
